//! T-5473 stage 5a / T-5833: the map's track geometry, finished by the sim (`notes/T-5473-s5a.md` has the buffers' layout).
//! Every track's rail as a polyline with its stored profile and station spreads laid in (`drawn.rs`), each
//! single-lead link, each rail line's spines (forward plan and stored return) along their rails, and where its trains stand at each stop.
//! Points are the sim's plane (as `edge_render`): x, y and height, m; offsets scaled by `k_at` as `track_pos_at` does.

use super::*;
use crate::track::compile::TrackId;
use crate::track::derived::DEntry;
use crate::track::drawn::{end_ramp, Lead};
use crate::track::net::{path_dir, push_at, PathEntry, Spreads};
use crate::track::service::LineSvc;

/// Numbers per rail row, line entry row, stand row, platform way row, and per point (`polyline_strides`).
pub(super) const RAIL_STRIDE: usize = 11;
pub(super) const LINE_STRIDE: usize = 15;
pub(super) const STAND_STRIDE: usize = 16;
pub(super) const PLAT_STRIDE: usize = 4;
pub(super) const PT_STRIDE: usize = 3;
/// `LINE_STRIDE` row flag bits (column 8): bits 0-1 are lead-moved ends (1 a, 2 b); bit 2 faded; bit 3 blueprint.
pub(super) const LINE_FADED: u32 = 4;
pub(super) const LINE_BLUEPRINT: u32 = 8;
/// `RAIL_STRIDE`'s rail kinds: a piece's track, or a single-lead link drawn along a double (`Lead`).
pub(super) const RAIL_TRACK: f64 = 0.0;
pub(super) const RAIL_LEAD: f64 = 1.0;
/// Offsets closer than this, m, are the same (a grid point inside a stretch where nothing moves is left out).
const SAME_M: f64 = 1e-6;
/// Chainages closer than this, m, are drawn as one point.
const SAME_S: f64 = 1e-3;
/// Along a rail from a stand point, m, to read its tangent.
const TANGENT_M: f64 = 1.0;

/// One track's drawn lateral offset along its piece (`track_off_at`), with its station pushes looked up once.
pub(super) struct RailAt<'a> {
    net: &'a Network,
    spreads: &'a Spreads,
    pub(super) e: u32,
    pub(super) key: u8,
    own: f64,
    /// Where it is drawn at its piece's a and b instead of its own profile's ends (E16 linked ends, or a lead's moved end in `lead_ends`).
    ends: [Option<f64>; 2],
    pushes: Vec<usize>,
    /// Drawn at `own` all along: nothing eases or pushes it.
    plain: bool,
}

impl<'a> RailAt<'a> {
    /// Track `t`, as drawn (with its E16 linked ends, `linked_end_offs`).
    pub(super) fn new(net: &'a Network, spreads: &'a Spreads, t: TrackId) -> Self {
        let tr = net.track(t);
        let (e, own) = (tr.piece, tr.off as f64);
        let pushes = if spreads.pieces.contains(&e) { (0..spreads.pushes.len()).filter(|&i| spreads.pushes[i].1.piece == e && spreads.pushes[i].1.key == tr.key).collect() } else { vec![] };
        let ends = net.linked_end_offs(e);
        let plain = pushes.is_empty() && !net.edge_recs[e as usize].has_ease(tr.key) && !ends.iter().any(Option::is_some);
        RailAt { net, spreads, e, key: tr.key, own, ends, pushes, plain }
    }

    /// Drawn to meet `v` (m, as drawn: its pushes included) at its piece's end `k` instead, ramped in as the piece's
    /// tracks taper.
    fn moved_to(mut self, k: usize, v: f64) -> Self {
        self.ends[k] = Some(v);
        self.plain = false;
        self
    }

    fn len(&self) -> f64 {
        self.net.edge_len[self.e as usize]
    }

    fn pushed_at(&self, s: f64) -> f64 {
        self.pushes.iter().map(|&i| push_at(&self.spreads.pushes[i].1, s, self.len())).sum()
    }

    /// Offset at chainage `s` before `ends` move it, m left looking a to b.
    fn stored_off_at(&self, s: f64) -> f64 {
        self.net.track_ease_off(self.e, self.key, self.own, s) + self.pushed_at(s)
    }

    /// Offset at chainage `s` (clamped), m left looking a to b.
    fn off_at(&self, s: f64) -> f64 {
        if self.plain {
            return self.own;
        }
        let len = self.len();
        let n = self.net.edge_tracks[self.e as usize] as usize;
        self.stored_off_at(s) + end_ramp(n, len, self.ends, |k| self.stored_off_at(k as f64 * len), s)
    }

    /// The rail's point at chainage `s`: x, y, height.
    pub(super) fn point(&self, s: f64) -> [f64; 3] {
        let n = self.net;
        let s = s.clamp(0.0, self.len());
        let (x, y, th) = geom::pos_at(n.edge_pieces(self.e), s);
        let o = self.off_at(s) * n.k_at(y);
        [x - th.sin() * o, y + th.cos() * o, geom::height_at(n.edge_vert(self.e), s)]
    }

    /// Chainages to draw `[a, b]` at, ascending: the centre line's (`render_chainages`) and, where the offset moves, every
    /// `OFFSET_STEP_M` of the piece's grid (so a line's slice of a rail lands on the rail's own points).
    fn chainages(&self, a: f64, b: f64) -> Vec<f64> {
        let n = self.net;
        let mut ss: Vec<f64> = render_chainages(n.edge_pieces(self.e), n.edge_vert(self.e)).into_iter().collect();
        if !self.plain {
            let grid: Vec<(f64, f64)> = ((a / OFFSET_STEP_M).ceil() as i64..=(b / OFFSET_STEP_M).floor() as i64)
                .map(|j| j as f64 * OFFSET_STEP_M)
                .map(|s| (s, self.off_at(s)))
                .collect();
            for (j, &(s, o)) in grid.iter().enumerate() {
                let moves = |k: Option<usize>| k.and_then(|k| grid.get(k)).is_some_and(|q| (q.1 - o).abs() > SAME_M);
                if moves(j.checked_sub(1)) || moves(Some(j + 1)) {
                    ss.push(s);
                }
            }
        }
        spaced(a, b, ss)
    }

    /// The rail from chainage `a` to `b` (`b < a` runs backward) onto `out`, `PT_STRIDE` numbers a point; how many.
    pub(super) fn sample(&self, a: f64, b: f64, out: &mut Vec<f64>) -> usize {
        let mut ss = self.chainages(a.min(b), a.max(b));
        if b < a {
            ss.reverse();
        }
        for &s in &ss {
            out.extend(self.point(s));
        }
        ss.len()
    }

    /// Unit tangent at chainage `s` heading toward a higher chainage (`sign` 1) or a lower (-1), read along the rail
    /// itself (its offset turning it); the centre line's where the rail is too short.
    fn tangent(&self, s: f64, sign: f64) -> [f64; 2] {
        let (p, q) = (self.point(s - sign * TANGENT_M / 2.0), self.point(s + sign * TANGENT_M / 2.0));
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let d = dx.hypot(dy);
        if d > 1e-9 {
            return [dx / d, dy / d];
        }
        let (_, _, th) = geom::pos_at(self.net.edge_pieces(self.e), s);
        [sign * th.cos(), sign * th.sin()]
    }
}

/// `ss` inside `[a, b]` ascending, none within `SAME_S` of another, starting at exactly `a` and ending at exactly `b`
/// (so a polyline always has both its ends, two points at least, and meets its neighbour's).
fn spaced(a: f64, b: f64, mut ss: Vec<f64>) -> Vec<f64> {
    ss.retain(|&s| s > a + SAME_S && s < b - SAME_S);
    ss.sort_by(|p, q| p.total_cmp(q));
    ss.dedup_by(|p, q| (*p - *q).abs() < SAME_S);
    ss.insert(0, a);
    ss.push(b);
    ss
}

/// A lead's points (`Lead`): along its piece from the node over
/// `min(TAPER_M, len / 2)`, its offset moving evenly from `from` to `to`; how many.
fn lead_into(net: &Network, l: &Lead, out: &mut Vec<f64>) -> usize {
    let e = l.piece;
    let len = net.edge_len[e as usize];
    let reach = TAPER_M.min(0.5 * len);
    let mut ds: Vec<f64> = render_chainages(net.edge_pieces(e), net.edge_vert(e)).into_iter().map(|s| if l.end == 0 { s } else { len - s }).collect();
    ds.extend((0..=(reach / OFFSET_STEP_M).floor() as usize).map(|j| j as f64 * OFFSET_STEP_M));
    let ds = spaced(0.0, reach, ds);
    for &d in &ds {
        let s = if l.end == 0 { d } else { len - d };
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s);
        let f = if reach > 0.0 { d / reach } else { 1.0 };
        let o = (l.from as f64 + (l.to - l.from) as f64 * f) * net.k_at(y);
        out.extend([x - th.sin() * o, y + th.cos() * o, geom::height_at(net.edge_vert(e), s)]);
    }
    ds.len()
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

/// Every track and lead of live `pieces` as `rail_polylines` sends them.
pub(super) fn rail_polylines_in(net: &Network, pieces: &[u32]) -> Vec<f64> {
    let pieces = live_unique(pieces, |e| net.edge_ok(e));
    let leads = net.leads_at(&pieces);
    let spreads = net.spread_all();
    let (mut rows, mut pts) = (vec![], vec![]);
    for &e in &pieces {
        let (n, built, kind) = (net.edge_tracks[e as usize] as f64, net.edge_built[e as usize] as u8 as f64, net.edge_kind[e as usize] as u8 as f64);
        for t in net.piece_tracks(e) {
            let tr = net.track(t);
            let rail = RailAt::new(net, &spreads, t);
            let slot = net.edge_recs[e as usize].slot_of(tr.key).map_or(-1.0, |s| s as f64);
            let first = (pts.len() / PT_STRIDE) as f64;
            let count = rail.sample(0.0, net.edge_len[e as usize], &mut pts);
            rows.extend([e as f64, t.0 as f64, tr.key as f64, slot, tr.way as f64, RAIL_TRACK, n, built, kind, first, count as f64]);
        }
    }
    for l in leads.iter().filter(|l| pieces.binary_search(&l.piece).is_ok()) {
        let e = l.piece as usize;
        let built = net.edge_built[e] && net.edge_ok(l.single) && net.edge_built[l.single as usize];
        let first = (pts.len() / PT_STRIDE) as f64;
        let count = lead_into(net, l, &mut pts);
        rows.extend([l.piece as f64, l.single as f64, -1.0, -1.0, 0.0, RAIL_LEAD, net.edge_tracks[e] as f64, built as u8 as f64, net.edge_kind[e] as u8 as f64, first, count as f64]);
    }
    packed(rows, RAIL_STRIDE, pts)
}

/// One entry of a line's run as drawn: its rail (with a lead's moved end, `lead_ends`), the window of its piece it runs
/// over and its way along it.
pub(super) struct EntryAt<'a> {
    pub(super) rail: RailAt<'a>,
    pub(super) window: [f64; 2],
    pub(super) dir: u32,
}

impl EntryAt<'_> {
    /// Chainage `d` m along the entry from where it starts.
    fn piece_s(&self, d: f64) -> f64 {
        if self.dir == 0 { self.window[0] + d } else { self.window[1] - d }
    }
    fn end(&self) -> f64 {
        self.piece_s(self.window[1] - self.window[0])
    }
}

/// T-4750: where the track the line runs on across end `k` of a track is a lead's track and this track is the one the
/// lead reaches, the line's trains run over the lead: that end moves onto the track it leaves from.
fn lead_ends<'a>(leads: &[Lead], mut rail: RailAt<'a>, across: [Option<TrackId>; 2]) -> (RailAt<'a>, u8) {
    let mut moved = 0;
    let len = rail.len();
    for k in 0..2 {
        let Some(nb) = across[k] else { continue };
        let at = rail.stored_off_at(k as f64 * len) as f32;
        if let Some(l) = leads.iter().find(|l| l.piece == rail.e && l.end as usize == k && l.track == nb && ((l.to - at).abs() < 0.5 || (l.to - rail.own as f32).abs() < 0.5)) {
            rail = rail.moved_to(k, l.from as f64);
            moved |= 1 << k;
        }
    }
    (rail, moved)
}

/// The entries of line `ls`'s live runs as drawn (none for a run with no track entries).
pub(super) fn line_entries<'a>(net: &'a Network, spreads: &'a Spreads, ls: &LineSvc, leads: &[Lead]) -> [Vec<EntryAt<'a>>; 2] {
    let live = ls.live_runs();
    let segs = |r: usize| if r < live { &ls.runs[r].segs[..] } else { &[] };
    let tracks: [Vec<TrackId>; 2] = [0, 1].map(|r| segs(r).iter().map(|&x| net.entry_track(net.d_path_entry(x)).unwrap_or_else(|| net.d_track(x.edge()))).collect());
    [0, 1].map(|r| {
        let mine = &tracks[r];
        // (across a run's first and last entries: the other run's, or on a run alone its own, round)
        let wrap = if live == 2 && !tracks[1 - r].is_empty() { &tracks[1 - r] } else { mine };
        let (wrap_prev, wrap_next) = (wrap.last().copied(), wrap.first().copied());
        segs(r)
            .iter()
            .enumerate()
            .map(|(k, &x)| {
                let t = mine[k];
                let prev = if k > 0 { Some(mine[k - 1]) } else { wrap_prev };
                let next = mine.get(k + 1).copied().or(wrap_next);
                let across = if x.dir() == 0 { [prev, next] } else { [next, prev] };
                let (rail, _) = lead_ends(leads, RailAt::new(net, spreads, t), across);
                let (a, b, _) = ls.runs[r].window(net, k);
                EntryAt { rail, window: [a, b], dir: x.dir() }
            })
            .collect()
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

/// One emitted spine of a rail line: its stops, piece path, derived entries, tracks, and per-entry stretches.
struct DrawnSpine {
    stops: Vec<u32>,
    path: Vec<PathEntry>,
    d_entries: Vec<DEntry>,
    tracks: Vec<TrackId>,
    stretches: Vec<u32>,
}

/// The spines of rail line `l` that `line_polylines` emits (`[fwd, back]`), `None` where empty, a piece or `d_entry`
/// is missing, or `stop_places` does not match.
fn line_spines(net: &Network, l: u32) -> [Option<DrawnSpine>; 2] {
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
        Some(DrawnSpine { stops, path, d_entries, tracks, stretches })
    };
    let fwd = build(0, net.line_stops(l).to_vec(), net.line_path(l).to_vec());
    let back = if fwd.is_some() { net.back_run(l).and_then(|(s, p)| build(1, s, p)) } else { None };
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

/// `line_polylines` of the lines among `ids`: both spines (forward plan and stored return) in full.
pub(super) fn line_polylines_in(api: &TrackApi, ids: &[u32]) -> Vec<f64> {
    let net = &api.w.net;
    let ids = live_unique(ids, |l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l) && !net.line_broken[l as usize] && !net.line_path(l).is_empty());
    let spines: Vec<(u32, [Option<DrawnSpine>; 2])> = ids
        .into_iter()
        .filter_map(|l| {
            let sp = line_spines(net, l);
            sp[0].is_some().then_some((l, sp))
        })
        .collect();
    let mut pieces: Vec<u32> = spines.iter().flat_map(|(_, sp)| sp.iter().flatten().flat_map(|s| s.path.iter().map(|&p| path_edge(p)))).collect();
    pieces.sort_unstable();
    pieces.dedup();
    let leads = net.leads_at(&pieces);
    let spreads = net.spread_all();
    let (mut rows, mut pts) = (vec![], vec![]);
    for (l, sp) in &spines {
        let l = *l;
        let mut live_segs: Vec<DEntry> = api
            .w
            .svc
            .lines
            .get(l as usize)
            .filter(|ls| ls.ok && ls.running)
            .map_or_else(Vec::new, |ls| ls.runs.iter().take(ls.live_runs()).flat_map(|run| run.segs.iter().copied()).collect());
        live_segs.sort_unstable();
        for r in 0..2 {
            let Some(s) = sp[r].as_ref() else {
                continue;
            };
            let mine = &s.tracks;
            let wrap = sp[1 - r].as_ref().map_or(mine, |o| &o.tracks);
            let (wrap_prev, wrap_next) = (wrap.last().copied(), wrap.first().copied());
            let fwd_stops;
            let win_stops: &[u32] = if r == 0 {
                fwd_stops = net.fwd_stops_of(&s.stops, &s.path, net.line_rules(l), net.line_picks(l));
                &fwd_stops
            } else {
                &s.stops
            };
            let wins = net.line_windows(l, win_stops, &s.path);
            let app_entries = spine_app_entries(&s.path);
            for (k, &p) in s.path.iter().enumerate() {
                let t = mine[k];
                let dir = path_dir(p);
                let prev = if k > 0 { Some(mine[k - 1]) } else { wrap_prev };
                let next = mine.get(k + 1).copied().or(wrap_next);
                let across = if dir == 0 { [prev, next] } else { [next, prev] };
                let (rail, moved) = lead_ends(&leads, RailAt::new(net, &spreads, t), across);
                let (a, b) = wins[k].unwrap();
                let (start, end) = if dir == 0 { (a, b) } else { (b, a) };
                let (node_a, node_b) = net.path_nodes(p);
                let mut flags = moved as u32;
                if live_segs.binary_search(&s.d_entries[k]).is_err() {
                    flags |= LINE_FADED;
                }
                if !net.entry_built(p) {
                    flags |= LINE_BLUEPRINT;
                }
                let first = (pts.len() / PT_STRIDE) as f64;
                let count = rail.sample(start, end, &mut pts);
                rows.extend([
                    l as f64,
                    r as f64,
                    k as f64,
                    rail.e as f64,
                    rail.key as f64,
                    dir as f64,
                    a,
                    b,
                    flags as f64,
                    app_entries[k] as f64,
                    s.stretches[k] as f64,
                    node_a as f64,
                    node_b as f64,
                    first,
                    count as f64,
                ]);
            }
        }
    }
    packed(rows, LINE_STRIDE, pts)
}

/// `stop_stand_points` of the lines among `ids`.
pub(super) fn stop_stands_in(api: &TrackApi, ids: &[u32]) -> Vec<f64> {
    let net = &api.w.net;
    let (lines, pieces) = drawn_lines(api, ids);
    let leads = net.leads_at(&pieces);
    let spreads = net.spread_all();
    let mut rows = vec![];
    for (l, ls) in lines {
        let entries = line_entries(net, &spreads, ls, &leads);
        let paths: [Vec<PathEntry>; 2] = [0, 1].map(|r| if r < ls.live_runs() { ls.runs[r].piece_path(net) } else { vec![] });
        let sp = line_spines(net, l);
        let stored = net.line_runs(l);
        let ins = crate::track::runs::run_ins(stored, [&paths[0], &paths[1]], net.line_balloon(l));
        for r in 0..ls.live_runs() {
            let run = &ls.runs[r];
            if run.segs.is_empty() {
                continue;
            }
            let kept = stored[r].len() == run.stop_idx.len();
            for (i, &s) in run.stop_s.iter().enumerate() {
                let k = run.seg_off.partition_point(|&o| o <= s).saturating_sub(1).min(run.segs.len() - 1);
                let d = (s - run.seg_off[k]).clamp(0.0, run.seg_len(k));
                let (mut via, mut x, mut cs) = ((r, k), &entries[r][k], entries[r][k].piece_s(d));
                let mut flip = false;
                // T-5467: a run's first stop where the train came in on its incoming hop (`run_ins`: the other run's
                // last on an open line, this lap's own last on a balloon) and stands there as it arrived (`start_stand`),
                // on that hop's track where it is not the one this run leaves on; facing the way it came in unless it
                // turns back there (an end it runs on past to turn, it leaves still that way)
                if i == 0 && run.stop_idx[0] == 0 {
                    let n0 = net.path_nodes(paths[r][0]).0;
                    if let Some((o, p)) = ins[r].filter(|&(_, p)| net.arrive_stand(Some(p), n0).is_some() && net.entry_track(p) != net.entry_track(paths[r][0])) {
                        if let Some(j) = paths[o].iter().rposition(|&q| q == p) {
                            (via, x, cs, flip) = ((o, j), &entries[o][j], entries[o][j].end(), net.turns_back(p, paths[r][0]));
                        }
                    }
                }
                let at = x.rail.point(cs);
                let ahead = if x.dir == 0 { 1.0 } else { -1.0 };
                let tg = x.rail.tangent(cs, if flip { -ahead } else { ahead });
                let st = kept.then(|| stored[r][i]);
                let (side, place, pin) = st.map_or((-1.0, -1.0, -1.0), |q| (q.side as f64, q.place.map_or(-1.0, |p| p as f64), q.is_pinned() as u8 as f64));
                let seg = ls.runs[via.0].segs[via.1];
                let (via_run, via_entry) = [via.0, 1 - via.0]
                    .into_iter()
                    .find_map(|sr| sp[sr].as_ref()?.d_entries.iter().position(|&de| de == seg).map(|j| (sr as f64, j as f64)))
                    .unwrap_or((via.0 as f64, -1.0));
                let node = run.nodes[run.stop_idx[i] as usize];
                rows.extend([l as f64, r as f64, i as f64, node as f64, st.map_or(node, |q| q.serves) as f64, side, place, pin, via_run, via_entry, x.rail.e as f64, x.rail.key as f64, at[0], at[1], tg[0], tg[1]]);
            }
        }
    }
    rows
}

/// Per-track polylines of a platform centred at `(piece, s)` of length `platform` m on tracks `keys`
/// (`Network::platform_walk_from`), stitched across every joint the walk continues over and cut to `[s - half, s + half]`
/// (extending straight from the track end where the walk stops short). Ordered from `-half` (toward `piece`'s a end) to
/// `+half` (toward b). Packed as `[rows, rows x PLAT_STRIDE, points]`, each row `[key, off_at_s, first_pt, pt_count]`.
pub(super) fn platform_way_in(net: &Network, piece: u32, s: f64, platform: u16, keys: &[u8]) -> Vec<f64> {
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
    let Some(sides) = net.platform_walk_from(piece, s, &keys, half) else { return vec![] };
    let spreads = net.spread_all();
    let rail_of = |e: u32, key: u8| -> Option<RailAt<'_>> {
        let t = net.piece_tracks(e).into_iter().find(|&t| net.track(t).key == key)?;
        Some(RailAt::new(net, &spreads, t))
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
    for (j, &key) in keys.iter().enumerate() {
        let Some(mid_rail) = rail_of(piece, key) else { continue };
        let off = mid_rail.off_at(s);
        let first = (pts.len() / PT_STRIDE) as f64;
        let mut track_pts = vec![];
        if let Some(st) = sides[0].stop {
            let stop_key = sides[0].hops.iter().rev().find(|h| h.piece == st.piece).map_or(key, |h| h.keys[j]);
            if let Some(p) = extend_end(st.piece, st.end, st.covered, stop_key) {
                track_pts.extend(p);
            }
        }
        for h in sides[0].hops.iter().rev().filter(|h| h.covered < half) {
            let elen = net.edge_len[h.piece as usize];
            let left = (half - h.covered).min(elen);
            let (from_s, to_s) = if h.end == 0 { (left, 0.0) } else { (elen - left, elen) };
            if let Some(r) = rail_of(h.piece, h.keys[j]) {
                seg.clear();
                r.sample(from_s, to_s, &mut seg);
                append_seg(&mut track_pts, &seg);
            }
        }
        seg.clear();
        mid_rail.sample((s - half).max(0.0), (s + half).min(len), &mut seg);
        append_seg(&mut track_pts, &seg);
        for h in sides[1].hops.iter().filter(|h| h.covered < half) {
            let elen = net.edge_len[h.piece as usize];
            let left = (half - h.covered).min(elen);
            let (from_s, to_s) = if h.end == 0 { (0.0, left) } else { (elen, elen - left) };
            if let Some(r) = rail_of(h.piece, h.keys[j]) {
                seg.clear();
                r.sample(from_s, to_s, &mut seg);
                append_seg(&mut track_pts, &seg);
            }
        }
        if let Some(st) = sides[1].stop {
            let stop_key = sides[1].hops.iter().rev().find(|h| h.piece == st.piece).map_or(key, |h| h.keys[j]);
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
    let buf = platform_way_in(net, piece, s, platform, keys);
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
    /// `[RAIL_STRIDE, LINE_STRIDE, STAND_STRIDE, PT_STRIDE]` (`notes/T-5473-s5a.md`).
    pub fn polyline_strides() -> Vec<u32> {
        [RAIL_STRIDE, LINE_STRIDE, STAND_STRIDE, PT_STRIDE].map(|v| v as u32).to_vec()
    }
    /// T-5473: every live track's rail and every single-lead link as drawn: `[rows, rows x RAIL_STRIDE, points]`, each
    /// row `[piece, track id (a lead: its single's piece), key (-1), slot (-1), way, kind (0 track, 1 lead), piece's
    /// tracks, built, track kind, first point, point count]`, each point `[x, y, height]` m, a to b.
    pub fn rail_polylines(&self) -> Vec<f64> {
        let n = &self.w.net;
        rail_polylines_in(n, &(0..n.edge_count() as u32).collect::<Vec<_>>())
    }
    /// T-5473: `rail_polylines` of the live pieces among `pieces` (an edit's `dirty_edges` and their neighbours).
    pub fn rail_polylines_of(&self, pieces: &[u32]) -> Vec<f64> {
        rail_polylines_in(&self.w.net, pieces)
    }
    /// T-5473 / T-5833: every rail line's spines (forward plan and return spine) along their rails: `[rows, rows x
    /// LINE_STRIDE, points]`, a row per spine entry in travel order `[line, run, entry, piece, key, dir, from, to (the
    /// piece's window, m from a), flags (1 moved a, 2 moved b, 4 faded, 8 blueprint), app_entry, stretch, node_a,
    /// node_b, first point, point count]`, the points in travel order.
    pub fn line_polylines(&self) -> Vec<f64> {
        line_polylines_in(self, &(0..self.w.net.line_count() as u32).collect::<Vec<_>>())
    }
    /// T-5473: `line_polylines` of the lines among `ids` (`take_changed_lines`).
    pub fn line_polylines_of(&self, ids: &[u32]) -> Vec<f64> {
        line_polylines_in(self, ids)
    }
    /// T-5473: where each drawn rail line's trains stand at each stop of each run, `STAND_STRIDE` numbers each: `[line,
    /// run, stop, node, serves, side, place, pinned (-1 each where the stored stops are not the run's), via run, via
    /// entry (the `line_polylines` spine entry it stands on, or -1 where the run is off its spine), piece, key, x, y,
    /// tx, ty]`, the tangent the way the run leaves.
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
        platform_way_in(&self.w.net, piece, s, platform, keys)
    }
    /// T-5770: `platform_way` for an existing anchor station `node`; empty for non-anchors.
    pub fn station_platform_way(&self, node: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some((e, mid)) = net.anchor_of(node) else { return vec![] };
        let keys = net.anchor_keys(node, e);
        platform_way_in(net, e, mid, net.platform_len(node), &keys)
    }
    /// T-5770: `platform_way` of the last `preview_station_pick` / `preview_station` call; empty for non-edge previews.
    pub fn preview_platform_way(&self) -> Vec<f64> {
        self.preview_way.clone()
    }
}

#[cfg(test)]
#[path = "polylines_tests.rs"]
pub(super) mod polylines_tests;

//! Add a track (T-4024) and doubling up (T-708, kept for the tests' old quad).

use super::*;
use crate::track::compile::{default_way, WAY_AB, WAY_BA};
use crate::track::ends::MEET_M;
use crate::track::lateral::{ramp_lens, Shape, TrackEase};
use crate::track::net::{face_plan, PlatformAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::tracks::{TrackRec, MAX_TRACKS};

/// T-4024: what `TrackApi::add_track` would do: the ops of one edit (tracks, lines moved),
/// how many segments take a track and how many were asked for, and the first refused segment's reason.
pub(super) struct AddPlan {
    pub ops: Vec<Op>,
    pub done: usize,
    pub total: usize,
    pub why: Option<Issue>,
}

#[wasm_bindgen]
impl TrackApi {
    // ---- Add a track (T-4024)

    /// Add a track: one more track on each segment of `edges` (each picked piece's stretch out to the next junction,
    /// track end, change of track count or kind, through plain joints and stations), on `side` of the first picked
    /// piece's direction (1 left, -1 right; 0 the side with more room, the left where neither has less). The new
    /// track runs the other way from the track beside it and connects to nothing at the segment's ends (her 11-21
    /// call: connections are manual); along the segment it carries on from piece to piece. One undoable blueprint
    /// edit; on constructed track the new track is in the blueprint beside the built ones (T-4085,
    /// `TrackRec::planned`), paid on Construct. Refused segments are skipped; with none left, refused with the first's
    /// reason (`Issue::AddTrack` and the station and line issues).
    pub fn add_track(&mut self, edges: &[u32], side: i32) -> u32 {
        let p = match self.add_track_plan(edges, side) {
            Ok(p) => p,
            Err(i) => return self.refuse(i),
        };
        self.run(Op::Batch(p.ops))
    }

    /// What `add_track` would do: `[price US$M (what the new track adds to the blueprint), segments taking a track,
    /// segments asked for]`, or `[-1, 0, segments]` when refused. `issue_kinds()` gives the first refused segment's
    /// reason either way.
    pub fn preview_add_track(&mut self, edges: &[u32], side: i32) -> Vec<f64> {
        let p = match self.add_track_plan(edges, side) {
            Ok(p) => p,
            Err(i) => {
                self.refuse(i);
                return vec![-1.0, 0.0, self.segments_of(edges).len() as f64];
            }
        };
        let why = p.why.clone();
        let r = self.w.trial(Op::Batch(p.ops));
        let price = r.as_ref().map_or(-1.0, |r| r.cost_after - r.cost_before);
        let ok = r.is_ok();
        self.done(r.map(|mut r| {
            r.dirty = Default::default();
            r
        }));
        self.last = None;
        match why {
            Some(i) if ok => {
                self.refuse(i);
            }
            _ => {}
        }
        if !ok {
            return vec![-1.0, 0.0, p.total as f64];
        }
        vec![price, p.done as f64, p.total as f64]
    }
}

impl TrackApi {
    /// The segments of `edges` (`track_segment`), each once, in the order first picked; crossovers and dead pieces
    /// left out.
    fn segments_of(&self, edges: &[u32]) -> Vec<(Vec<(u32, bool)>, Vec<u32>)> {
        let net = &self.w.net;
        let mut out: Vec<(Vec<(u32, bool)>, Vec<u32>)> = vec![];
        for &e in edges {
            if !net.edge_ok(e) || out.iter().any(|s| s.0.iter().any(|r| r.0 == e)) {
                continue;
            }
            out.push(self.track_segment(e));
        }
        out
    }

    /// T-4024: the segment through piece `edge`: its pieces in order (piece, whether it runs b to a), starting with
    /// `edge` itself run a to b, and its nodes end to end. It carries on through plain joints and stations into
    /// pieces of the same track count and kind, and stops at a junction (crossovers' ends among them), a track end,
    /// another count or kind, or a crossover.
    fn track_segment(&self, edge: u32) -> (Vec<(u32, bool)>, Vec<u32>) {
        let net = &self.w.net;
        let n = net.edge_tracks[edge as usize];
        let kind = net.edge_kind[edge as usize];
        let mut run = vec![(edge, false)];
        let mut nodes = vec![net.edge_a[edge as usize], net.edge_b[edge as usize]];
        for back in [false, true] {
            loop {
                let (node, from) = if back { (nodes[0], run[0].0) } else { (*nodes.last().unwrap(), run.last().unwrap().0) };
                let p = &net.node_ports[node as usize];
                if p.n != 2 || p.side[0] == p.side[1] {
                    break;
                }
                let Some(&c) = p.ends().iter().find(|&&c| c >> 1 != from) else { break };
                let e = c >> 1;
                if run.iter().any(|r| r.0 == e) || net.edge_tracks[e as usize] != n || net.edge_kind[e as usize] != kind {
                    break;
                }
                let far = net.end_node(e, 1 - (c & 1));
                if back {
                    run.insert(0, (e, c & 1 == 0));
                    nodes.insert(0, far);
                } else {
                    run.push((e, c & 1 == 1));
                    nodes.push(far);
                }
            }
        }
        (run, nodes)
    }

    /// T-4024: `add_track`'s plan. Each segment is tried alone (its tracks and stations), so one that cannot take a
    /// track is skipped with its reason; the segments that can then go in one edit, with the lines that ran on a
    /// track whose way changed (two-way single track made double) moved or reported broken by the edit's own line pass
    /// (T-5417). T-4520: on constructed track that track runs both ways until Construct (held), so its lines stay where
    /// they are, and the impact is what the way change would give at Construct.
    pub(super) fn add_track_plan(&mut self, edges: &[u32], side: i32) -> Result<AddPlan, Issue> {
        let segs = self.segments_of(edges);
        let total = segs.len();
        if total == 0 {
            let edge = edges.iter().copied().find(|&e| self.w.net.edge_ok(e)).ok_or(Issue::NoSuchEdge { edge: edges.first().copied().unwrap_or(0) })?;
            return Err(Issue::AddTrack { edge, why: "NoFit" });
        }
        // the first picked piece's direction decides the side of every segment of the pick: a segment starts with
        // its own picked piece run a to b, so its side is turned where that piece runs the other way
        let first = segs[0].0[0].0;
        let left = match side {
            0 => self.roomier_left(first),
            s => s > 0,
        };
        let (mut ops, mut why, mut done) = (vec![], None, 0);
        for (run, nodes) in &segs {
            let lft = if run[0].0 == first { left } else { left == self.same_way(first, run[0].0) };
            let sides: &[bool] = if side == 0 { &[lft, !lft] } else { &[lft] };
            let mut seg_err: Option<Issue> = None;
            let mut accepted = false;
            for &try_left in sides {
                match self.segment_ops(run, nodes, try_left) {
                    Ok(seg) => match self.w.trial(Op::Batch(seg.clone())) {
                        Ok(_) => {
                            done += 1;
                            ops.extend(seg);
                            accepted = true;
                            break;
                        }
                        Err(mut v) => {
                            let i = v.swap_remove(0);
                            seg_err.get_or_insert(match i {
                                Issue::Tracks { .. } | Issue::Crossing { .. } => Issue::AddTrack { edge: run[0].0, why: "NoFit" },
                                i => i,
                            });
                        }
                    },
                    Err(i) => {
                        seg_err.get_or_insert(i);
                    }
                }
            }
            if !accepted {
                if let Some(i) = seg_err {
                    why.get_or_insert(i);
                }
            }
        }
        if done == 0 {
            return Err(why.unwrap_or(Issue::AddTrack { edge: first, why: "NoFit" }));
        }
        let op = self.way_op(ops);
        Ok(AddPlan { ops: vec![op], done, total, why })
    }

    /// Whether pieces `e` and `f` run roughly the same way (their a-to-b bearings within a right angle).
    pub(super) fn same_way(&self, e: u32, f: u32) -> bool {
        let net = &self.w.net;
        let dir = |e: u32| {
            let (a, b) = (net.edge_a[e as usize] as usize, net.edge_b[e as usize] as usize);
            (net.node_x[b] - net.node_x[a], net.node_y[b] - net.node_y[a])
        };
        let (u, v) = (dir(e), dir(f));
        u.0 * v.0 + u.1 * v.1 >= 0.0
    }

    /// T-4024: the bar's Add a track goes on the side of piece `e` (looking a to b) away from the nearest other track
    /// beside its middle; true for the left, also where nothing is near on either side.
    pub(super) fn roomier_left(&self, e: u32) -> bool {
        let net = &self.w.net;
        let len = net.edge_len[e as usize];
        let (x, y, h) = geom::pos_at(net.edge_pieces(e), len / 2.0);
        let reach = ROOM_REACH_M * net.k_at(y);
        let mut near: Option<(f64, bool)> = None;
        for f in 0..net.edge_count() as u32 {
            if f == e || !net.edge_ok(f) {
                continue;
            }
            let (a, b) = (net.edge_a[f as usize] as usize, net.edge_b[f as usize] as usize);
            let span = net.edge_len[f as usize] * net.k_at(y) + reach;
            if (net.node_x[a] - x).hypot(net.node_y[a] - y) > span && (net.node_x[b] - x).hypot(net.node_y[b] - y) > span {
                continue;
            }
            let (sf, d) = net.project(f, x, y);
            if d > reach || near.is_some_and(|n| n.0 <= d) {
                continue;
            }
            let (fx, fy, _) = geom::pos_at(net.edge_pieces(f), sf);
            near = Some((d, h.cos() * (fy - y) - h.sin() * (fx - x) > 0.0));
        }
        near.map_or(true, |n| !n.1)
    }

    /// T-4024: one segment's ops: each piece with one more track on the segment's `left` (or right). Refused with the
    /// reason the segment cannot take one.
    fn segment_ops(&self, run: &[(u32, bool)], nodes: &[u32], left: bool) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let (e0, n) = (run[0].0, net.edge_tracks[run[0].0 as usize] as usize);
        // T-4085: no limit of the game's own, only the model's (a path entry's track key)
        if n >= MAX_TRACKS {
            return Err(Issue::AddTrack { edge: e0, why: "NoFit" });
        }
        // a busway takes none; street tram track does, staying street tram (her 12-03 call, T-5355)
        if net.edge_kind[e0 as usize].is_busway() {
            return Err(Issue::AddTrack { edge: e0, why: "NoFit" });
        }
        let ring = nodes.first() == nodes.last();
        let end = |m: u32| !ring && (m == nodes[0] || m == *nodes.last().unwrap());
        let mut ops = vec![];
        for &(e, rev) in run {
            let d = net.edge_data(e).ok_or(Issue::NoSuchEdge { edge: e })?;
            // the segment's left is the piece's left (slot 0) where it runs a to b
            let s = if left != rev { 0 } else { n };
            // a bundle's ways as laid: a track held both ways until Construct by the way it takes then
            let ways = if n == 1 { net.slot_ways(e) } else { d.tracks.ways(rh) };
            let beside = ways[if s == 0 { 0 } else { n - 1 }];
            let both = WAY_AB | WAY_BA;
            let mut all: Vec<u8> = ways.clone();
            let mut hold = false;
            let new_way = if beside != both {
                beside ^ both
            } else if n == 1 {
                // two-way single track made double: both take the running side's ways; on constructed track (T-4520)
                // the old one runs both ways until Construct builds the new one, so the lines on it keep running
                all = vec![default_way(2, 1 - s.min(1), rh)];
                hold = d.built;
                default_way(2, s.min(1), rh)
            } else {
                // beside a two-way track, the other way from the first one-way track inward, else two-way too
                let inward: Vec<u8> = if s == 0 { ways.clone() } else { ways.iter().rev().copied().collect() };
                inward.iter().find(|&&w| w != both).map_or(both, |&w| w ^ both)
            };
            all.insert(s, new_way);
            let join = [end(d.a), end(d.b)].map(|loose| if loose { Join::Loose } else { Join::Auto });
            let clear_end = |w: usize| -> bool {
                if n != 1 {
                    return false;
                }
                let node = if w == 0 { d.a } else { d.b };
                let p = &net.node_ports[node as usize];
                let Some(mine) = p.find(e, w as u32) else { return false };
                (0..p.n as usize).any(|j| p.side[j] != p.side[mine] && net.edge_tracks[(p.end[j] >> 1) as usize] == 2)
            };
            let clear = [clear_end(0), clear_end(1)];
            let (widened, ..) = self.widen_piece(e, d, left != rev, join, &all, hold, clear, true)?;
            ops.extend(Op::lay(e, widened));
        }
        Ok(ops)
    }

    /// One more track laid beside piece `e`'s tracks on `left_side` (slot 0 vs slot n): picks the first unused key,
    /// turns a single's side joins `Auto`, marks the new track `planned = d.built` (T-4085), lays it a pitch outside via
    /// `Tracks::laid_beside` (optionally clearing station platform boxes), writes `all_ways` (and `hold_old` on a single
    /// made double), and checks `tight_for`. Returns `(widened EdgeData, new_slot, new_key, new_off_m)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn widen_piece(
        &self,
        e: u32,
        d: EdgeData,
        left_side: bool,
        join: [Join; 2],
        all_ways: &[u8],
        hold_old: bool,
        clear_ends: [bool; 2],
        station_clear: bool,
    ) -> Result<(EdgeData, usize, u8, f64), Issue> {
        let n = d.tracks.n() as usize;
        let s = if left_side { 0 } else { n };
        let key = (0..MAX_TRACKS as u8).find(|k| d.tracks.slot_of(*k).is_none()).unwrap_or(0);
        let mut recs: Vec<TrackRec> = d
            .tracks
            .recs()
            .iter()
            .map(|r| {
                let mut end = r.end;
                for w in 0..2 {
                    if clear_ends[w] {
                        end[w] = 0;
                    }
                }
                TrackRec { join: r.join.map(|j| if j.side().is_some() && n == 1 { Join::Auto } else { j }), end, ..*r }
            })
            .collect();
        // T-4085: on constructed track it waits in the blueprint for Construct
        recs.insert(s, TrackRec { key, way: 0, partner: None, join, end: [0; 2], planned: d.built, held: false, set: false, opened: 0, off: None });
        let mut tracks = d.tracks.laid_beside(recs);
        let recs = tracks.recs_mut();
        let m = n + 1;
        let def_m = |slot: usize| ((m - 1) as f64 / 2.0 - slot as f64) * TRACK_PITCH_M;
        let base_new_off = recs[s].off.map_or(def_m(s), |c| c as f64 / 100.0);
        let clear_off = if station_clear {
            // T-5240: the new track clear of any station platform box on side `s`
            let off = self.station_clear_off(e, &d, s == 0, base_new_off);
            let def_cm = (def_m(s) * 100.0).round() as i16;
            let clear_cm = (off * 100.0).round() as i16;
            recs[s].off = (clear_cm != def_cm).then_some(clear_cm);
            off
        } else {
            base_new_off
        };
        for (r, &w) in recs.iter_mut().zip(all_ways) {
            r.way = w;
        }
        if hold_old {
            recs[1 - s.min(1)].held = true;
        }
        self.tight_for(e, d.tracks.outer_off_m(), clear_off, kind_min_radius(d.kind))?;
        Ok((EdgeData { tracks, ..d }, s, key, clear_off))
    }

    /// T-6186 (R70): a single drawn with no corners between the two end nodes of an existing piece `P` whose centre line
    /// it follows (`trial_verts` from the plain route) joins `P` as one more track on the side both its ends lie, keeping
    /// every existing rail and way put.
    pub(super) fn drawn_added_track(&mut self, ends: &[f64], pis: &[f64], tracks: u8, trial_verts: &[Pi]) -> Option<Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>> {
        if tracks != 1 || !pis.is_empty() {
            return None;
        }
        let [Some(pk0), Some(pk1)] = self.pick_at else { return None };
        let want_kind = self.route_kind_of(1);
        if want_kind.is_busway() {
            return None;
        }
        let net = &self.w.net;
        let [End::Node(n0), End::Node(n1)] = super::draw::resolve_plain_ends(net, ends, self.pick_at, tracks)? else {
            return None;
        };
        if n0 == n1 || !net.node_ok(n0) || !net.node_ok(n1) || net.platform_len(n0) > 0 || net.platform_len(n1) > 0 {
            return None;
        }

        struct Cand {
            p: u32,
            rev: bool,
            left: bool,
            targets: [(u32, usize, usize); 2],
            laid_in_p: [f64; 2],
        }

        let pick_side = |p: u32, w: usize, node: u32, pk: TrackPick| -> Option<((u32, usize, usize), f64, bool)> {
            if pk.piece == p || !net.edge_ok(pk.piece) {
                return None;
            }
            let pt = &net.node_ports[node as usize];
            let p_port = pt.find(p, w as u32)?;
            let p_side = pt.side[p_port];
            let o_recs = net.edge_recs[pk.piece as usize].recs();
            let oslot = o_recs.iter().position(|r| r.key == pk.key)?;
            let olen = net.edge_len[pk.piece as usize];
            let mut best: Option<(f64, usize)> = None;
            for (j, &c) in pt.ends().iter().enumerate() {
                if pt.side[j] == p_side || (c >> 1) != pk.piece || net.linked_onto(node, pt, j).is_some() {
                    continue;
                }
                let ow = (c & 1) as usize;
                let os = if ow == 0 { 0.0 } else { olen };
                let dist = if pk.chainage.is_finite() { (pk.chainage - os).abs() } else { 0.0 };
                if best.is_none_or(|b| dist < b.0) {
                    best = Some((dist, ow));
                }
            }
            let (_, ow) = best?;
            let os = if ow == 0 { 0.0 } else { olen };
            let sign = if (ow == 1) == (w == 0) { 1.0 } else { -1.0 };
            let picked_drawn = sign * net.rail(pk.piece, pk.key).off_at(os);
            let picked_laid = sign * net.track_laid_at(pk.piece, pk.key, os);
            let ps = if w == 0 { 0.0 } else { net.edge_len[p as usize] };
            let mut p_min = f64::INFINITY;
            let mut p_max = f64::NEG_INFINITY;
            for r in net.edge_recs[p as usize].recs() {
                let o = net.rail(p, r.key).off_at(ps);
                p_min = p_min.min(o);
                p_max = p_max.max(o);
            }
            let left = if picked_drawn > p_max + MEET_M {
                true
            } else if picked_drawn < p_min - MEET_M {
                false
            } else {
                return None;
            };
            Some(((pk.piece, oslot, ow), picked_laid, left))
        };

        let mut cands: Vec<Cand> = vec![];
        let pt0 = &net.node_ports[n0 as usize];
        for &c in pt0.ends() {
            let (p, w0) = (c >> 1, (c & 1) as usize);
            if !net.edge_ok(p)
                || net.end_node(p, 1 - w0 as u32) != n1
                || net.edge_kind[p as usize] != want_kind
                || !net.platforms_on(p, 0.0).is_empty()
                || net.is_crossover_single(p)
                || net.tail_merge_host_chain(p).is_some()
                || (net.edge_tracks[p as usize] as usize) >= MAX_TRACKS
            {
                continue;
            }
            // Reject a 1-track piece carrying a live E16 end ramp (widening to 2+ drops E16 and would move its rail).
            if let [r0] = net.edge_recs[p as usize].recs() {
                let linked = net.linked_end_offs(p);
                let rail0 = net.rail(p, r0.key);
                let plen = net.edge_len[p as usize];
                if (0..2).any(|w| linked[w].is_some_and(|t| (t - rail0.stored_at(if w == 0 { 0.0 } else { plen })).abs() > MEET_M)) {
                    continue;
                }
            }
            let rev = w0 == 1;
            let (pk_a, pk_b) = if rev { (pk1, pk0) } else { (pk0, pk1) };
            let (na, nb) = (net.edge_a[p as usize], net.edge_b[p as usize]);
            let Some((ta, la, left_a)) = pick_side(p, 0, na, pk_a) else { continue };
            let Some((tb, lb, left_b)) = pick_side(p, 1, nb, pk_b) else { continue };
            if left_a != left_b {
                continue;
            }
            cands.push(Cand { p, rev, left: left_a, targets: [ta, tb], laid_in_p: [la, lb] });
        }
        if cands.is_empty() {
            return None;
        }

        let fit = self.w.net.fit(trial_verts);
        if fit.pieces.is_empty() || fit.len <= 0.0 {
            return None;
        }
        let steps = (fit.len / 20.0).ceil().clamp(4.0, 64.0) as usize;
        let samples: Vec<(f64, f64)> = (0..=steps)
            .map(|i| {
                let (x, y, _) = geom::pos_at(&fit.pieces, fit.len * i as f64 / steps as f64);
                (x, y)
            })
            .collect();
        let cand = cands.into_iter().find(|c| {
            samples.iter().all(|&(x, y)| self.w.net.project(c.p, x, y).1 <= TRACK_PITCH_M * self.w.net.k_at(y))
        })?;

        let p = cand.p;
        let d = self.w.net.edge_data(p)?;
        let n = d.tracks.n() as usize;
        let adj_key = d.tracks.recs()[if cand.left { 0 } else { n - 1 }].key;
        let mut all_ways = if n == 1 { self.w.net.slot_ways(p) } else { d.tracks.ways(self.w.net.right_hand) };
        all_ways.insert(if cand.left { 0 } else { n }, 0);
        let (mut widened, new_slot, new_key, new_own_off) = match self.widen_piece(
            p,
            d.clone(),
            cand.left,
            [Join::Link; 2],
            &all_ways,
            false,
            [false; 2],
            false,
        ) {
            Ok(v) => v,
            Err(issue) => return Some(Err(issue)),
        };

        // Copy every stored ramp of the adjacent kept track under `new_key`, plus a Smooth remainder ramp for any extra
        // end widening beyond `TRACK_PITCH_M` (0 when picks are side by side).
        let p_len = self.w.net.edge_len[p as usize];
        let ease_d = [cand.laid_in_p[0] - new_own_off, cand.laid_in_p[1] - new_own_off];
        let adj_own = self.w.net.track_own(p, adj_key);
        let rem = [
            ease_d[0] - (self.w.net.track_laid_at(p, adj_key, 0.0) - adj_own),
            ease_d[1] - (self.w.net.track_laid_at(p, adj_key, p_len) - adj_own),
        ];
        let mut eases = widened.tracks.eases().to_vec();
        for r in d.tracks.eases().iter().filter(|r| r.key == adj_key) {
            eases.push(TrackEase { key: new_key, ..*r });
        }
        let rlen = ramp_lens(rem.map(f64::abs), p_len, || true);
        if rem.iter().any(|v| v.abs() > 1e-4) && rlen.iter().any(|&x| x > 1e-6) {
            eases.push(TrackEase::from_m(new_key, rem, [0.0, p_len], rlen, Shape::Smooth));
        }
        widened.tracks.set_eases(eases);

        let mut ops: Vec<Op> = vec![Op::Edge { id: p, data: Some(widened) }];
        let mut ids = self.w.net.next_end;
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![];
        for w in 0..2 {
            self.link_end(&mut ops, &mut conns, cand.targets[w], p, new_slot, w, &mut ids);
        }
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));

        // New track's direction: player-picked direction (flipped into P's a->b frame when drawn backwards), else R68
        // carried way for the new slot alone (leaving P out of `LaidEnds::runs` so kept tracks' ways stay untouched).
        let dir = self.route_laid_ways.first().copied().unwrap_or(0);
        let (new_way, new_set) = if (1..=3).contains(&dir) {
            let way = if cand.rev && (dir == 1 || dir == 2) { 3 - dir } else { dir };
            (way, true)
        } else {
            let carried = match self.w.sketch(Op::Batch(ops.clone()), false) {
                Ok(inv) => {
                    let w = self.w.net.carried_ways(&[p]).get(new_slot).copied().unwrap_or(0);
                    self.w.unsketch(inv);
                    w
                }
                Err(_) => 0,
            };
            (carried, false)
        };
        if new_way != 0 {
            if let Some(Op::Edge { data: Some(pd), .. }) = ops.iter_mut().rev().find(|o| matches!(o, Op::Edge { id, data: Some(_) } if *id == p)) {
                let rec = &mut pd.tracks.recs_mut()[new_slot];
                rec.way = new_way;
                rec.set = new_set;
            }
        }
        ops.push(Op::Laid(crate::track::ends::LaidEnds::of(&[p])));

        let mut verts = vertices_of(&self.w.net, &d, &[]);
        if cand.rev {
            verts.reverse();
        }
        let (x0, y0) = (self.w.net.node_x[n0 as usize], self.w.net.node_y[n0 as usize]);
        let (x1, y1) = (self.w.net.node_x[n1 as usize], self.w.net.node_y[n1 as usize]);
        self.route_pieces = vec![p];
        self.route_added_slot = Some((new_slot, cand.rev));
        self.route_junctions = vec![(n0, [x0, y0]), (n1, [x1, y1])];
        self.route_end = n1;
        self.route_tracks = 1;
        self.route_shift = [0.0; 2];
        self.pending_splits.clear();
        self.route_arc.clear();
        self.route_bridged.clear();
        self.route_express.clear();
        self.bridge_refused = false;
        self.route_levels = false;
        self.route_express_first = None;
        self.preview_dots.clear();
        Some(Ok((Op::Batch(ops), verts, vec![], vec![])))
    }

    /// T-5240: lateral offset (m left of piece `e` looking a to b) for a track added on `left_side` of `d`,
    /// clear of any station platform box on that outer track without shifting existing tracks.
    fn station_clear_off(&self, e: u32, d: &EdgeData, left_side: bool, base_off: f64) -> f64 {
        let net = &self.w.net;
        let n = d.tracks.n() as usize;
        // Single-to-double (n == 1) joins the new track into the pair (and its island spread, t4941);
        // on 2+ tracks the added track sits outside the station platform box without shifting existing tracks.
        if n < 2 {
            return base_off;
        }
        let outer_slot = if left_side { 0 } else { n - 1 };
        let outer_key = d.tracks.recs()[outer_slot].key;
        let outer_off = d.tracks.slot_off_m(outer_slot);
        let clear_strip = TRACK_PITCH_M + PLATFORM_STRIP_M;
        let mut need_strip = false;
        for p in net.platforms_on(e, 0.0) {
            let Some(idx) = p.keys.iter().position(|&k| k == outer_key) else { continue };
            let own_key = p.own[idx];
            let Some((pe, _)) = net.anchor_of(p.node) else { continue };
            for (_, q) in net.node_platforms(p.node) {
                if let Some(PlatformAt::On { piece, key, face, .. }) = q.at() {
                    if piece == pe && key == own_key {
                        let raw = (face & FACE_SIDES) | (face_plan(face) & FACE_SIDES);
                        let all_faces = if p.flip { crate::track::net::spread_face_swap(raw) } else { raw };
                        let outward = if left_side {
                            (all_faces & FACE_LEFT) != 0 || all_faces == 0
                        } else {
                            (all_faces & FACE_RIGHT) != 0 || all_faces == 0
                        };
                        if outward {
                            need_strip = true;
                        }
                    }
                }
            }
        }
        if !need_strip && n >= 2 {
            for m in [d.a, d.b] {
                if net.platform_len(m) == 0 || net.node_ports[m as usize].n == 0 {
                    continue;
                }
                let p = &net.node_ports[m as usize];
                if !p.ends().iter().any(|&c| c >> 1 == e) {
                    continue;
                }
                let covered = !net.by_track(m)
                    || net.piece_tracks(e).find(|&t| net.track(t).key == outer_key).is_some_and(|t| net.platform_on(m, t).is_some());
                if covered {
                    need_strip = true;
                    break;
                }
            }
        }
        if !need_strip {
            return base_off;
        }
        if left_side {
            base_off.max(outer_off + clear_strip)
        } else {
            base_off.min(outer_off - clear_strip)
        }
    }

    /// T-4024, T-5240: refused (`AddTrack` "Tight") where a curve of piece `e` bending toward `new_off`'s side
    /// would be under `min_r` on the inside of the new track, and was not with `n`.
    fn tight_for(&self, e: u32, was: f64, new_off: f64, min_r: f64) -> Result<(), Issue> {
        let Some(d) = self.editable(e) else { return Ok(()) };
        let verts = vertices_of(&self.w.net, &d, &[]);
        let f = self.w.net.fit(&verts);
        let now = new_off.abs();
        for (j, &r) in f.radius.iter().enumerate() {
            if r <= 0.0 || r - was < min_r - 1e-6 || r - now >= min_r - 1e-6 {
                continue;
            }
            let inside = if j > 0 && j + 1 < verts.len() {
                let (ux, uy) = (verts[j].x - verts[j - 1].x, verts[j].y - verts[j - 1].y);
                let (vx, vy) = (verts[j + 1].x - verts[j].x, verts[j + 1].y - verts[j].y);
                let cross = ux * vy - uy * vx;
                (cross > 0.0 && new_off > 0.0) || (cross < 0.0 && new_off < 0.0)
            } else {
                true
            };
            if inside {
                return Err(Issue::AddTrack { edge: e, why: "Tight" });
            }
        }
        Ok(())
    }
}

/// T-4024: how far the bar's Add a track looks for other track beside a segment, m.
const ROOM_REACH_M: f64 = 40.0;

/// The smallest radius track of `kind` takes, m.
fn kind_min_radius(kind: TrackKind) -> f64 {
    kind.spec().min_radius
}

#[cfg(test)]
impl TrackApi {
    // ---- doubling up (T-708): Add a track replaced it in the game (T-4024); the tests build old quad with it

    /// Double up: an express pair beside double track, as blueprint, making it quad. One undoable
    /// edit. The rules are in docs/track-and-service.md 6.1 ("Doubling up").
    /// No crossovers go in (T-1688): the player places crossing track where it is wanted.
    pub fn double_up(&mut self, edge: u32) -> u32 {
        let (op, nn, ne) = match self.double_up_op(edge) {
            Ok(v) => v,
            Err(i) => return self.refuse(i),
        };
        let r = self.run(op);
        if r != 0 {
            self.release(&nn, &ne);
        }
        r
    }

    /// What `double_up` would add to the blueprint, US$M, or -1 when it would be refused
    /// (`issue_kinds()` says why).
    pub fn preview_double_up(&mut self, edge: u32) -> f64 {
        let (op, nn, ne) = match self.double_up_op(edge) {
            Ok(v) => v,
            Err(i) => {
                self.refuse(i);
                return -1.0;
            }
        };
        let r = self.w.trial(op);
        self.release(&nn, &ne);
        let cost = r.as_ref().map_or(-1.0, |r| r.cost_after - r.cost_before);
        self.done(r.map(|mut r| {
            r.dirty = Default::default();
            r
        }));
        self.last = None;
        cost
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-3949: the pieces in a bundle, as threes: edge, bundle id, slot. Read with every state, so no geometry: the
    /// track hover counts 4 tracks where another slot of the bundle has double track.
    pub fn edge_bundles(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.edge_count() as u32)
            .filter(|&e| net.edge_ok(e) && net.edge_bundle[e as usize].is_some())
            .flat_map(|e| {
                let b = net.edge_bundle[e as usize];
                [e, b.id, b.slot as u32]
            })
            .collect()
    }
}

#[cfg(test)]
impl TrackApi {
    /// The double-up edit on the left of the piece's own direction, else on its right where the
    /// left is refused; the left's problems when both are.
    ///
    /// T-1678: the run stops short of a piece with a curve too tight for the pair beside it on
    /// that side, a side that needs no such stop first; the selected piece having one refuses.
    pub(super) fn double_up_op(&mut self, edge: u32) -> Result<(Op, Vec<u32>, Vec<u32>), Issue> {
        self.double_up_try(edge, |a, op| a.w.trial(op.clone()).map(|_| ())).map(|(op, nn, ne, _)| (op, nn, ne))
    }

    /// `double_up_op`'s edits in the order it tries them, the first that `fits` takes, and the run's pieces it covers.
    fn double_up_try(&mut self, edge: u32, mut fits: impl FnMut(&mut Self, &Op) -> Result<(), Vec<Issue>>) -> Result<(Op, Vec<u32>, Vec<u32>, Vec<u32>), Issue> {
        let (full_run, full_nodes) = self.double_run(edge)?;
        let at = full_run.iter().position(|r| r.0 == edge).unwrap_or(0);
        let mut first_err = None;
        for trim in [false, true] {
            for side in [1.0, -1.0] {
                let mut tight = vec![];
                let (mut run, mut nodes) = (&full_run[..], &full_nodes[..]);
                let (mut op, mut nn, mut ne) = self.double_side(run, nodes, side, &mut tight)?;
                if tight.is_empty() == trim {
                    self.release(&nn, &ne); // the first round tries whole runs, the second the rest
                    continue;
                }
                if trim {
                    self.release(&nn, &ne);
                    if let Some(&(_, j)) = tight.iter().find(|t| t.0 == at) {
                        first_err.get_or_insert(vec![Issue::Geom { edge, issue: GeomIssue::RadiusTooSmall(j) }]);
                        continue;
                    }
                    let lo = tight.iter().map(|t| t.0).filter(|&t| t < at).max().map_or(0, |t| t + 1);
                    let hi = tight.iter().map(|t| t.0).filter(|&t| t > at).min().unwrap_or(full_run.len());
                    (run, nodes) = (&full_run[lo..hi], &full_nodes[lo..=hi]);
                    (op, nn, ne) = self.double_side(run, nodes, side, &mut vec![])?;
                }
                match fits(self, &op) {
                    Ok(()) => return Ok((op, nn, ne, run.iter().map(|r| r.0).collect())),
                    Err(e) => {
                        self.release(&nn, &ne);
                        first_err.get_or_insert(e);
                    }
                }
            }
        }
        // the left's own issues, through `refuse`'s single slot: the first stands for them all
        let mut e = first_err.unwrap_or_default();
        Err(if e.is_empty() { Issue::NoSuchEdge { edge } } else { e.swap_remove(0) })
    }

    /// The run a double-up covers: the pieces in order (edge, and whether it runs b to a) and the
    /// nodes from end to end, starting from `edge`'s a end. It carries on through plain joints and
    /// stations into double track, and stops at a junction, a track end, other track counts or track that has a pair beside it already.
    pub(super) fn double_run(&self, edge: u32) -> Result<(Vec<(u32, bool)>, Vec<u32>), Issue> {
        let net = &self.w.net;
        if !net.edge_ok(edge) {
            return Err(Issue::NoSuchEdge { edge });
        }
        if net.edge_tracks[edge as usize] != 2 {
            return Err(Issue::Tracks { edge });
        }
        let kind = pair_kind(net.edge_kind[edge as usize]);
        // T-3949: a pair in its bundle beside its middle
        let doubled = |e: u32| self.pair_beside(e, net.edge_len[e as usize] / 2.0).is_some();
        if doubled(edge) {
            return Err(Issue::Alongside { edge });
        }
        let mut run = vec![(edge, false)];
        let mut nodes = vec![net.edge_a[edge as usize], net.edge_b[edge as usize]];
        // `back`: walking out of the a end, so pieces go in at the front
        for back in [false, true] {
            loop {
                let (node, from) = if back { (nodes[0], run[0].0) } else { (*nodes.last().unwrap(), run.last().unwrap().0) };
                let p = &net.node_ports[node as usize];
                if p.n != 2 || p.side[0] == p.side[1] {
                    break;
                }
                let Some(&c) = p.ends().iter().find(|&&c| c >> 1 != from) else { break };
                let e = c >> 1;
                if run.iter().any(|r| r.0 == e) || net.edge_tracks[e as usize] != 2 || pair_kind(net.edge_kind[e as usize]) != kind || doubled(e) {
                    break;
                }
                // c & 1 is the end of e at `node`: walking forward, e runs a to b when that is its a
                let far = net.end_node(e, 1 - (c & 1));
                if back {
                    run.insert(0, (e, c & 1 == 0));
                    nodes.insert(0, far);
                } else {
                    run.push((e, c & 1 == 1));
                    nodes.push(far);
                }
            }
        }
        Ok((run, nodes))
    }

    /// `double_up_op` on one side: 1 left of the run's direction, -1 right. `tight` gets each
    /// piece whose pair has a curve under the minimum radius, with that corner's index.
    pub(super) fn double_side(&mut self, run: &[(u32, bool)], nodes: &[u32], side: f64, tight: &mut Vec<(usize, usize)>) -> Result<(Op, Vec<u32>, Vec<u32>), Issue> {
        let scaled = self.w.net.frame().scaled();
        let shapes: Vec<Vec<Pi>> = run
            .iter()
            .map(|&(e, rev)| {
                let mut d = self.editable(e).expect("a live edge");
                if rev {
                    d.pis.reverse();
                    std::mem::swap(&mut d.a, &mut d.b);
                }
                vertices_of(&self.w.net, &d, &[])
            })
            .collect();
        let last = nodes.len() - 1;
        let (mut ops, mut nn, mut ne) = (vec![], vec![], vec![]);
        // each node's partner on the express pair: None at a junction end, where it swings in
        let mut beside: Vec<Option<(u32, f64, f64)>> = vec![];
        for (i, &n) in nodes.iter().enumerate() {
            let net = &self.w.net;
            let ni = n as usize;
            if i == last && n == nodes[0] {
                beside.push(beside[0]); // a ring: back where it started
                continue;
            }
            let end = i == 0 || i == last;
            let ports = net.node_ports[ni].n;
            if end && ports >= 3 {
                beside.push(None);
                continue;
            }
            let (x, y) = if i < last { express_end(&shapes[i], 0, side, scaled) } else { express_end(&shapes[i - 1], 1, side, scaled) };
            if end {
                if let Some(m) = loose_near(net, n, x, y) {
                    beside.push(Some((m, net.node_x[m as usize], net.node_y[m as usize])));
                    continue;
                }
            }
            let m = self.w.net.alloc_node();
            nn.push(m);
            ops.push(Op::Node { id: m, data: Some(NodeData { x, y, level: self.w.net.node_level[ni], flying: false }) });
            beside.push(Some((m, x, y)));
        }
        // T-3949: the run and its new pair are one bundle; carrying on a loose pair beside an end, that pair's
        let met = [beside[0], beside[last]].into_iter().flatten().map(|o| end_bundle(&self.w.net, o.0)).find(|b| b.is_some());
        let pair = match met {
            Some(b) => [Bundle { id: b.id, slot: 1 - b.slot.min(1) }, b],
            None => {
                let id = self.w.net.new_bundle();
                [Bundle { id, slot: 0 }, Bundle { id, slot: 1 }]
            }
        };
        for &(e, _) in run {
            if let Some(d) = self.w.net.edge_data(e).filter(|d| d.bundle != pair[0]) {
                ops.push(Op::Edge { id: e, data: Some(EdgeData { bundle: pair[0], ..d }) });
            }
        }
        for (i, verts) in shapes.iter().enumerate() {
            let (a, b) = (beside[i], beside[i + 1]);
            let Some((ex, _, _)) = express_verts(verts, 1, verts.len() - 2, scaled, side, a.map(|o| (o.1, o.2)), b.map(|o| (o.1, o.2))) else {
                self.release(&nn, &ne);
                return Err(Issue::Geom { edge: run[i].0, issue: GeomIssue::ZeroLeg(0) });
            };
            if let Some(j) = geom::fit_in(&ex, scaled).issues.iter().find_map(|g| if let GeomIssue::RadiusTooSmall(j) = g { Some(*j) } else { None }) {
                tight.push((i, j));
            }
            let id = self.w.net.alloc_edge();
            ne.push(id);
            let (na, nb) = (a.map_or(nodes[i], |o| o.0), b.map_or(nodes[i + 1], |o| o.0));
            ops.extend(Op::lay(id, EdgeData { a: na, b: nb, tracks: Tracks::new(2), pis: ex[1..ex.len() - 1].to_vec(), built: false, off: false, thru: vec![], kind: pair_kind(self.w.net.edge_kind[run[i].0 as usize]), sep: false, day: 0, limit: 0, ramp: 0, bundle: pair[1] }));
        }
        Ok((Op::Batch(ops), nn, ne))
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// Edges of high-speed track (T-817).
    pub fn hsr_edges(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && net.edge_hsr(e)).collect()
    }
}

/// The kind of the express pair beside a piece of `kind` (T-3166): its own, except street tram
/// track, whose pair is off-street tram track. A run covers pieces of one such kind.
#[cfg(test)]
fn pair_kind(kind: TrackKind) -> TrackKind {
    if kind == TrackKind::StreetTram { TrackKind::Tram } else { kind }
}

//! Add a track (T-4024) and doubling up (T-708, kept for the tests' old quad).

use super::*;
use crate::track::addtrack::{added_track_way, Addition, Laying, NewTrack};
use crate::track::ends::MEET_M;
use crate::track::lateral::{ramp_lens, Shape, TrackEase};

/// T-4024: what `TrackApi::add_track` would do: the ops of one edit (tracks, lines moved),
/// each picked segment's piece ids and outcome (`None` when it takes a track, `Some(issue)` when skipped).
pub(super) struct AddPlan {
    pub ops: Vec<Op>,
    pub segs: Vec<Vec<u32>>,
    pub reasons: Vec<Option<Issue>>,
    pub trial: Result<EditResult, Vec<Issue>>,
}

impl AddPlan {
    pub fn done(&self) -> usize {
        self.reasons.iter().filter(|r| r.is_none()).count()
    }

    pub fn total(&self) -> usize {
        self.reasons.len()
    }

    pub fn why(&self) -> Option<Issue> {
        self.reasons.iter().flatten().next().cloned()
    }

    pub fn skipped(&self) -> impl Iterator<Item = u32> + '_ {
        self.segs
            .iter()
            .zip(&self.reasons)
            .filter(|(_, r)| r.is_some())
            .flat_map(|(pieces, _)| pieces.iter().copied())
    }
}

#[wasm_bindgen]
impl TrackApi {
    // ---- Add a track (T-4024)

    /// Add a track: one more track on each segment of `edges` (each picked piece's stretch out to the next junction,
    /// track end, change of track count or kind, through plain joints and stations), on `side` of the first picked
    /// piece's direction (1 left, -1 right; 0 the side with more room, the left where neither has less). The new
    /// track joins a free end it lines up with and takes its way. Otherwise it stays loose at that end.
    /// Along the segment it carries on from piece to piece. One undoable blueprint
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
    /// segments asked for]`, followed by the piece ids of every skipped segment (in segment order) when ok and
    /// `done < total`, or `[-1, 0, segments]` when refused. `issue_kinds()` gives the first refused segment's
    /// reason either way.
    pub fn preview_add_track(&mut self, edges: &[u32], side: i32) -> Vec<f64> {
        let p = match self.add_track_plan(edges, side) {
            Ok(p) => p,
            Err(i) => {
                self.refuse(i);
                return vec![-1.0, 0.0, self.segments_of(edges).len() as f64];
            }
        };
        let why = p.why();
        let done = p.done();
        let total = p.total();
        let skipped: Vec<f64> = if done < total { p.skipped().map(|e| e as f64).collect() } else { vec![] };
        let r = p.trial;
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
            return vec![-1.0, 0.0, total as f64];
        }
        let mut out = vec![price, done as f64, total as f64];
        out.extend(skipped);
        out
    }

    /// T-7175 (R107): add one track on `side` (1 left, -1 right of the station's picture piece looking a to b)
    /// along station `node`'s platform box (`platform_reach + STATION_TRIM_MARGIN_M` each side), with loose ends.
    pub fn add_platform_track(&mut self, node: u32, side: i32) -> u32 {
        match self.platform_track_plan(node, side) {
            Ok((ops, fresh)) => {
                let r = self.run(Op::Batch(ops));
                if r != 0 {
                    self.release(&fresh.0, &fresh.1);
                }
                r
            }
            Err(i) => self.refuse(i),
        }
    }

    /// T-7175: preview of `add_platform_track(node, side)` in `preview_add_track`'s shape:
    /// `[price, 1, 1]` when ok, `[-1, 0, 1]` when refused (`issue_kinds()` gives the reason).
    pub fn preview_add_platform_track(&mut self, node: u32, side: i32) -> Vec<f64> {
        let (ops, fresh) = match self.platform_track_plan(node, side) {
            Ok(p) => p,
            Err(i) => {
                self.refuse(i);
                return vec![-1.0, 0.0, 1.0];
            }
        };
        let r = self.w.trial(Op::Batch(ops));
        self.release(&fresh.0, &fresh.1);
        let price = r.as_ref().map_or(-1.0, |r| r.cost_after - r.cost_before);
        let ok = r.is_ok();
        self.done(r.map(|mut r| {
            r.dirty = Default::default();
            r
        }));
        self.last = None;
        if ok { vec![price, 1.0, 1.0] } else { vec![-1.0, 0.0, 1.0] }
    }
}

impl TrackApi {
    fn platform_track_plan(&mut self, node: u32, side: i32) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        let left = side > 0;
        let wins = self.w.net.platform_windows(node)?;
        self.w.station_add_ops(
            node,
            |tracks, rh, rev| {
                let l = left != rev;
                vec![(added_track_way(tracks, l, rh), l)]
            },
            wins,
            true,
            false,
            |_, _, _, _| Ok(()),
        )
    }
    /// The segments of `edges` (`track_segment`), each once, in the order first picked; crossovers and dead pieces
    /// left out.
    fn segments_of(&self, edges: &[u32]) -> Vec<(Vec<(u32, bool)>, Vec<u32>)> {
        let net = &self.w.net;
        let mut out: Vec<(Vec<(u32, bool)>, Vec<u32>)> = vec![];
        for &e in edges {
            if !net.edge_ok(e) || net.edge_recs[e as usize].is_crossover() || out.iter().any(|s| s.0.iter().any(|r| r.0 == e)) {
                continue;
            }
            out.push(net.track_segment(e));
        }
        out
    }

    /// T-4024, T-6954, T-6962: `add_track`'s plan. Tries the whole pick first (first-choice side, joined), then once
    /// more without blamed segments; remaining segments are tried on top of what was accepted so clashing segments are
    /// skipped instead of refusing the whole Add.
    pub(super) fn add_track_plan(&mut self, edges: &[u32], side: i32) -> Result<AddPlan, Issue> {
        let segs = self.segments_of(edges);
        let total = segs.len();
        if total == 0 {
            let edge = edges.iter().copied().find(|&e| self.w.net.edge_ok(e)).ok_or(Issue::NoSuchEdge { edge: edges.first().copied().unwrap_or(0) })?;
            self.w.net.can_add_track(edge)?;
            return Err(Issue::AddTrack { edge, why: "NoFit" });
        }
        // Carry the side across shared end nodes where the two segments run through (opposite port sides);
        // segments not reached start their own walk from the heading rule.
        let (first, first_rev) = segs[0].0[0];
        let left = match side {
            0 => self.roomier_left(first),
            s => {
                let l = s > 0;
                match edges.first().copied().filter(|&e| self.w.net.edge_ok(e) && self.w.net.edge_recs[e as usize].is_crossover()) {
                    Some(pick0) => l == (self.same_way(pick0, first) != first_rev),
                    None => l,
                }
            }
        };
        let port_side = |node: u32, c: u32| -> Option<u8> {
            let p = self.w.net.ports_at(node);
            p.ends().iter().position(|&x| x == c).map(|k| p.side[k])
        };
        let seg_ends = |run: &[(u32, bool)], nodes: &[u32]| -> [(u32, u8, Option<u8>); 2] {
            let (f0, l0) = (run[0], *run.last().unwrap());
            let (n0, n1) = (nodes[0], *nodes.last().unwrap());
            [
                (n0, 0u8, port_side(n0, (f0.0 << 1) | u32::from(f0.1))),
                (n1, 1u8, port_side(n1, (l0.0 << 1) | u32::from(!l0.1))),
            ]
        };
        let mut at_node: HashMap<u32, Vec<(usize, u8, Option<u8>)>> = HashMap::new();
        for (idx, (run, nodes)) in segs.iter().enumerate() {
            for (node, end_i, ps) in seg_ends(run, nodes) {
                at_node.entry(node).or_default().push((idx, end_i, ps));
            }
        }
        let mut walked: Vec<Option<bool>> = vec![None; total];
        for start in 0..total {
            if walked[start].is_some() {
                continue;
            }
            walked[start] = Some(if start == 0 {
                left
            } else {
                left == self.same_way(first, segs[start].0[0].0)
            });
            let mut queue = std::collections::VecDeque::from([start]);
            while let Some(i) = queue.pop_front() {
                let lft_i = walked[i].unwrap();
                let (run, nodes) = &segs[i];
                for (node, end_i, side_i) in seg_ends(run, nodes) {
                    let Some(si) = side_i else { continue };
                    if let Some(adj) = at_node.get(&node) {
                        for &(j, end_j, side_j) in adj {
                            if walked[j].is_none() && side_j.is_some_and(|sj| sj != si) {
                                walked[j] = Some(if end_i != end_j { lft_i } else { !lft_i });
                                queue.push_back(j);
                            }
                        }
                    }
                }
            }
        }
        let lfts: Vec<bool> = walked.into_iter().map(Option::unwrap).collect();
        let mut piece_to_seg: HashMap<u32, usize> = HashMap::new();
        for (idx, (run, _)) in segs.iter().enumerate() {
            for &(e, _) in run {
                piece_to_seg.insert(e, idx);
            }
        }
        let first_choice: Vec<Option<Vec<Op>>> = segs
            .iter()
            .enumerate()
            .map(|(idx, (run, nodes))| self.segment_ops(run, nodes, lfts[idx], true).ok())
            .collect();
        let mut in_batch = vec![false; total];
        let mut batch_ops: Vec<Op> = vec![];
        let mut batch_trial: Option<EditResult> = None;
        let mut reasons: Vec<Option<Issue>> = vec![None; total];

        let cands: Vec<usize> = (0..total).filter(|&idx| first_choice[idx].is_some()).collect();
        if !cands.is_empty() {
            let try_ops: Vec<Op> = cands.iter().flat_map(|&idx| first_choice[idx].as_ref().unwrap().iter().cloned()).collect();
            match self.w.trial(Op::Batch(try_ops.clone())) {
                Ok(res) => {
                    for &idx in &cands {
                        in_batch[idx] = true;
                    }
                    batch_ops = try_ops;
                    batch_trial = Some(res);
                }
                Err(issues) => {
                    let cand_pieces: Vec<u32> = cands.iter().flat_map(|&idx| segs[idx].0.iter().map(|&(e, _)| e)).collect();
                    let blamed = super::rebuild::blamed_pieces(&self.w.net, &cand_pieces, &issues);
                    let mut is_blamed = vec![false; total];
                    let mut any_blamed = false;
                    for e in blamed {
                        if let Some(&idx) = piece_to_seg.get(&e) {
                            if !is_blamed[idx] {
                                is_blamed[idx] = true;
                                any_blamed = true;
                            }
                        }
                    }
                    if any_blamed {
                        let rest: Vec<usize> = cands.into_iter().filter(|&idx| !is_blamed[idx]).collect();
                        if !rest.is_empty() {
                            let rest_ops: Vec<Op> = rest.iter().flat_map(|&idx| first_choice[idx].as_ref().unwrap().iter().cloned()).collect();
                            if let Ok(res) = self.w.trial(Op::Batch(rest_ops.clone())) {
                                for &idx in &rest {
                                    in_batch[idx] = true;
                                }
                                batch_ops = rest_ops;
                                batch_trial = Some(res);
                            }
                        }
                    }
                }
            }
        }

        // Build each remaining segment's tries on the untouched world before anything is kept.
        let alone_tries: Vec<(usize, Vec<Result<Vec<Op>, Issue>>)> = (0..total)
            .filter(|&idx| !in_batch[idx])
            .map(|idx| (idx, self.segment_tries(&segs[idx].0, &segs[idx].1, lfts[idx], side)))
            .collect();
        let mut step2_placed: Vec<(usize, Vec<Op>)> = vec![];
        let mut kept = KeptTrial::default();
        let mut batch_kept = batch_ops.is_empty();
        for (idx, tries) in alone_tries {
            match self.try_segment_kept(&mut kept, &mut batch_kept, &batch_ops, segs[idx].0[0].0, tries) {
                Ok(seg) => step2_placed.push((idx, seg)),
                Err(i) => reasons[idx] = Some(i),
            }
        }
        self.w.roll_back_kept(kept);

        if !reasons.iter().any(Option::is_none) {
            let why = reasons.into_iter().flatten().next();
            return Err(why.unwrap_or(Issue::AddTrack { edge: first, why: "NoFit" }));
        }
        let mut ops = batch_ops.clone();
        for (_, seg) in &step2_placed {
            ops.extend(seg.iter().cloned());
        }
        let trial = if step2_placed.is_empty() {
            Ok(batch_trial.expect("accepted batch trial"))
        } else {
            match self.w.trial(Op::Batch(ops.clone())) {
                Ok(res) => Ok(res),
                Err(issues) => {
                    let first_err = issues.into_iter().next();
                    let map_fallback = |idx: usize| match &first_err {
                        Some(i) => Self::map_add_track_issue(segs[idx].0[0].0, i.clone()),
                        None => Issue::AddTrack { edge: segs[idx].0[0].0, why: "NoFit" },
                    };
                    if let Some(res) = batch_trial {
                        for (idx, _) in step2_placed {
                            reasons[idx] = Some(map_fallback(idx));
                        }
                        ops = batch_ops;
                        Ok(res)
                    } else {
                        let mut it = step2_placed.into_iter();
                        let (_, first_ops) = it.next().expect("non-empty step2_placed");
                        for (idx, _) in it {
                            reasons[idx] = Some(map_fallback(idx));
                        }
                        ops = first_ops;
                        self.w.trial(Op::Batch(ops.clone()))
                    }
                }
            }
        };
        let segs = segs.into_iter().map(|(run, _)| run.into_iter().map(|(e, _)| e).collect()).collect();
        Ok(AddPlan { ops, segs, reasons, trial })
    }

    fn map_add_track_issue(edge: u32, issue: Issue) -> Issue {
        match issue {
            Issue::Tracks { .. } | Issue::Crossing { .. } => Issue::AddTrack { edge, why: "NoFit" },
            i => i,
        }
    }

    fn segment_tries(&self, run: &[(u32, bool)], nodes: &[u32], lft: bool, side: i32) -> Vec<Result<Vec<Op>, Issue>> {
        let sides: &[bool] = if side == 0 { &[lft, !lft] } else { &[lft] };
        let ring = nodes.first() == nodes.last();
        let mut tries = Vec::new();
        for &try_left in sides {
            // A refused join must not cost the player an otherwise valid segment.
            for connect in [true, false] {
                match self.segment_ops(run, nodes, try_left, connect) {
                    Ok(seg) => {
                        tries.push(Ok(seg));
                        if ring {
                            break;
                        }
                    }
                    Err(i) => {
                        tries.push(Err(i));
                        break;
                    }
                }
            }
        }
        tries
    }

    fn try_segment_kept(
        &mut self,
        kept: &mut KeptTrial,
        batch_kept: &mut bool,
        batch_ops: &[Op],
        edge0: u32,
        tries: Vec<Result<Vec<Op>, Issue>>,
    ) -> Result<Vec<Op>, Issue> {
        let mut seg_err: Option<Issue> = None;
        for t in tries {
            match t {
                Err(i) => {
                    seg_err.get_or_insert(i);
                }
                Ok(seg) => {
                    if !*batch_kept {
                        let r = self.w.keep_trial(kept, Op::Batch(batch_ops.to_vec()), |_| vec![]);
                        debug_assert!(r.is_ok(), "accepted batch refused on keep: {r:?}");
                        *batch_kept = true;
                    }
                    match self.w.keep_trial(kept, Op::Batch(seg.clone()), |_| vec![]) {
                        Ok(()) => return Ok(seg),
                        Err(mut v) => {
                            let i = v.swap_remove(0);
                            seg_err.get_or_insert(Self::map_add_track_issue(edge0, i));
                        }
                    }
                }
            }
        }
        Err(seg_err.unwrap_or(Issue::AddTrack { edge: edge0, why: "NoFit" }))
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
    fn segment_ops(&self, run: &[(u32, bool)], nodes: &[u32], left: bool, connect: bool) -> Result<Vec<Op>, Issue> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let e0 = run[0].0;
        net.can_add_track(e0)?;
        let ring = nodes.first() == nodes.last();
        let join_at = |m: u32| if !connect && !ring && (m == nodes[0] || m == *nodes.last().unwrap()) { Join::Loose } else { Join::Auto };
        let pieces = run.iter().map(|&(e, rev)| {
            let d = net.edge_data(e).ok_or(Issue::NoSuchEdge { edge: e })?;
            // the segment's left is the piece's left (slot 0) where it runs a to b
            let left_side = left != rev;
            let new_way = added_track_way(&d.tracks, left_side, rh);
            let join = [d.a, d.b].map(join_at);
            let news = vec![NewTrack { left: left_side, way: new_way }];
            Ok(Addition { edge: e, data: d, news, join, spans: &[] })
        });
        let mut ops = vec![];
        let built = net.add_tracks_on(pieces, Laying::Segment, true, true)?;
        if connect && !ring {
            let added = built.iter().zip(run).map(|((e, _, keys, _), &(_, rev))| (*e, rev, keys[0].0)).collect();
            ops.push(Op::Laid(LaidEnds { added: vec![added], ..Default::default() }));
        }
        for (e, widened, _, _) in built {
            let laid = LaidEnds::gained(net, e, &widened);
            ops.push(Op::Edge { id: e, data: Some(widened) });
            ops.push(Op::Laid(laid));
        }
        Ok(ops)
    }

    /// T-6186 (R70): a single drawn with no corners between the two end nodes of an existing piece `P` whose centre line
    /// it follows (`trial_verts` from the plain route) joins `P` as one more track on the side both its ends lie, keeping
    /// every existing rail and way put.
    pub(super) fn drawn_added_track(&mut self, ends: &[f64], pis: &[f64], tracks: u8, trial_verts: &[Pi]) -> Option<Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue>> {
        if tracks != 1 || !pis.is_empty() {
            return None;
        }
        let [Some(_), Some(_)] = self.pick_at else { return None };
        let want_kind = self.route_kind_of(1);
        if want_kind.is_busway() {
            return None;
        }
        let net = &self.w.net;
        let ([End::Node(n0), End::Node(n1)], [Some(pk0), Some(pk1)]) = super::draw::resolve_plain_ends(net, ends, self.pick_at, tracks)? else {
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
            let pt = &net.ports_at(node);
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
            if net.can_add_track(p).is_err()
                || net.end_node(p, 1 - w0 as u32) != n1
                || net.edge_kind[p as usize] != want_kind
                || !net.platforms_on(p, 0.0).is_empty()
                || net.host_run(p).is_some()
            {
                continue;
            }
            // Widening copies stored ramps. A gap to the linked rail is outside that profile.
            if let [r] = net.edge_recs[p as usize].recs() {
                if [p << 1, p << 1 | 1].into_iter().any(|end| net.linked_rail_source(end)
                    .is_some_and(|other| net.rail_gap_at_join([(end, r.key), other]) > MEET_M)) {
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
        // The drawn direction is resolved after linking to the two picked tracks.
        let news = vec![NewTrack { left: cand.left, way: 0 }];
        let piece = Addition { edge: p, data: d.clone(), news, join: [Join::Link; 2], spans: &[] };
        let (_, mut widened, keys, _) = match net.add_tracks_on([Ok(piece)], Laying::Segment, true, true) {
            Ok(mut items) => items.pop()?,
            Err(issue) => return Some(Err(issue)),
        };
        let (new_key, new_slot) = keys[0];
        let new_own_off = widened.tracks.slot_off_m(new_slot);

        // Only the remainder beyond the copied neighbour ramps needs a Smooth ramp.
        let p_len = self.w.net.edge_len[p as usize];
        let ease_d = [cand.laid_in_p[0] - new_own_off, cand.laid_in_p[1] - new_own_off];
        let adj_own = self.w.net.track_own(p, adj_key);
        let rem = [
            ease_d[0] - (self.w.net.track_laid_at(p, adj_key, 0.0) - adj_own),
            ease_d[1] - (self.w.net.track_laid_at(p, adj_key, p_len) - adj_own),
        ];
        let rlen = ramp_lens(rem.map(f64::abs), p_len, |_| true);
        if rem.iter().any(|v| v.abs() > 1e-4) && rlen.iter().any(|&x| x > 1e-6) {
            let mut eases = widened.tracks.eases().to_vec();
            eases.push(TrackEase::from_m(new_key, rem, [0.0, p_len], rlen, Shape::Smooth));
            widened.tracks.set_eases(eases);
        }

        let laid = LaidEnds::gained(&self.w.net, p, &widened);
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
        ops.push(Op::Laid(laid));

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
        self.route_arc.clear();
        self.route_bridged.clear();
        self.route_express.clear();
        self.bridge_refused = false;
        self.route_levels = false;
        self.route_express_first = None;
        self.preview_dots.clear();
        Some(Ok((Op::Batch(ops), verts, vec![], vec![])))
    }

}

/// T-4024: how far the bar's Add a track looks for other track beside a segment, m.
const ROOM_REACH_M: f64 = 40.0;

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
        self.edge_bundles_from(0..self.w.net.edge_count() as u32)
    }

    pub fn edge_bundles_of(&self, ids: &[u32]) -> Vec<u32> {
        self.edge_bundles_from(ids.iter().copied())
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
                let p = &net.ports_at(node);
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
        let outer_m = outer_offset_at(2, self.route_pitch);
        let offset = beside::pair_gap(self.route_pitch, outer_m, outer_m);
        let shapes: Vec<Vec<Pi>> = run
            .iter()
            .map(|&(e, rev)| {
                let mut d = self.w.net.edge_data(e).expect("a live edge");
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
            let ports = net.port_count(ni as u32);
            if end && ports >= 3 {
                beside.push(None);
                continue;
            }
            let (x, y) = if i < last { express_end(&shapes[i], 0, side, offset, scaled) } else { express_end(&shapes[i - 1], 1, side, offset, scaled) };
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
            let Some((ex, _, _)) = express_verts(verts, 1, verts.len() - 2, scaled, side, offset, MIN_RADIUS, a.map(|o| (o.1, o.2, false)), b.map(|o| (o.1, o.2, false))) else {
                self.release(&nn, &ne);
                return Err(Issue::Geom { edge: run[i].0, issue: GeomIssue::ZeroLeg(0) });
            };
            if let Some(j) = geom::fit_in(&ex, scaled).issues.iter().find_map(|g| if let GeomIssue::RadiusTooSmall(j) = g { Some(*j) } else { None }) {
                tight.push((i, j));
            }
            let id = self.w.net.alloc_edge();
            ne.push(id);
            let (na, nb) = (a.map_or(nodes[i], |o| o.0), b.map_or(nodes[i + 1], |o| o.0));
            ops.extend(Op::lay(id, EdgeData { a: na, b: nb, tracks: Tracks::new(2), pis: ex[1..ex.len() - 1].to_vec(), built: false, off: false, kind: pair_kind(self.w.net.edge_kind[run[i].0 as usize]), sep: false, day: 0, limit: 0, ramp: 0, bundle: pair[1] }));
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

impl TrackApi {
    fn edge_bundles_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let net = &self.w.net;
        ids
            .filter(|&e| net.edge_ok(e) && net.edge_bundle[e as usize].is_some())
            .flat_map(|e| {
                let b = net.edge_bundle[e as usize];
                [e, b.id, b.slot as u32]
            })
            .collect()
    }
}

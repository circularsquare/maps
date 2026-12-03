//! Add a track (T-4024) and doubling up (T-708, kept for the tests' old quad).

use super::*;
use crate::track::compile::{default_way, WAY_AB, WAY_BA};
use crate::track::net::{face_plan, PlatformAt, PlatformsAt, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
use crate::track::tracks::{TrackRec, MAX_TRACKS};

/// T-4024: what `TrackApi::add_track` would do: the ops of one edit (tracks, stations pinned to slots, lines moved),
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
        let fresh = self.fresh_nodes(&p.ops);
        let r = self.run(Op::Batch(p.ops));
        if r != 0 {
            self.release(&fresh, &[]);
        }
        r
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
        let fresh = self.fresh_nodes(&p.ops);
        let r = self.w.trial(Op::Batch(p.ops));
        self.release(&fresh, &[]);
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
    /// track whose way changed (two-way single track made double) moved or the edit refused naming one, as a way
    /// change is (`way_lines`). T-4520: on constructed track that track runs both ways until Construct (held), so its
    /// lines stay where they are, and the refusal is the one the way change would give at Construct.
    pub(super) fn add_track_plan(&mut self, edges: &[u32], side: i32) -> Result<AddPlan, Issue> {
        let (mut p, moves) = self.with_clear(|a, remap| {
            // (a piece that joined another is picked by the one it joined, the side turned where it ran against it)
            let turned = super::draw::remapped(edges.first().copied().unwrap_or(0), remap).1;
            let edges: Vec<u32> = edges.iter().map(|&e| super::draw::remapped(e, remap).0).collect();
            a.add_track_plan_on(&edges, if turned { -side } else { side })
        })?;
        p.ops.splice(0..0, moves);
        Ok(p)
    }

    fn add_track_plan_on(&mut self, edges: &[u32], side: i32) -> Result<AddPlan, Issue> {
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
        let (mut ops, mut pieces, mut why, mut done, mut shifted) = (vec![], vec![], None, 0, vec![]);
        for (run, nodes) in &segs {
            let lft = if run[0].0 == first { left } else { left == self.same_way(first, run[0].0) };
            let sides: &[bool] = if side == 0 { &[lft, !lft] } else { &[lft] };
            let mut seg_err: Option<Issue> = None;
            let mut accepted = false;
            for &try_left in sides {
                match self.segment_ops(run, nodes, try_left) {
                    Ok((seg, moved)) => match self.w.trial(Op::Batch(seg.clone())) {
                        Ok(_) => {
                            done += 1;
                            pieces.extend(run.iter().map(|r| r.0));
                            ops.extend(seg);
                            shifted.extend(moved);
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
                    Err(i @ Issue::StationClear { .. }) => return Err(i),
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
        // T-4771: the line picks at stations whose slots moved past the new track move with their platforms
        crate::track::world::plats_renamed(&self.w.net, &mut ops, |m, side, s| (side, if shifted.contains(&m) { s + 1 } else { s }));
        if ops.iter().any(|o| matches!(o, Op::Edge { data: Some(d), .. } if d.tracks.any_held())) {
            let after: Vec<Op> = ops
                .iter()
                .map(|o| match o {
                    Op::Edge { id, data: Some(d) } => Op::Edge { id: *id, data: Some(EdgeData { tracks: d.tracks.released(), ..d.clone() }) },
                    o => o.clone(),
                })
                .collect();
            self.way_lines(after, pieces.clone(), true, false).and_then(|p| self.plan_ops(p))?;
        }
        let (ops, _) = self.way_lines(ops, pieces, false, false).and_then(|p| self.plan_ops(p))?;
        // `plan_ops` wraps the batch: one op of the tracks, then the lines moved
        Ok(AddPlan { ops, done, total, why })
    }

    /// Whether pieces `e` and `f` run roughly the same way (their a-to-b bearings within a right angle).
    fn same_way(&self, e: u32, f: u32) -> bool {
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
    fn roomier_left(&self, e: u32) -> bool {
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

    /// T-4024: one segment's ops: each piece with one more track on the segment's `left` (or right), and the stations
    /// along it pinned to slots where a way would have two tracks there; and the stations by slot whose slots moved one
    /// past the new track. Refused with the reason the segment cannot take one.
    fn segment_ops(&self, run: &[(u32, bool)], nodes: &[u32], left: bool) -> Result<(Vec<Op>, Vec<u32>), Issue> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let (e0, n) = (run[0].0, net.edge_tracks[run[0].0 as usize] as usize);
        // T-4085: no limit of the game's own, only the model's (a path entry's track key)
        if n >= MAX_TRACKS {
            return Err(Issue::AddTrack { edge: e0, why: "NoFit" });
        }
        // a busway takes none; nor street tram track, whose more tracks would leave the street (doubling up laid its
        // pair as off-street tram track, T-3166), a call not made yet
        if net.edge_kind[e0 as usize].is_busway() || net.edge_kind[e0 as usize] == TrackKind::StreetTram {
            return Err(Issue::AddTrack { edge: e0, why: "NoFit" });
        }
        let ring = nodes.first() == nodes.last();
        let end = |m: u32| !ring && (m == nodes[0] || m == *nodes.last().unwrap());
        let (mut ops, mut shifted) = (vec![], vec![]);
        // per piece: the slot the new track takes, for the stations
        let mut at_slot: Vec<(u32, usize)> = vec![];
        for &(e, rev) in run {
            let d = net.edge_data(e).ok_or(Issue::NoSuchEdge { edge: e })?;
            // the segment's left is the piece's left (slot 0) where it runs a to b
            let s = if left != rev { 0 } else { n };
            // a bundle's ways as laid: a track held both ways until Construct by the way it takes then
            let ways = if n == 1 { net.slot_ways(e) } else { d.tracks.ways(rh) };
            // (beside a track taking its way from what it connects to, by the way it took, T-4775)
            let runs = if n == 1 { ways.clone() } else { net.run_ways_of(e, &d.tracks) };
            let beside = runs[if s == 0 { 0 } else { n - 1 }];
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
                let inward: Vec<u8> = if s == 0 { runs.clone() } else { runs.iter().rev().copied().collect() };
                inward.iter().find(|&&w| w != both).map_or(both, |&w| w ^ both)
            };
            all.insert(s, new_way);
            let key = (0..MAX_TRACKS as u8).find(|k| d.tracks.slot_of(*k).is_none()).unwrap_or(0);
            let join = [end(d.a), end(d.b)].map(|loose| if loose { Join::Loose } else { Join::Auto });
            let mut recs: Vec<TrackRec> = d.tracks.recs().iter().map(|r| TrackRec { join: r.join.map(|j| if j.side().is_some() && n == 1 { Join::Auto } else { j }), ..*r }).collect();
            // T-4085: on constructed track it waits in the blueprint for Construct
            recs.insert(s, TrackRec { key, way: 0, partner: None, join, end: [0; 2], planned: d.built, held: false, only: 0, set: false, off: None });
            for (r, off) in recs.iter_mut().zip(d.tracks.offs_widened(usize::from(s == 0), usize::from(s != 0))) {
                r.off = off;
            }
            // T-5240: keep existing tracks unmoved and offset the new track clear of any station platform box on side `s`.
            let m = n + 1;
            let def_m = |slot: usize| ((m - 1) as f64 / 2.0 - slot as f64) * TRACK_PITCH_M;
            let base_new_off = recs[s].off.map_or(def_m(s), |c| c as f64 / 100.0);
            let clear_off = self.station_clear_off(e, &d, s == 0, base_new_off);
            let def_cm = (def_m(s) * 100.0).round() as i16;
            let clear_cm = (clear_off * 100.0).round() as i16;
            recs[s].off = (clear_cm != def_cm).then_some(clear_cm);
            for (r, &w) in recs.iter_mut().zip(&all) {
                r.way = w;
            }
            if hold {
                recs[1 - s.min(1)].held = true;
            }
            let tracks = Tracks::from_recs(recs);
            self.tight_for(e, d.tracks.outer_off_m(), clear_off, kind_min_radius(d.kind))?;
            at_slot.push((e, s));
            ops.push(Op::Edge { id: e, data: Some(EdgeData { tracks, ..d }) });
        }
        // stations at the segment's nodes: a station by the node's axis where a way gets two tracks takes its
        // platforms by slot (`check_node`); one by slot has its slots moved past the new track
        for &m in nodes.iter().take(if ring { nodes.len() - 1 } else { nodes.len() }) {
            if net.platform_len(m) == 0 {
                continue;
            }
            let Some(sd) = net.station_data(m) else { continue };
            // where the new track is across the node, looking along its axis
            let p = &net.node_ports[m as usize];
            let Some((k, &(_, s))) = (0..p.n as usize).find_map(|k| at_slot.iter().find(|x| x.0 == p.end[k] >> 1).map(|x| (k, x))) else { continue };
            let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
            let shift = (if as_is { s } else { n - s }) == 0;
            let moved = |slot: u8| if shift { slot + 1 } else { slot };
            let shares = ops.iter().any(|o| matches!(o, Op::Edge { id, data: Some(d) } if [d.a, d.b].contains(&m) && at_slot.iter().any(|x| x.0 == *id) && d.tracks.shares_a_way(rh)));
            // a segment's end at a change of track count: the station moves onto the segment's piece, which has more tracks
            // after (T-4877, `with_clear`)
            let counts: Vec<usize> = p.ends().iter().map(|&c| net.edge_recs[(c >> 1) as usize].recs().len() + at_slot.iter().any(|x| x.0 == c >> 1) as usize).collect();
            let clear = Issue::StationClear { node: m, piece: p.end[k] >> 1 };
            let differ = counts.windows(2).any(|w| w[0] != w[1]);
            let at = if net.by_track(m) {
                if differ {
                    return Err(clear);
                }
                let mut at = sd.at.clone();
                at.slots_moved(moved);
                if shift {
                    shifted.push(m);
                }
                at
            } else if shares {
                // T-4770: a one-platform station too, on its one platform's track
                self.pinned_at(m, &counts, moved).ok_or(clear)?
            } else {
                continue;
            };
            if at != sd.at {
                ops.push(Op::Station { node: m, data: Some(StationData { at, ..sd }) });
            }
        }
        Ok((ops, shifted))
    }

    /// T-4770 (T-4758 stage 1): station `m`, its platforms by the node's axis today, with each on the track it serves now
    /// by slot (`axis_platform_slots`, through `moved`), as `check_node` takes them where the pieces there will have
    /// `counts` tracks. None where it cannot be: track ends of more than two pieces at `m`, pieces of different counts,
    /// or a platform on no track or on its other platform's.
    pub(super) fn pinned_at(&self, m: u32, counts: &[usize], moved: impl Fn(u8) -> u8) -> Option<PlatformsAt> {
        let net = &self.w.net;
        if net.node_ports[m as usize].n > 2 || counts.windows(2).any(|w| w[0] != w[1]) {
            return None;
        }
        let one = net.station_data(m)?.one;
        let slots = net.axis_platform_slots(m).map(|s| s.map(&moved));
        let fits = |k: usize| match slots[k] {
            Some(s) => (s as usize) < counts.first().copied().unwrap_or(0) && slots[1 - k] != Some(s),
            None => false,
        };
        let has = |k: usize| one == 0 || one as usize == k + 1;
        if (0..2).any(|k| has(k) && !fits(k)) {
            return None;
        }
        Some(PlatformsAt((0..2).filter(|&k| has(k)).filter_map(|k| slots[k].map(PlatformAt::Slot)).collect()))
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
        for m in net.anchors_on(e) {
            for (_, q) in net.node_platforms(m) {
                if let Some(PlatformAt::On { piece, key, face, .. }) = q.at() {
                    if piece == e && key == outer_key {
                        let all_faces = (face & FACE_SIDES) | (face_plan(face) & FACE_SIDES);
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
                let Some(k) = (0..p.n as usize).find(|&k| p.end[k] >> 1 == e) else { continue };
                let covered = if !net.by_track(m) {
                    true
                } else {
                    let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
                    let axis_slot = if as_is { outer_slot } else { n - 1 - outer_slot } as u8;
                    net.node_platforms(m).any(|(_, q)| matches!(q.at(), Some(PlatformAt::Slot(sl)) if sl == axis_slot))
                };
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
            ops.push(Op::Edge { id, data: Some(EdgeData { a: na, b: nb, tracks: Tracks::new(2), pis: ex[1..ex.len() - 1].to_vec(), built: false, off: false, thru: vec![], kind: pair_kind(self.w.net.edge_kind[run[i].0 as usize]), sep: false, day: 0, limit: 0, ramp: 0, bundle: pair[1] }) });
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

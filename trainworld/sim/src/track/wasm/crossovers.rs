//! T-3974 / T-4798 / T-3975: crossover geometry, free-spot finder and turnback crossover placement.
//!
//! A crossover is single track between two nodes split out of a piece of two or more tracks (`plan_crossover`), linked
//! at each end to one track across. Its speed is the highest its S allows up to the track's own (`Network::s_cap`).
//! `free_spans` and `spot_on_piece` are shared by turnback placement (T-4798) and the crossover placer (T-3975).

use super::*;
use super::draw::BRANCH_CLEAR;
use crate::track::net::{path_dir, path_edge, path_key, PathEntry, DAY_UNKNOWN};

/// How far from a platform's end a turnback crossover's nearer turnout may sit, m (`05-sim.md` 3).
pub(super) const TURNBACK_REACH_M: f64 = 200.0;
/// Most pieces walked through plain joints from a turning stop when looking for a crossover or a free spot.
const WALK_LEGS: usize = 8;

/// Result of planning a crossover on one piece (`TrackApi::plan_crossover`).
pub(super) struct PlannedCrossover {
    pub ops: Vec<Op>,
    pub verts: Vec<Pi>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub single: u32,
    pub single_end0: u32,
    pub ends: [(u32, [f64; 2]); 2],
    /// The three halves of the split piece: `[before lo, lo..hi, after hi]`.
    pub halves: [u32; 3],
    pub halves_data: [EdgeData; 3],
}

/// Metadata recorded for an auto-laid blueprint turnback crossover so cleanup only removes game-laid crossovers
/// and restores any buffer-stop track ways / station pin before rejoining the split halves.
#[derive(Clone, Debug, Default)]
pub(super) struct TurnbackRecord {
    /// Buffer-stop pieces whose arriving slot was changed to two-way: `(edge, slot, old_way, old_set)`.
    pub buffer_ways: Vec<(u32, usize, u8, bool)>,
    /// If a by-axis buffer-stop node station was pinned to slots, `(station, old_at, buf_edge)`.
    pub pinned_station: Option<(u32, crate::track::net::PlatformsAt, u32)>,
}

/// Result of planning one auto-placed turnback crossover (`TrackApi::plan_turnback_ops`).
struct PlannedTurnback {
    ops: Vec<Op>,
    nodes: Vec<u32>,
    edges: Vec<u32>,
    key: (u32, u32),
    record: TurnbackRecord,
}

/// A free spot for a turnback crossover on piece `edge` between `slots[0]` (arriving) and `slots[1]` (leaving).
#[derive(Clone, Debug)]
pub(super) struct TurnbackSpot {
    pub edge: u32,
    /// Chainage `[lo, hi]` with `lo < hi`.
    pub span: [f64; 2],
    /// Slots on `edge` (in `edge`'s a->b frame): `[slot_in, slot_out]`.
    pub slots: [usize; 2],
    /// True when the turning stop lies past `span[1]` (toward `b`), false when before `span[0]` (toward `a`).
    pub toward_hi: bool,
    /// Pieces between the split piece and a buffer-stop terminus (each `(piece, slot_in)`), empty unless past a plain joint.
    pub buffer_tail: Vec<(u32, usize)>,
}

/// Where a line's run turns back at a stop on a piece of 2+ tracks.
struct TurnNeed {
    station: u32,
    edge: u32,
    dir_in: u32,
    slot_in: usize,
    slot_out: usize,
    is_buffer: bool,
}

/// Forbidden chainage spans on piece `e` for a crossover: platforms (+ `BRANCH_CLEAR`), spread S zones (+ `SPREAD_CLEAR_M`),
/// and (when `for_auto` is true) end-node clearances, ramps and flat crossings.
pub(super) fn busy_spans(net: &Network, e: u32, for_auto: bool) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut busy = vec![];
    for w in 0..2u32 {
        let m = net.end_node(e, w);
        let clear = if net.platform_len(m) > 0 {
            Some(net.platform_reach(m) + BRANCH_CLEAR)
        } else if for_auto {
            Some(BRANCH_CLEAR)
        } else {
            None
        };
        if let Some(c) = clear {
            busy.push(if w == 0 { (0.0, c) } else { (len - c, len) });
        }
    }
    for m in net.anchors_on(e) {
        if let Some((_, mid)) = net.anchor_of(m) {
            let clear = net.platform_reach(m) + BRANCH_CLEAR;
            busy.push((mid - clear, mid + clear));
        }
    }
    // T-4831 g4: turnouts and crossovers stay outside a station spread's S plus 20 m
    let spreads = net.spread_all();
    for &(_, p) in &spreads.pushes {
        if p.piece == e {
            busy.push((p.s[0] - p.l[0] - SPREAD_CLEAR_M, p.s[1] + p.l[1] + SPREAD_CLEAR_M));
        }
    }
    if for_auto {
        for (a, b) in net.ramp_spans(e) {
            busy.push((a - 2.0, b + 2.0));
        }
        for c in &net.crossings {
            if matches!(c.kind, CrossKind::Flat(_)) {
                if c.e1 == e {
                    busy.push((c.s1 - BRANCH_CLEAR, c.s1 + BRANCH_CLEAR));
                }
                if c.e2 == e {
                    busy.push((c.s2 - BRANCH_CLEAR, c.s2 + BRANCH_CLEAR));
                }
            }
        }
    }
    busy
}

/// Disjoint obstacle-free chainage intervals `(a, b)` on piece `e` where an auto-placed crossover may sit.
pub(super) fn free_spans(net: &Network, e: u32) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut busy = busy_spans(net, e, true);
    busy.retain(|&(a, b)| b > 0.0 && a < len && b > a);
    busy.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out = vec![];
    let mut cur = 0.0;
    for (a, b) in busy {
        let a = a.max(0.0);
        let b = b.min(len);
        if a > cur + 1e-6 {
            out.push((cur, a));
        }
        cur = cur.max(b);
    }
    if len > cur + 1e-6 {
        out.push((cur, len));
    }
    out
}

/// Map a slot across a 2-port plain joint from piece `e` (end `w`) to the piece across (`other`, end `ow`),
/// returning `(other, ow, mapped_slot)` when both pieces have the same track count and no station sits at the joint.
fn across_joint(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
    let m = net.end_node(e, w);
    if !net.node_ok(m) || net.platform_len(m) > 0 || net.node_ports[m as usize].n != 2 {
        return None;
    }
    let p = &net.node_ports[m as usize];
    let c = e << 1 | w;
    let oc = if p.end[0] == c { p.end[1] } else if p.end[1] == c { p.end[0] } else { return None };
    let (oe, ow) = (oc >> 1, oc & 1);
    if oe == e || !net.edge_ok(oe) {
        return None;
    }
    let n = net.edge_recs[e as usize].n() as usize;
    if net.edge_recs[oe as usize].n() as usize != n {
        return None;
    }
    // Same end bit (a-to-a or b-to-b) means pieces run opposite ways, so slots mirror across the joint.
    let map = |s: usize| if ow == w { n - 1 - s } else { s };
    Some((oe, ow, [map(slots[0]), map(slots[1])]))
}

/// Whether node `m` (reached at end `w` of piece `e`) has an existing crossover single joining `slots[0]` and `slots[1]`
/// of `e` (in either order) across the split middle half; returns that single's edge id.
fn crossover_at_node(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<u32> {
    let m = net.end_node(e, w);
    if !net.node_ok(m) {
        return None;
    }
    let p = &net.node_ports[m as usize];
    if p.n < 3 {
        return None;
    }
    let n = net.edge_recs[e as usize].n() as usize;
    let ce = e << 1 | w;
    // Find the middle half across `m` (another n-track piece linked slot-to-slot with `e`).
    let mid = p.ends().iter().copied().find(|&c| {
        let q = c >> 1;
        q != e && net.edge_ok(q) && net.edge_recs[q as usize].n() as usize == n
    });
    let cmid = mid?;
    let (mid_e, mid_w) = (cmid >> 1, cmid & 1);
    let mid_other_w = 1 - mid_w;
    let m2 = net.end_node(mid_e, mid_other_w);
    if !net.node_ok(m2) || m2 == m {
        return None;
    }
    let map_mid = |s: usize| if mid_w == w { n - 1 - s } else { s };
    // Find the far outer half at `m2` (another n-track piece across `m2` from `mid_e`).
    let far = net.node_ports[m2 as usize].ends().iter().copied().find(|&c| {
        let q = c >> 1;
        q != mid_e && net.edge_ok(q) && net.edge_recs[q as usize].n() as usize == n
    });
    let cfar = far?;
    let (_far_e, far_w) = (cfar >> 1, cfar & 1);
    let map_far = |s: usize| {
        let sm = map_mid(s);
        if far_w == mid_other_w { n - 1 - sm } else { sm }
    };
    let far_slots = [map_far(slots[0]), map_far(slots[1])];
    // Any single-track edge between `m` and `m2` linked to one of `slots` on `e` and the other on `far_e` serves.
    for &c in p.ends() {
        let s = c >> 1;
        if net.edge_tracks[s as usize] != 1 {
            continue;
        }
        let sw = c & 1;
        if net.end_node(s, 1 - sw) != m2 {
            continue;
        }
        let at_m = net.linked_ends(s << 1 | sw, 0);
        let at_m2 = net.linked_ends(s << 1 | (1 - sw), 0);
        let has_01 = at_m.contains(&(ce, slots[0])) && at_m2.contains(&(cfar, far_slots[1]));
        let has_10 = at_m.contains(&(ce, slots[1])) && at_m2.contains(&(cfar, far_slots[0]));
        if has_01 || has_10 {
            return Some(s);
        }
    }
    None
}

/// Nearest anchor station (other than `skip`) on piece `e` ahead of `start_s` in direction `fwd`, returning the chainage
/// bound (`mid - clear` if `fwd`, `mid + clear` if `!fwd`) where its platform clearance begins.
fn anchor_obstacle(net: &Network, e: u32, start_s: f64, fwd: bool, skip: u32) -> Option<f64> {
    let mut best: Option<f64> = None;
    for m in net.anchors_on(e) {
        if m == skip {
            continue;
        }
        let Some((_, mid)) = net.anchor_of(m) else { continue };
        let clear = net.platform_reach(m) + BRANCH_CLEAR;
        if fwd && mid > start_s {
            let b = (mid - clear).max(start_s);
            best = Some(best.map_or(b, |x| x.min(b)));
        } else if !fwd && mid < start_s {
            let b = (mid + clear).min(start_s);
            best = Some(best.map_or(b, |x| x.max(b)));
        }
    }
    best
}

impl TrackApi {
    /// T-3974 / T-4798: validate chainages `clicks` on piece `e` for a crossover between `slots[0]` and `slots[1]`.
    /// Refused (`SplitPoint`) where an end is within `SPLIT_ROOM` of the piece's end or overlaps a ramp, and
    /// (`NoRoomForCrossover`) where it overlaps a station platform (+ `BRANCH_CLEAR`), a spread S zone (+ `SPREAD_CLEAR_M`),
    /// or the splits leave it shorter than the 40 km/h S (`S_LEAST_V`) for the tracks' spacing.
    pub(super) fn crossover_span(&self, e: u32, clicks: [f64; 2], slots: [usize; 2]) -> Result<[f64; 2], Issue> {
        let net = &self.w.net;
        let (refuse, no_room) = (Issue::SplitPoint { edge: e }, Issue::NoRoomForCrossover { edge: e });
        if !net.edge_ok(e) {
            return Err(refuse);
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return Err(no_room);
        }
        let d = slots[0].abs_diff(slots[1]) as f64 * TRACK_PITCH_M;
        let least = geom::s_len(d, S_LEAST_V);
        let (lo, hi) = (clicks[0].min(clicks[1]), clicks[0].max(clicks[1]));
        let len = net.edge_len[e as usize];
        if lo < SPLIT_ROOM || hi > len - SPLIT_ROOM {
            return Err(refuse);
        }
        if net.ramp_spans(e).into_iter().any(|(a, b)| a - 2.0 < hi && lo < b + 2.0) {
            return Err(refuse);
        }
        if busy_spans(net, e, false).iter().any(|&(a, b)| a < hi && lo < b) {
            return Err(no_room);
        }
        // the splits snap to a piece's boundary within 2 m: the length is the one they leave
        let at = |s: f64| net.split_plan(e, s).map(|(nd, _, _)| net.project(e, nd.x, nd.y).0);
        if (at(hi)? - at(lo)?) < least - 1e-6 {
            return Err(no_room);
        }
        Ok(clicks)
    }

    /// T-3974: the S of a crossover whose nodes `ends` (x, y, level) are the first click's then the second's, on piece `e`
    /// of `n` tracks, the ghost's vertices: from the track of slot `slots[0]` at the first node to that of `slots[1]` at the
    /// second, two equal curves (`geom::s_radius`) whose tangent points lie on those two tracks' lines.
    pub(super) fn crossover_s(&self, e: u32, ends: [(f64, f64, Lv); 2], slots: [usize; 2], n: usize) -> Vec<Pi> {
        let net = &self.w.net;
        let pcs = net.edge_pieces(e);
        let s = ends.map(|(x, y, _)| net.project(e, x, y).0);
        let dir = if s[1] >= s[0] { 1.0 } else { -1.0 };
        let off = |slot: usize| ((n as f64 - 1.0) / 2.0 - slot as f64) * TRACK_PITCH_M;
        let at = |s: f64, off: f64, level: Lv| {
            let (x, y, th) = geom::pos_at(pcs, s);
            let o = off * net.k_at(y);
            Pi::new(x - th.sin() * o, y + th.cos() * o, 0.0, level)
        };
        let (l, d) = ((s[1] - s[0]).abs(), (off(slots[1]) - off(slots[0])).abs());
        let r = geom::s_radius(l, d);
        let t = l / (2.0 * (1.0 + (l / (2.0 * r)).asin().cos()));
        let (o0, o1) = (off(slots[0]), off(slots[1]));
        let mut p1 = at(s[0] + dir * t, o0, ends[0].2);
        let mut p2 = at(s[1] - dir * t, o1, ends[1].2);
        (p1.radius, p2.radius) = (r, r);
        vec![at(s[0], o0, ends[0].2), p1, p2, at(s[1], o1, ends[1].2)]
    }

    /// T-3974 / T-4798: plan the ops laying a crossover on piece `e` from chainage `clicks[0]` on `slots[0]` to
    /// `clicks[1]` on `slots[1]`. `way` sets the single's `TrackRec::way` (0 automatic, 1 a->b, 2 b->a, 3 two-way);
    /// `built` sets whether the single is built (false for blueprint).
    pub(super) fn plan_crossover(&mut self, e: u32, clicks: [f64; 2], slots: [usize; 2], way: u8, built: bool) -> Result<PlannedCrossover, Issue> {
        let s = self.crossover_span(e, clicks, slots)?;
        let (lo, hi) = (s[0].min(s[1]), s[0].max(s[1]));
        let (nd, _, _) = self.w.net.split_plan(e, lo)?;
        let lo_at = self.w.net.project(e, nd.x, nd.y).0;
        let net = &mut self.w.net;
        let (n1, e1, n2, e2, single) = (net.alloc_node(), net.alloc_edge(), net.alloc_node(), net.alloc_edge(), net.alloc_edge());
        let (nodes, edges) = (vec![n1, n2], vec![e1, e2, single]);
        let splits = vec![Op::Split { edge: e, s: lo, node: n1, new_edge: e1 }, Op::Split { edge: e1, s: hi - lo_at, node: n2, new_edge: e2 }];
        // the three halves and the two nodes as the splits leave them
        let read = match self.w.sketch(Op::Batch(splits.clone()), false) {
            Ok(inv) => {
                let net = &self.w.net;
                let got = ([e, e1, e2].map(|q| net.edge_data(q)), [n1, n2].map(|m| net.node_data(m)));
                self.w.unsketch(inv);
                Some(got)
            }
            Err(_) => None,
        };
        let Some(([Some(h0), Some(h1), Some(h2)], [Some(m1), Some(m2)])) = read else {
            self.release(&nodes, &edges);
            return Err(Issue::SplitPoint { edge: e });
        };
        let mut halves = [h0, h1, h2];
        let n = halves[0].tracks.n() as usize;
        // (T-4826) each track end its own id, and each node's pairs: slot i of one half with slot i of the other, and the
        // single's end with the half across from it
        let base = self.w.net.next_end;
        let id = |end: usize, slot: usize| base + (end * n + slot) as u32;
        for slot in 0..n {
            halves[0].tracks.recs_mut()[slot].join[1] = Join::Link;
            halves[0].tracks.recs_mut()[slot].end[1] = id(0, slot);
            halves[1].tracks.recs_mut()[slot].join = [Join::Link; 2];
            halves[1].tracks.recs_mut()[slot].end = [id(1, slot), id(2, slot)];
            halves[2].tracks.recs_mut()[slot].join[0] = Join::Link;
            halves[2].tracks.recs_mut()[slot].end[0] = id(3, slot);
        }
        let mut conns: Vec<(u32, Vec<(u32, u32)>)> = vec![(n1, (0..n).map(|s| (id(0, s), id(1, s))).collect()), (n2, (0..n).map(|s| (id(2, s), id(3, s))).collect())];
        let single_id = base + (4 * n) as u32;
        // the single runs from the first click's node to the second's
        let (ka, kb) = if s[0] <= s[1] { (0, 1) } else { (1, 0) };
        let at = [(n1, m1), (n2, m2)];
        let (a, b) = (&at[ka], &at[kb]);
        let mut pis = halves[1].pis.clone();
        if ka == 1 {
            pis.reverse();
        }
        let mut tracks = Tracks::new(1);
        tracks.set_join(0, Join::Link);
        tracks.set_join(1, Join::Link);
        tracks.recs_mut()[0].way = way;
        tracks.recs_mut()[0].end = [single_id, single_id + 1];
        // the single meets the half across from it at each node: the first half at the first node, the last at the second
        for (k, kk, slot) in [(0usize, ka, slots[0]), (1, kb, slots[1])] {
            let across = if kk == 0 { id(0, slot) } else { id(3, slot) };
            conns[kk].1.push((across, single_id + k as u32));
        }
        let kind = match halves[1].kind {
            k if k.spec().family != 0 => k,
            _ => TrackKind::Regular,
        };
        let day = if built { DAY_UNKNOWN } else { 0 };
        let data = EdgeData { a: a.0, b: b.0, tracks, pis, built, off: false, thru: vec![], kind, sep: false, day, limit: 0, ramp: halves[1].ramp, bundle: Default::default() };
        let mut ops = splits;
        ops.extend([e, e1, e2].into_iter().zip(halves.clone()).map(|(id, d)| Op::Edge { id, data: Some(d) }));
        ops.push(Op::Edge { id: single, data: Some(data) });
        ops.extend(conns.into_iter().map(|(node, conns)| Op::Conns { node, conns }));
        let verts = self.crossover_s(e, [(a.1.x, a.1.y, a.1.level), (b.1.x, b.1.y, b.1.level)], slots, n);
        Ok(PlannedCrossover {
            ops,
            verts,
            nodes,
            edges,
            single,
            single_end0: single_id,
            ends: [(a.0, [a.1.x, a.1.y]), (b.0, [b.1.x, b.1.y])],
            halves: [e, e1, e2],
            halves_data: halves,
        })
    }

    /// T-4798 / T-3975: find the nearest free spot on piece `e` inside `window = (w0, w1)` for a crossover between
    /// `slots[0]` and `slots[1]`, taking the highest speed that fits up to `e`'s own speed (down to `S_LEAST_V`).
    /// When `near_hi` is true, prefers the spot closest to `w1` (and requires `hi >= lim` if `near_limit` is `Some(lim)`);
    /// when false, closest to `w0` (requiring `lo <= lim`). Returns `[lo, hi]` with `lo < hi` verified by `crossover_span`.
    pub(super) fn spot_on_piece(&self, e: u32, window: (f64, f64), slots: [usize; 2], near_hi: bool, near_limit: Option<f64>) -> Option<[f64; 2]> {
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return None;
        }
        let n = net.edge_recs[e as usize].n() as usize;
        if n < 2 || slots[0] == slots[1] || slots[0] >= n || slots[1] >= n {
            return None;
        }
        let d = slots[0].abs_diff(slots[1]) as f64 * TRACK_PITCH_M;
        let v_cap = net.v_cap(e);
        let want = geom::s_len(d, v_cap);
        let least = geom::s_len(d, S_LEAST_V.min(v_cap));
        let len = net.edge_len[e as usize];
        let (w0, w1) = (window.0.max(0.0), window.1.min(len));
        if w1 - w0 < least {
            return None;
        }
        let mut free = free_spans(net, e);
        if near_hi {
            free.reverse();
        }
        let near_ok = |lo: f64, hi: f64| -> bool {
            let Some(lim) = near_limit else { return true };
            let near = if near_hi { hi } else { lo };
            let Ok((nd, _, _)) = net.split_plan(e, near) else { return false };
            let snapped = net.project(e, nd.x, nd.y).0;
            if near_hi { snapped >= lim - 1e-6 } else { snapped <= lim + 1e-6 }
        };
        for (fa, fb) in free {
            let (a, b) = (fa.max(w0), fb.min(w1));
            if b - a < least {
                continue;
            }
            let s_len = (b - a).min(want);
            let (lo, hi) = if near_hi { (b - s_len, b) } else { (a, a + s_len) };
            if near_ok(lo, hi) && self.crossover_span(e, [lo, hi], slots).is_ok() {
                return Some([lo, hi]);
            }
            // If `split_plan`'s 2 m boundary snap trimmed the length just under `least`, widen the far end if room allows.
            let (lo2, hi2) = if near_hi { ((lo - 2.5).max(a), hi) } else { (lo, (hi + 2.5).min(b)) };
            if near_ok(lo2, hi2) && self.crossover_span(e, [lo2, hi2], slots).is_ok() {
                return Some([lo2, hi2]);
            }
        }
        None
    }

    /// Walk out from `(edge, start_s, fwd)` up to `TURNBACK_REACH_M` through plain joints, returning the edge id of an
    /// existing crossover single between `slots[0]` and `slots[1]` beside `station` with no other junction or station between.
    fn crossover_on_side(&self, station: u32, mut edge: u32, mut start_s: f64, mut fwd: bool, mut slots: [usize; 2]) -> Option<u32> {
        let net = &self.w.net;
        let mut dist = 0.0;
        for _ in 0..WALK_LEGS {
            if anchor_obstacle(net, edge, start_s, fwd, station).is_some() {
                return None;
            }
            let len = net.edge_len[edge as usize];
            let step = if fwd { len - start_s } else { start_s };
            dist += step;
            if dist > TURNBACK_REACH_M + 1e-6 {
                return None;
            }
            let w = fwd as u32;
            if let Some(s) = crossover_at_node(net, edge, w, slots) {
                return Some(s);
            }
            let (oe, ow, nslots) = across_joint(net, edge, w, slots)?;
            edge = oe;
            fwd = ow == 0;
            start_s = if fwd { 0.0 } else { net.edge_len[oe as usize] };
            slots = nslots;
        }
        None
    }

    /// T-4798: existing turnback crossover singles beside line `id`'s termini (for `construct_line` / `line_parts`).
    pub(super) fn line_turnback_crossovers(&self, id: u32) -> Vec<u32> {
        let mut out = vec![];
        for need in self.turnback_needs(id).into_iter().flatten() {
            for (e, s, fwd, slots) in self.turnback_sides(&need) {
                if let Some(single) = self.crossover_on_side(need.station, e, s, fwd, slots) {
                    if !out.contains(&single) {
                        out.push(single);
                    }
                    break;
                }
            }
        }
        out
    }

    /// Walk out from `(edge, start_s, fwd)` up to `TURNBACK_REACH_M` through plain joints to find the nearest free spot
    /// for a turnback crossover between `slots[0]` (arriving) and `slots[1]` (leaving).
    fn spot_on_side(&self, station: u32, mut edge: u32, mut start_s: f64, mut fwd: bool, mut slots: [usize; 2]) -> Option<TurnbackSpot> {
        let net = &self.w.net;
        let mut dist = 0.0;
        let mut tail: Vec<(u32, usize)> = vec![];
        for _ in 0..WALK_LEGS {
            let len = net.edge_len[edge as usize];
            let obs = anchor_obstacle(net, edge, start_s, fwd, station);
            let window = if fwd {
                (start_s, obs.unwrap_or(len))
            } else {
                (obs.unwrap_or(0.0), start_s)
            };
            let remain = (TURNBACK_REACH_M - dist).max(0.0);
            let near_limit = Some(if fwd { start_s + remain } else { start_s - remain });
            if let Some(span) = self.spot_on_piece(edge, window, slots, !fwd, near_limit) {
                return Some(TurnbackSpot {
                    edge,
                    span,
                    slots,
                    toward_hi: !fwd,
                    buffer_tail: tail,
                });
            }
            if obs.is_some() {
                return None;
            }
            let step = if fwd { len - start_s } else { start_s };
            dist += step;
            if dist > TURNBACK_REACH_M + 1e-6 {
                return None;
            }
            let w = fwd as u32;
            let Some((oe, ow, nslots)) = across_joint(net, edge, w, slots) else {
                return None;
            };
            tail.push((edge, slots[0]));
            edge = oe;
            fwd = ow == 0;
            start_s = if fwd { 0.0 } else { net.edge_len[oe as usize] };
            slots = nslots;
        }
        None
    }

    /// Starting `(edge, start_s, fwd, slots)` for the arrival side (index 0) and optional far side (index 1) of a turning stop.
    fn turnback_sides(&self, need: &TurnNeed) -> Vec<(u32, f64, bool, [usize; 2])> {
        let net = &self.w.net;
        let e = need.edge;
        let len = net.edge_len[e as usize];
        let reach = net.platform_reach(need.station);
        let slots = [need.slot_in, need.slot_out];
        if let Some((ae, mid)) = net.anchor_of(need.station) {
            if ae != e {
                return vec![];
            }
            // dir_in == 0 (a->b) arrives from low s (decreasing s is arrival side); dir_in == 1 arrives from high s
            let arr_fwd = need.dir_in == 1;
            let arr_s = if arr_fwd { (mid + reach).min(len) } else { (mid - reach).max(0.0) };
            let far_fwd = !arr_fwd;
            let far_s = if far_fwd { (mid + reach).min(len) } else { (mid - reach).max(0.0) };
            return vec![(e, arr_s, arr_fwd, slots), (e, far_s, far_fwd, slots)];
        }
        // Node station at one end of `e`
        let w = if net.edge_a[e as usize] == need.station {
            0u32
        } else if net.edge_b[e as usize] == need.station {
            1u32
        } else {
            return vec![];
        };
        let arr_fwd = w == 0;
        let arr_s = if arr_fwd { reach.min(len) } else { (len - reach).max(0.0) };
        let mut out = vec![(e, arr_s, arr_fwd, slots)];
        // Through node station (2 ports, same track count): far side is the piece across the node
        let p = &net.node_ports[need.station as usize];
        if p.n == 2 {
            let c = e << 1 | w;
            let oc = if p.end[0] == c { p.end[1] } else { p.end[0] };
            let (oe, ow) = (oc >> 1, oc & 1);
            let n = net.edge_recs[e as usize].n() as usize;
            if oe != e && net.edge_ok(oe) && net.edge_recs[oe as usize].n() as usize == n {
                let map = |s: usize| if ow == w { n - 1 - s } else { s };
                let far_fwd = ow == 0;
                let olen = net.edge_len[oe as usize];
                let far_s = if far_fwd { reach.min(olen) } else { (olen - reach).max(0.0) };
                out.push((oe, far_s, far_fwd, [map(slots[0]), map(slots[1])]));
            }
        }
        out
    }

    /// Inspect both ends (0 = first stop, 1 = last stop) of an open rail line from its stops, path and return path.
    fn turnback_needs_from(net: &Network, stops: &[u32], path: &[PathEntry], back: &[PathEntry]) -> [Option<TurnNeed>; 2] {
        let mut out = [None, None];
        if stops.len() < 2 || path.is_empty() || back.is_empty() {
            return out;
        }
        let ends = [
            (stops[0], *back.last().unwrap(), path[0]),
            (*stops.last().unwrap(), *path.last().unwrap(), back[0]),
        ];
        for (i, (station, arrive, leave)) in ends.into_iter().enumerate() {
            let (e_in, e_out) = (path_edge(arrive), path_edge(leave));
            if e_in != e_out || !net.edge_ok(e_in) || net.edge_tracks[e_in as usize] < 2 {
                continue;
            }
            let recs = &net.edge_recs[e_in as usize];
            let (Some(slot_in), Some(slot_out)) = (recs.slot_of(path_key(arrive)), recs.slot_of(path_key(leave))) else { continue };
            if slot_in == slot_out {
                continue;
            }
            let is_buffer = net.anchor_of(station).is_none() && net.node_ports[station as usize].n == 1;
            out[i] = Some(TurnNeed {
                station,
                edge: e_in,
                dir_in: path_dir(arrive),
                slot_in: slot_in as usize,
                slot_out: slot_out as usize,
                is_buffer,
            });
        }
        out
    }

    /// Cheap pre-check: whether either end of `path` lies on a live piece of 2+ tracks.
    fn end_has_multi(net: &Network, path: &[PathEntry]) -> bool {
        [path.first(), path.last()]
            .into_iter()
            .flatten()
            .any(|&p| {
                let e = path_edge(p);
                net.edge_ok(e) && net.edge_tracks[e as usize] >= 2
            })
    }

    /// Inspect both ends of live open rail line `id` for turnback crossover needs (at most one `back_path` lookup).
    fn turnback_needs(&self, id: u32) -> [Option<TurnNeed>; 2] {
        let net = &self.w.net;
        if !net.line_ok(id)
            || net.line_bus.get(id as usize).is_some_and(|b| b.is_some())
            || net.line_ferry.get(id as usize).is_some_and(|f| f.is_some())
        {
            return [None, None];
        }
        let stops = net.line_stops(id);
        let path = net.line_path(id);
        if stops.len() < 2 || path.is_empty() || closed(stops) || !Self::end_has_multi(net, path) {
            return [None, None];
        }
        let Some(back) = net.back_path(id) else { return [None, None] };
        Self::turnback_needs_from(net, stops, path, &back)
    }

    /// Inspect both ends of candidate `LineData` `d` before sketching (at most one `back_run_with` lookup).
    fn turnback_needs_data(&self, id: u32, d: &LineData) -> [Option<TurnNeed>; 2] {
        let net = &self.w.net;
        if d.bus.is_some() || d.ferry.is_some() || d.stops.len() < 2 || d.path.is_empty() || closed(&d.stops) || !Self::end_has_multi(net, &d.path) {
            return [None, None];
        }
        let Some((_, back)) = net.back_run_with(&d.stops, &d.path, d.rules(id), &d.picks) else { return [None, None] };
        Self::turnback_needs_from(net, &d.stops, &d.path, &back)
    }

    /// Whether edge `xo` is still an auto-placed blueprint two-way turnback crossover candidate for removal.
    fn is_blueprint_turnback(&self, xo: u32) -> bool {
        let net = &self.w.net;
        if !net.edge_ok(xo)
            || net.edge_built[xo as usize]
            || net.edge_tracks[xo as usize] != 1
            || net.edge_recs[xo as usize].single_way() != 3
        {
            return false;
        }
        let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
        end0 != 0 && self.placed_turnbacks.contains_key(&(xo, end0))
    }

    /// Whether any live rail/tram line still runs over `xo` or uses `xo` as a terminus turnback crossover.
    fn is_crossover_used(&self, xo: u32) -> bool {
        let net = &self.w.net;
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l)
                || net.line_bus.get(l as usize).is_some_and(|b| b.is_some())
                || net.line_ferry.get(l as usize).is_some_and(|f| f.is_some())
            {
                continue;
            }
            if net.line_path(l).iter().any(|&p| path_edge(p) == xo) {
                return true;
            }
            if net.back_only_edges(l).contains(&xo) {
                return true;
            }
            if self.line_turnback_crossovers(l).contains(&xo) {
                return true;
            }
        }
        false
    }

    /// Collect existing turnback crossovers of line `id` and its hidden twin (if any), deduplicated.
    fn shares_turnback_crossovers(&self, id: u32) -> Vec<u32> {
        let mut out = vec![];
        for l in self.w.net.line_shares(id) {
            for xo in self.line_turnback_crossovers(l) {
                if !out.contains(&xo) {
                    out.push(xo);
                }
            }
        }
        out
    }

    /// Sketch removal of any unused blueprint two-way turnback crossovers in `old_xos` (clearing their links, restoring
    /// any buffer-stop track ways / station pin, and rejoining the three split halves into one piece where compatible),
    /// appending ops and inverses.
    fn sketch_cleanup_turnbacks(&mut self, old_xos: &[u32], sketched: &mut Vec<Op>, ops_out: &mut Vec<Op>) {
        for &xo in old_xos {
            if !self.is_blueprint_turnback(xo) || self.is_crossover_used(xo) {
                continue;
            }
            let (n1, n2, mid, rec) = {
                let net = &self.w.net;
                let (n1, n2) = (net.edge_a[xo as usize], net.edge_b[xo as usize]);
                let mid = net.node_ports[n1 as usize].ends().iter().map(|&c| c >> 1).find(|&q| {
                    q != xo
                        && net.edge_ok(q)
                        && net.edge_tracks[q as usize] >= 2
                        && ((net.edge_a[q as usize] == n1 && net.edge_b[q as usize] == n2)
                            || (net.edge_a[q as usize] == n2 && net.edge_b[q as usize] == n1))
                });
                let end0 = net.edge_recs[xo as usize].recs()[0].end[0];
                let rec = self.placed_turnbacks.get(&(xo, end0)).cloned();
                (n1, n2, mid, rec)
            };
            let mut del_ops = vec![Op::DeleteEdge { id: xo }];
            for n in [n1, n2] {
                if self.w.net.node_ports[n as usize].n == 1 && self.w.net.platform_len(n) == 0 {
                    del_ops.push(Op::Node { id: n, data: None });
                }
            }
            del_ops.extend(self.unlink_ops(&[xo]));
            let Ok(inv1) = self.w.sketch(Op::Batch(del_ops.clone()), false) else { continue };
            sketched.push(inv1);
            ops_out.extend(del_ops);
            if let Some(rec) = rec {
                let rh = self.w.net.right_hand;
                let mut restore_ops = vec![];
                for &(te, tslot, old_way, old_set) in &rec.buffer_ways {
                    if self.w.net.edge_ok(te)
                        && tslot < self.w.net.edge_recs[te as usize].n() as usize
                        && self.w.net.slot_ways(te)[tslot] == 3
                    {
                        if let Some(mut td) = self.w.net.edge_data(te) {
                            td.tracks.set_slot_way(tslot, old_way, rh);
                            if let Some(r) = td.tracks.recs_mut().get_mut(tslot) {
                                r.set = old_set;
                            }
                            restore_ops.push(Op::Edge { id: te, data: Some(td) });
                        }
                    }
                }
                if !restore_ops.is_empty() {
                    if let Ok(inv_r) = self.w.sketch(Op::Batch(restore_ops.clone()), false) {
                        sketched.push(inv_r);
                        ops_out.extend(restore_ops);
                    }
                }
                if let Some((st, old_at, buf_edge)) = rec.pinned_station {
                    if self.w.net.node_ok(st)
                        && self.w.net.is_station(st)
                        && self.w.net.edge_ok(buf_edge)
                        && !self.w.net.edge_recs[buf_edge as usize].own_ways()
                    {
                        if let Some(mut sd) = self.w.net.station_data(st) {
                            sd.at = old_at;
                            let st_op = Op::Station { node: st, data: Some(sd) };
                            if let Ok(inv_s) = self.w.sketch(st_op.clone(), false) {
                                sketched.push(inv_s);
                                ops_out.push(st_op);
                            }
                        }
                    }
                }
            }
            if let Some(mid_e) = mid {
                if self.w.net.edge_ok(mid_e) {
                    let mid_len = self.w.net.edge_len[mid_e as usize];
                    if let Some((join_ops, _)) = self.unjoin_near(mid_e, mid_len * 0.5, mid_len * 0.5 + 0.01) {
                        if let Ok(inv2) = self.w.sketch(Op::Batch(join_ops.clone()), false) {
                            sketched.push(inv2);
                            ops_out.extend(join_ops);
                        }
                    }
                }
            }
        }
    }

    /// Plan ops for one turnback crossover at `need`, or `None` if one already exists beside the stop or none fits.
    fn plan_turnback_ops(&mut self, need: &TurnNeed) -> Option<PlannedTurnback> {
        let sides = self.turnback_sides(need);
        if sides.is_empty() {
            return None;
        }
        if sides.iter().any(|&(e, s, fwd, slots)| self.crossover_on_side(need.station, e, s, fwd, slots).is_some()) {
            return None;
        }
        // Arrival side first, then far side
        let spot = sides.iter().find_map(|&(e, s, fwd, slots)| self.spot_on_side(need.station, e, s, fwd, slots))?;
        let [lo, hi] = spot.span;
        let clicks = if spot.toward_hi { [hi, lo] } else { [lo, hi] };
        // Two-way (`way = 3`): never votes a one-way direction onto a 3+ track bundle (T-4775), and serves turns either way.
        let mut plan = self.plan_crossover(spot.edge, clicks, spot.slots, 3, false).ok()?;
        let mut ops = plan.ops;
        let mut record = TurnbackRecord::default();
        // At a buffer-stop terminus, set the stretch between the crossover and the buffer to run both ways (T-4831 g5)
        if need.is_buffer {
            let rh = self.w.net.right_hand;
            let buf_idx = if spot.toward_hi { 2 } else { 0 };
            let buf_edge = plan.halves[buf_idx];
            if plan.halves_data[buf_idx].tracks.ways(rh).get(spot.slots[0]).copied() != Some(3) {
                let r = plan.halves_data[buf_idx].tracks.recs()[spot.slots[0]];
                record.buffer_ways.push((buf_edge, spot.slots[0], r.way, r.set));
                plan.halves_data[buf_idx].tracks.set_slot_way(spot.slots[0], 3, rh);
                // Update the Op::Edge for `buf_edge` already in `ops`
                for op in &mut ops {
                    if let Op::Edge { id, data: Some(ref mut d) } = op {
                        if *id == buf_edge {
                            *d = plan.halves_data[buf_idx].clone();
                        }
                    }
                }
            }
            for &(te, tslot) in &spot.buffer_tail {
                if let Some(mut td) = self.w.net.edge_data(te) {
                    if td.tracks.ways(rh).get(tslot).copied() != Some(3) {
                        let r = td.tracks.recs()[tslot];
                        record.buffer_ways.push((te, tslot, r.way, r.set));
                        td.tracks.set_slot_way(tslot, 3, rh);
                        ops.push(Op::Edge { id: te, data: Some(td) });
                    }
                }
            }
            // Pin a by-axis buffer-stop node station to slots now that its piece has ways of its own (T-4770)
            if !self.w.net.by_track(need.station) {
                let n = self.w.net.edge_recs[need.edge as usize].n() as usize;
                if let (Some(mut sd), Some(at)) = (self.w.net.station_data(need.station), self.pinned_at(need.station, &[n], |s| s)) {
                    record.pinned_station = Some((need.station, sd.at.clone(), buf_edge));
                    sd.at = at;
                    ops.push(Op::Station { node: need.station, data: Some(sd) });
                }
            }
        }
        Some(PlannedTurnback {
            ops,
            nodes: plan.nodes,
            edges: plan.edges,
            key: (plan.single, plan.single_end0),
            record,
        })
    }

    /// T-4798: run a rail stop/platform/via edit (`Op::Line` + optional extra op such as `Op::Back`), removing any
    /// now-unused blueprint turnback crossovers at former termini and laying blueprint turnback crossovers at any new
    /// terminus that needs one and has room within `TURNBACK_REACH_M`, all in one undoable edit without charging
    /// construction. Falls back cleanly to `base_op` alone where no crossover fits or the combined edit fails.
    pub(super) fn run_line_turnbacks(&mut self, id: u32, mut d: LineData, extra: Option<Op>) -> u32 {
        self.w.net.fit_kind(id, &mut d);
        #[cfg(test)]
        let enabled = self.auto_turnbacks;
        #[cfg(not(test))]
        let enabled = true;
        let old_xos = if enabled && self.w.net.line_ok(id) {
            self.shares_turnback_crossovers(id)
        } else {
            vec![]
        };
        let needs = if enabled {
            self.turnback_needs_data(id, &d)
        } else {
            [None, None]
        };
        // Pre-check before sketching: skip sketch/unsketch entirely when nothing is removed or added.
        let mut kept_xos = vec![];
        let mut needs_lay = enabled
            && d.bus.is_none()
            && d.ferry.is_none()
            && matches!(d.twin, crate::track::twin::Twin::Parent { .. });
        for need in needs.iter().flatten() {
            let sides = self.turnback_sides(need);
            if let Some(existing) = sides.iter().find_map(|&(e, s, fwd, slots)| self.crossover_on_side(need.station, e, s, fwd, slots)) {
                kept_xos.push(existing);
            } else if !sides.is_empty() {
                needs_lay = true;
            }
        }
        let needs_clean = old_xos.iter().any(|&xo| !kept_xos.contains(&xo) && self.is_blueprint_turnback(xo));
        let mut base_ops = vec![Op::Line { id, data: Some(d) }];
        if let Some(op) = extra {
            base_ops.push(op);
        }
        let base_op = if base_ops.len() == 1 { base_ops[0].clone() } else { Op::Batch(base_ops.clone()) };
        if !needs_lay && !needs_clean {
            return self.run(base_op);
        }
        let Ok(base_inv) = self.w.sketch_with_twins(base_op.clone()) else {
            return self.run(base_op);
        };
        let mut sketched = vec![base_inv];
        let mut extra_ops: Vec<Op> = vec![];
        let mut alloc_nodes: Vec<u32> = vec![];
        let mut alloc_edges: Vec<u32> = vec![];
        let mut placed: Vec<((u32, u32), TurnbackRecord)> = vec![];
        if needs_clean {
            self.sketch_cleanup_turnbacks(&old_xos, &mut sketched, &mut extra_ops);
        }
        if needs_lay {
            let shares = self.w.net.line_shares(id);
            for share in shares {
                for end_idx in 0..2 {
                    let Some(need) = self.turnback_needs(share)[end_idx].take() else { continue };
                    let Some(pt) = self.plan_turnback_ops(&need) else { continue };
                    match self.w.sketch(Op::Batch(pt.ops.clone()), true) {
                        Ok(inv) => {
                            sketched.push(inv);
                            extra_ops.extend(pt.ops);
                            alloc_nodes.extend(pt.nodes);
                            alloc_edges.extend(pt.edges);
                            placed.push((pt.key, pt.record));
                        }
                        Err(_) => {
                            self.release(&pt.nodes, &pt.edges);
                        }
                    }
                }
            }
        }
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if extra_ops.is_empty() {
            return self.run(base_op);
        }
        let mut all = base_ops;
        all.extend(extra_ops);
        // Never charge construction for blueprint turnback splits/rejoins on constructed track (same rule as `run_answered`).
        let r = self.run_free(Op::Batch(all), false);
        if r != 0 {
            self.release(&alloc_nodes, &alloc_edges);
            return self.run(base_op);
        }
        for (k, rec) in placed {
            self.placed_turnbacks.insert(k, rec);
        }
        r
    }

    /// T-4798: run `remove_line` for a rail/tram line, removing any blueprint turnback crossovers left unused by it.
    pub(super) fn run_remove_line_turnbacks(&mut self, id: u32, base_op: Op) -> u32 {
        #[cfg(test)]
        let enabled = self.auto_turnbacks;
        #[cfg(not(test))]
        let enabled = true;
        let old_xos = if enabled && self.w.net.line_ok(id) {
            self.shares_turnback_crossovers(id)
        } else {
            vec![]
        };
        let needs_clean = old_xos.iter().any(|&xo| self.is_blueprint_turnback(xo));
        if !needs_clean {
            return self.run(base_op);
        }
        let Ok(base_inv) = self.w.sketch_with_twins(base_op.clone()) else {
            return self.run(base_op);
        };
        let mut sketched = vec![base_inv];
        let mut extra_ops: Vec<Op> = vec![];
        self.sketch_cleanup_turnbacks(&old_xos, &mut sketched, &mut extra_ops);
        for inv in sketched.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if extra_ops.is_empty() {
            return self.run(base_op);
        }
        let mut all = vec![base_op.clone()];
        all.extend(extra_ops);
        let r = self.run_free(Op::Batch(all), false);
        if r != 0 {
            return self.run(base_op);
        }
        r
    }
}

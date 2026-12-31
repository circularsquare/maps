//! T-3092: real flyovers (notes/T-3085.md "Real flyovers"; T-3120 "Round 2"). With the ramp switch on,
//! a double-track route that makes a new junction J on double track lays it as a flying junction of
//! real track: its first stretch, as drawn, to J3 one-way single track for the direction that crosses
//! nothing, and the other direction a one-way single leg from J itself, out on the main's far side,
//! a level over the main ahead of J and down between the main and the first stretch to J3. Both
//! legs leave the main at J, the point clicked, so a flyover needs room only ahead of it. T-3170:
//! high-speed track too, its legs one-way single high-speed track.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};

/// The crossing leg's distance from the plain leg beside it, and from the main on its far side, m.
pub(super) const GAP: f64 = 12.0;
/// At J3 the leg leaves along the route, curving at once toward the main, and is GAP from the
/// route SPLIT_LEAD + SPLIT_LEN out, m.
const SPLIT_LEAD: f64 = 20.0;
const SPLIT_LEN: f64 = 60.0;
/// How sharply the leg jogs out from the main to its far side at J, rad (12 degrees).
const JOG: f64 = 0.2094;
/// Leg needed between an end and the crossing: a level's ramp, the clearance at the crossing, and
/// room for the ramp to move off a curve, m.
fn ramp_room(m: u16) -> f64 {
    m as f64 + WATER_STEP + 2.0 + 20.0
}
/// The route at J3 leaves the main at between these, rad (4 and 80 degrees; T-3188: down to -4,
/// as near parallel, two GAPs off it); the leg crosses the main at no more than `CROSS_MAX` (86
/// degrees).
const SHALLOWEST: f64 = 0.0698;
const STEEPEST: f64 = 1.396;
const CROSS_MAX: f64 = 1.501;
/// The leg alignments tried at each J3, the neatest first: (case A, far side's swing out, rad). A
/// swing of 0 is a jog to GAP beside the main; 20 to 50 degrees make room for a ramp when the
/// crossing comes soon after J.
const LEGS: [(bool, f64); 7] = [(true, 0.0), (true, 0.349), (true, 0.524), (false, 0.0), (true, 0.698), (true, 0.873), (false, 0.524)];
/// The radius a swung far side leaves J on, at most, m.
const SWING_R: f64 = 150.0;
/// The nearest J3 lies along the route, and the step it moves out by, m.
const J3_MIN: f64 = 150.0;
const J3_STEP: f64 = 10.0;
/// Plain track kept clear past the crossing and round a station's platform, m.
const CLEAR: f64 = 40.0;
/// The most leg alignments a junction tries ramping across every speed before it falls back to flat.
const RAMP_TRIES: usize = 8;
/// How far along the route and the main from J a flyover is laid, m. The search for J3 stops here too: one piece of
/// track can run on for many km past it, and each J3 tried checks the whole leg back to J (T-4879).
const REACH: f64 = 3000.0;
/// The shortest arc the leg's own corners take over the track's smallest, m.
const LEG_MIN_OVER: f64 = 5.0;
/// T-3169: what a corner may fall short of the radius aimed for, a share (the radius is floored to
/// the millimetre, and the S-curves are drawn 2% inside their limit).
const AIM_SLACK: f64 = 0.99;
/// T-3169: with no room for the flyover target, the leg aims this much slower in turn, km/h.
const AIM_STEP: f64 = 20.0;

/// T-3169: an S-curve of two arcs of radius `r` that steps `gap` sideways: each arc's turn, rad, at
/// most `most`. 2% under the turn whose two arcs meet with no straight between, so the leg between
/// its corners holds both tangents.
fn s_turn(r: f64, most: f64, gap: f64) -> f64 {
    most.min(0.98 * (1.0 - gap / (2.0 * r)).max(-1.0).acos())
}

/// Next unused track end id above `net.next_end` and every end id already written in `ops`.
fn max_end_id(net: &Network, ops: &[Op]) -> u32 {
    let mut next = net.next_end;
    for o in ops {
        match o {
            Op::Edge { data: Some(d), .. } => next = next.max(d.tracks.max_end().saturating_add(1)),
            Op::Conns { conns, .. } => {
                for &(a, b) in conns {
                    next = next.max(a.max(b).saturating_add(1));
                }
            }
            _ => {}
        }
    }
    next
}

/// Track walked from a node: per edge (edge, forward, distance at its start, starting chainage),
/// to the first node that is not a plain joint, or `max`.
struct Walk {
    segs: Vec<(u32, bool, f64, f64)>,
    len: f64,
    /// the node it stopped at, when that is not a plain joint, and its distance
    stop: Option<(u32, f64)>,
}

fn walk(net: &Network, from: u32, first: u32, side: u8, max: f64, ok: impl Fn(u32) -> bool) -> Walk {
    let p = net.ports_at(from);
    let mut fwd = p.ends().iter().enumerate().any(|(j, &c)| c == first << 1 && p.side[j] == side);
    let (mut segs, mut len, mut n, mut e) = (vec![], 0.0, from, first);
    loop {
        if !ok(e) {
            return Walk { segs, len, stop: Some((n, len)) };
        }
        let s = net.port_s(n, e << 1 | u32::from(!fwd));
        segs.push((e, fwd, len, s));
        if let Some((n, at)) = net.next_blueprint_node(e, s, fwd) {
            len += (at - s).abs();
            return Walk { segs, len, stop: Some((n, len)) };
        }
        len += if fwd { net.edge_len[e as usize] - s } else { s };
        let m = net.end_node(e, u32::from(fwd));
        let p = &net.node_ports[m as usize];
        if net.port_count(m) != 2 || net.platform_len(m) > 0 {
            return Walk { segs, len, stop: Some((m, len)) };
        }
        if len >= max {
            return Walk { segs, len, stop: None };
        }
        let Some(&next) = p.ends().iter().find(|&&c| c >> 1 != e) else { return Walk { segs, len, stop: Some((m, len)) } };
        (n, e, fwd) = (m, next >> 1, next & 1 == 0);
    }
}

/// The segment of `w` at distance `s`: (edge, offset along the edge from its a, walked a to b).
fn seg_at(net: &Network, w: &Walk, s: f64) -> Option<(u32, f64, bool)> {
    let &(e, fwd, s0, start) = w.segs.iter().rev().find(|x| x.2 <= s)?;
    let len = net.edge_len[e as usize];
    let t = if fwd { start + (s - s0) } else { start - (s - s0) };
    (0.0..=len).contains(&t).then_some((e, t, fwd))
}

/// Position and heading (along the walk) at distance `s` of `w`.
fn at(net: &Network, w: &Walk, s: f64) -> Option<(f64, f64, f64)> {
    let (e, t, fwd) = seg_at(net, w, s)?;
    let (x, y, th) = geom::pos_at(net.edge_pieces(e), t);
    Some((x, y, if fwd { th } else { th + PI }))
}

/// The leg `v` (its corners at `level`, J to J3, crossing the main at chainage `s_x`) a level up over the track it crosses
/// at its own level, or else down under it, by the bridge's ramps (`shaped` as a route is): None where neither
/// fits, or past `reach` (T-3691). It keeps level track `shore` m either side of the main. Where each end leaves the track
/// it meets there (`on`) is no crossing. With `meet`, the level at J3, off `level` it goes only that way, by one ramp, and
/// stays there (T-8221).
#[allow(clippy::too_many_arguments)]
fn ramp_leg(net: &Network, v: &[Pi], [level, meet]: [Lv; 2], s_x: f64, shore: f64, reach: i8, on: [&[u32]; 2]) -> Option<Line> {
    // level all the way, whatever its last corner's, so that all it crosses at the main's level is found
    let mut f = net.fit(v);
    let inside = SHARED_NODE_CLEAR + 5.0;
    let [mut crossed] = super::draw::flat_spans(net, &f, [level], on, false);
    crossed.retain(|w| w[0] > inside && w[1] < f.len - inside);
    let pad = shore - bridge::SHORE;
    crossed.push([s_x - pad, s_x + pad]);
    let mut v = v.to_vec();
    v.last_mut()?.level = meet;
    for up in [level >= Lv::GROUND, level < Lv::GROUND] {
        let to = level.up(if up { 1 } else { -1 });
        if to.out_of_reach(level, reach) || meet != level && to != meet {
            continue;
        }
        let mut spans = crossed.clone();
        if up && level.is_ground() {
            spans.extend(bridge::water(net.water_mask.as_ref(), &f, [false; 2], [level, meet]));
        }
        spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
        if meet != level {
            spans = vec![[spans[0][0], f.len]];
        }
        if let Ok(Some(line)) = bridge::over(&f, &v, &spans, [level, to], [false; 2], geom::ramps().per_level) {
            f.vert = heights::vert(line.from, &line.ramps, f.len);
            if super::draw::flat_spans(net, &f, [to], on, false)[0].is_empty() {
                return Some(line);
            }
        }
    }
    None
}

/// `verts` with each corner's radius set to what `fit_capped` gives it at `cap` (an arc as wide as
/// its legs hold, up to the cap), so later fits at the usual cap keep it; None where one would be
/// under `floor` (T-3169: the radius aimed for, less `AIM_SLACK`).
fn set_radii(verts: &mut [Pi], scaled: bool, cap: f64, floor: f64) -> Option<geom::Fit> {
    let f = geom::fit_capped(verts, scaled, cap);
    if !f.issues.is_empty() {
        return None;
    }
    for i in 1..verts.len() - 1 {
        if f.radius[i] > 0.0 {
            if f.radius[i] < floor {
                return None;
            }
            verts[i].radius = ((f.radius[i] / QUANT).floor() - 1.0) * QUANT;
        }
    }
    let g = geom::fit_in(verts, scaled);
    (g.issues.is_empty() && g.clamped.is_empty()).then_some(g)
}

type FlyoverPlan = (Vec<Op>, Vec<u32>, Vec<u32>, Line);

/// T-8221: where the route `re` drawn from junction `j` ends a level or more from there: the first level that way, and the
/// piece with that level's ramp moved toward `j`, at each of `lengths` that has a place, best first
/// (`heights::clear_places`). It starts where the route is GAP off the main (`fwd` its piece ahead), or where it was drawn if
/// that is nearer, or past that where it clears other track with the fewest crossings on one level, and reaches its level no
/// later than drawn; so it has no more of those than drawn. The rest of a ramp of more levels stays where it was drawn.
pub(super) fn early_ramp(net: &Network, [j, re, fwd]: [u32; 3], rside: u8, lengths: &[geom::Ramps]) -> Option<(Lv, Vec<EdgeData>)> {
    let d = net.edge_data(re)?;
    let (line, len, level) = (net.edge_line(re), net.edge_len[re as usize], net.node_level[j as usize]);
    // as walked from `j`, which a route drawn into the main ends at
    let back = d.a != j;
    let turned = |from: Lv, ramps: Vec<LaidRamp>| if back { heights::flip(from, &ramps, len) } else { ramps };
    let (from, end) = (line.from, line.to());
    let far = if back { from } else { end };
    let mut ramps = turned(from, line.ramps);
    let up = far > level;
    let meet = level.up(if up { 1 } else { -1 });
    let first = *ramps.first()?;
    let past = |l: Lv| if up { l >= meet } else { l <= meet };
    if !past(far) || !past(first.to) {
        return None;
    }
    let (s0, s1) = first.span();
    let drawn = (s1 - s0) * LEVEL_H / (first.to.m() - level.m()).abs();
    let main = walk(net, j, fwd, rside, REACH, |_| true);
    let k = net.k_at(net.node_y[j as usize]);
    let mut start = 0.0;
    while start < s0 {
        let (x, y, _) = geom::pos_at(net.edge_pieces(re), if back { len - start } else { start });
        if main.segs.iter().all(|g| net.project(g.0, x, y).1 >= GAP * k) {
            break;
        }
        start += 5.0;
    }
    let start = start.min(s0);
    ramps[0] = LaidRamp::new(start, start + drawn, meet);
    if first.to != meet {
        ramps.insert(1, LaidRamp::new(s0 + drawn, s1, first.to));
    }
    let line = Line { ramps: turned(level, ramps.clone()), ..net.edge_line(re) };
    let mut old = heights::with_starts(from, &line.ramps);
    old.remove(if back { old.len() - 1 } else { 0 });
    let mut room = super::bridges::room_on(net, re, &line, &old, &BTreeSet::new());
    // past the main, and never later than drawn
    let reached = s0 + drawn;
    room.taken.extend(if back { [[len - start, len], [0.0, len - reached]] } else { [[0.0, start], [reached, len]] });
    let tries = lengths.iter().map(|&r| {
        let mut ramps = ramps.clone();
        ramps[0] = LaidRamp::new(start, start + r.per_level.min(drawn), meet);
        (r, turned(level, ramps))
    });
    let places = heights::clear_places(from, len, tries.collect(), &room).into_iter().map(|(ramps, r)| {
        let ramp = if r == net.edge_ramps(re) { d.ramp } else { super::draw::stored_ramp(r.per_level.round() as u16, d.kind) };
        EdgeData { ramps, ramp, ..d.clone() }
    });
    Some((meet, places.collect()))
}

/// Build the ops for one flyover candidate: split the route at J3, narrow its J side to one-way
/// single track, and lay the crossing leg from J to J3 with stored ramp `stored_ramp`.
#[allow(clippy::too_many_arguments)]
fn build_flyover(
    net: &Network,
    j: u32,
    re: u32,
    route: &Walk,
    joined: &(u32, u32, Vec<(u32, u32)>),
    plain_out: bool,
    crossing_out: bool,
    (j3, e3b, leg): (u32, u32, u32),
    (e3, t3, fwd3, d3, mut first3, mut second3): (u32, f64, bool, f64, EdgeData, EdgeData),
    (shape, shift): (&Line, EndShift),
    stored_ramp: u16,
    ids: &mut u32,
) -> Option<Vec<Op>> {
    let (plain_id, leg_id) = (*ids, *ids + 1);
    *ids += 2;
    let (plain_j3_id, leg_j3_id, far_id0, far_id1) = (*ids, *ids + 1, *ids + 2, *ids + 3);
    *ids += 4;
    let mut ops = vec![Op::Split { edge: e3, s: t3, node: j3, new_edge: e3b }];
    (first3.b, second3.a) = (j3, j3);
    let (far_edge, far_w, mut far_d) = if fwd3 { (e3b, 0usize, second3.clone()) } else { (e3, 1usize, first3.clone()) };
    if far_d.tracks.n() >= 2 {
        far_d.tracks.recs_mut()[0].end[far_w] = far_id0;
        far_d.tracks.recs_mut()[1].end[far_w] = far_id1;
        ops.push(Op::Edge { id: far_edge, data: Some(far_d.clone()) });
    }
    for &(e, fwd, _, _) in route.segs.iter().filter(|x| x.2 < d3) {
        let (id, mut d) = if e == e3 {
            if fwd3 { (e3, first3.clone()) } else { (e3b, second3.clone()) }
        } else {
            (e, net.edge_data(e)?)
        };
        // R3: the leg keeps one track's record where it lies, its other ends' joins included: on wider track the
        // one already running the leg's way
        let way = if fwd == plain_out { 1 } else { 2 };
        let ways = d.tracks.ways(net.right_hand);
        let s = (0..ways.len()).find(|&s| ways[s] == way).unwrap_or(d.tracks.middle()[0]);
        d.tracks = d.tracks.keep_one(d.tracks.recs()[s].key, way)?;
        // T-3137 / T-3969 / T-5172: both legs link track-to-track (`Join::Link` + `Op::Conns`) at J and J3.
        for (k, n) in [(0, d.a), (1, d.b)] {
            if n == j && plain_id != 0 {
                d.tracks.set_join(k, Join::Link);
                d.tracks.recs_mut()[0].end[k] = plain_id;
            } else if n == j3 {
                d.tracks.set_join(k, Join::Link);
                d.tracks.recs_mut()[0].end[k] = plain_j3_id;
            }
        }
        ops.push(Op::Edge { id, data: Some(d) });
    }
    let mut leg_tracks = Tracks::single(if crossing_out { 1 } else { 2 }, [Join::Link, Join::Link]);
    if leg_id != 0 {
        leg_tracks.recs_mut()[0].end[0] = leg_id;
    }
    leg_tracks.recs_mut()[0].end[1] = leg_j3_id;
    let kind = net.edge_kind[re as usize];
    ops.extend(Op::lay(leg, EdgeData { a: j, b: j3, tracks: leg_tracks, pis: shape.corners(), ramps: shape.ramps.clone(), built: false, off: false, kind, sep: false, day: 0, limit: 0, ramp: stored_ramp, bundle: Default::default(), shift: [shift, EndShift::NONE] }));
    let (pt, lt, base) = joined;
    let mut conns = base.clone();
    conns.push((plain_id.min(*pt), plain_id.max(*pt)));
    conns.push((leg_id.min(*lt), leg_id.max(*lt)));
    ops.push(Op::Conns { node: j, conns });
    if far_d.tracks.n() >= 2 {
        let ways = far_d.tracks.ways(net.right_hand);
        let plain_need = if plain_out {
            if far_w == 0 { WAY_AB } else { WAY_BA }
        } else if far_w == 0 {
            WAY_BA
        } else {
            WAY_AB
        };
        let plain_slot = (0..2).find(|&s| ways[s] & plain_need != 0).unwrap_or(0);
        let far_ids = [far_id0, far_id1];
        let (fp, fl) = (far_ids[plain_slot], far_ids[1 - plain_slot]);
        ops.push(Op::Conns { node: j3, conns: vec![(plain_j3_id.min(fp), plain_j3_id.max(fp)), (leg_j3_id.min(fl), leg_j3_id.max(fl))] });
    }
    Some(ops)
}

impl TrackApi {
    /// The route `r` (from `route_op_plain`) with a flyover at each new junction it makes on double
    /// track that has room; the others stay flat and are counted in `flyover_fell_back`. Each
    /// flyover is planned on the route sketched in, and kept only where the whole edit passes the
    /// checks and leaves no move crossing another at its junctions.
    pub(super) fn with_flyovers(&mut self, r: (Op, Vec<Pi>, Vec<u32>, Vec<u32>), tracks: u8) -> (Op, Vec<Pi>, Vec<u32>, Vec<u32>) {
        let (op, verts, mut nn, mut ne) = r;
        let js: Vec<u32> = self.route_junctions.iter().map(|j| j.0).collect();
        // T-3170, T-5246: regular and high-speed double track only
        if tracks != 2 || self.route_kind_of(2).spec().family != 0 || js.is_empty() {
            return (op, verts, nn, ne);
        }
        let mut ops = match op {
            Op::Batch(v) => v,
            o => vec![o],
        };
        // the route's own pieces: its new edges less the halves of the track it splits
        let halves: Vec<u32> = ops.iter().filter_map(|o| if let Op::Split { new_edge, .. } = o { Some(*new_edge) } else { None }).collect();
        let mut route_edges: Vec<u32> = ne.iter().copied().filter(|e| !halves.contains(e)).collect();
        // T-8221: only the ramps of a route laid as one piece move
        let one_piece = route_edges.len() == 1 && self.route_line.is_some();
        // a route the checks refuse anyway gets no flyover and no note
        if self.refused_for(&Op::Batch(ops.clone())).is_some() {
            return (Op::Batch(ops), verts, nn, ne);
        }
        let mut ids = max_end_id(&self.w.net, &ops);
        for (i, j) in js.into_iter().enumerate() {
            let Ok(mut inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { break };
            if i == 0 {
                // The far junction must see the directions the branch will inherit before either leg is cut.
                let mut carried = vec![];
                self.w.carry_run(&route_edges, &mut carried);
                if !carried.is_empty() {
                    self.w.unsketch(inv);
                    ops.extend(carried.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }));
                    let Ok(updated) = self.w.sketch(Op::Batch(ops.clone()), false) else { break };
                    inv = updated;
                }
            }
            let plan = self.plan_flyover(j, &route_edges, one_piece, &mut ids);
            self.w.unsketch(inv);
            let (more, pn, pe, leg) = match plan {
                Some(Some(p)) => p,
                Some(None) => {
                    self.flyover_fell_back += 1;
                    continue;
                }
                None => continue,
            };
            ops.extend(more);
            // the cut's far half, which can hold the route's other junction, in the order drawn
            let cut = ops.iter().rev().find_map(|o| if let Op::Split { edge, new_edge, .. } = o { Some((*edge, *new_edge)) } else { None });
            if let Some((i, new)) = cut.and_then(|(e, new)| Some((route_edges.iter().position(|&r| r == e)?, new))) {
                route_edges.insert(i + 1, new);
            }
            nn.extend(pn);
            ne.extend(&pe);
            self.route_flyover_edges.extend(pe);
            self.route_legs.push(leg);
            self.route_junctions.retain(|x| x.0 != j);
        }
        (Op::Batch(ops), verts, nn, ne)
    }

    /// The ops laying a flyover at junction `j` of the route sketched in (`route_edges` its
    /// pieces), the nodes and edges they add, and the crossing leg's alignment. None where `j` is
    /// not a split of 2-track rail by a 2-track route; Some(None) where it is but has no room.
    /// Where the route ends on another level its ramp comes first (`early_ramp`) and the legs meet on that level, if that
    /// fits at one of the route's ramp lengths; else they meet on the main's. `one_piece`: the route may move its ramp.
    fn plan_flyover(&mut self, j: u32, route_edges: &[u32], one_piece: bool, ids: &mut u32) -> Option<Option<FlyoverPlan>> {
        let net = &self.w.net;
        let i = j as usize;
        let p = net.ports_at(j);
        if p.n != 3 || net.platform_len(i as u32) > 0 || net.node_flying[i] {
            return None;
        }
        let ends: Vec<(u32, u8)> = (0..3).map(|k| (p.end[k] >> 1, p.side[k])).collect();
        let r = ends.iter().position(|e| route_edges.contains(&e.0))?;
        let (re, rside) = ends[r];
        let fwd = ends.iter().enumerate().find(|(k, e)| *k != r && e.1 == rside)?.1 .0;
        let back = ends.iter().enumerate().find(|(k, e)| *k != r && e.1 != rside)?.1 .0;
        // T-5246: automatic flyovers only for 2-track branches off 2-track bundles (never 3+ track bundles)
        let double_rail = |e: u32| net.edge_tracks[e as usize] == 2 && net.edge_kind[e as usize].spec().family == 0;
        if !double_rail(re) || !double_rail(fwd) || !double_rail(back) {
            return None;
        }
        let level = net.node_level[i];
        if one_piece {
            let (now, kind) = (net.edge_ramps(re), net.edge_kind[re as usize]);
            let lengths = super::bridges::ramp_tries(self.route_kmh, kind).into_iter().filter(|&m| m as f64 <= now.per_level);
            let lengths: Vec<_> = lengths.map(|m| geom::Ramps::of(m, kind)).collect();
            let (meet, places) = early_ramp(net, [j, re, fwd], rside, &lengths).unwrap_or((level, vec![]));
            for d in places {
                let op = Op::Edge { id: re, data: Some(d) };
                let Ok(inv) = self.w.sketch(op.clone(), true) else { continue };
                let net = &self.w.net;
                let ramps = heights::concat(route_edges.iter().map(|&e| (net.edge_len[e as usize], net.laid_ramps(e))));
                let plan = self.lay_flyover(j, re, fwd, back, rside, route_edges, meet, ids);
                self.w.unsketch(inv);
                if let Some((more, nn, ne, leg)) = plan {
                    // the preview reads the drawing's ramps from its line
                    self.route_line.iter_mut().for_each(|l| l.ramps = ramps.clone());
                    return Some(Some((std::iter::once(op).chain(more).collect(), nn, ne, leg)));
                }
            }
        }
        Some(self.lay_flyover(j, re, fwd, back, rside, route_edges, level, ids))
    }

    /// T-3120: the flyover at `j`, as tight as its curves allow (T-3169: each curve at least the
    /// flyover target's radius, else a quarter of it, else the leg's least). J3 is the first point out
    /// along the route where the crossing leg fits: from `j` it jogs GAP out to the main's far side and runs
    /// beside it, turns across the main once a ramp up has room, and comes down between the main and
    /// the route, GAP from it, to J3: along a line beside J3's tangent where that crosses the main
    /// far enough ahead (case A), else straight from just past J3 at the angle that puts the
    /// crossing there (case B). Its curves are as wide as their legs hold, up to the target speed's. `meet`: J3's level.
    #[allow(clippy::too_many_arguments)]
    fn lay_flyover(&mut self, j: u32, re: u32, fwd: u32, back: u32, rside: u8, route_edges: &[u32], meet: Lv, ids: &mut u32) -> Option<FlyoverPlan> {
        let reach = self.level_reach;
        let (level, scaled, jx, jy, shift, k, u, nrm, far_gap, shore, crossing_out, plain_out, joined, route, main, limit, main_room, kind, leg_min) = {
            let net = &self.w.net;
            let i = j as usize;
            let level = net.node_level[i];
            let scaled = net.frame().scaled();
            // the leg runs on from the main behind, whose line may end beside the node
            let w = usize::from(net.edge_a[back as usize] != j);
            let (jx, jy) = if net.end_node(back, w as u32) == j { net.line_end(back, w) } else { (net.node_x[i], net.node_y[i]) };
            let shift = net.shift_along(j, (back << 1) | w as u32, w == 1);
            let k = net.k_at(jy);
            let h = net.node_heading[i] + if rside == 1 { 0.0 } else { PI };
            let u = (h.cos(), h.sin());
            let route = walk(net, j, re, rside, REACH, |e| route_edges.contains(&e));
            // the main ahead, as far as the next station, junction or end
            let main = walk(net, j, fwd, rside, REACH, |_| true);
            // which side the branch leaves on; `nrm` points that way
            let probe = at(net, &route, route.len.min(150.0) - 1.0)?;
            let mut cross = u.0 * (probe.1 - jy) - u.1 * (probe.0 - jx);
            if cross.abs() < 1.0 {
                if let Some(mp) = at(net, &main, main.len.min(route.len).min(150.0) - 1.0) {
                    cross = u.0 * (probe.1 - mp.1) - u.1 * (probe.0 - mp.0);
                }
            }
            let left = cross > 0.0;
            let nrm = if left { (-u.1, u.0) } else { (u.1, -u.0) };
            // T-3969: clear the full width of a wide `fwd` piece on the far side (same 12 m for double track)
            let far_gap = GAP.max(net.piece_width(fwd) / 2.0 + 10.0);
            let shore = bridge::SHORE.max(net.piece_width(fwd) / 2.0 + 6.0);
            // trains keep to the running side, so the move to the branch crosses the other direction's
            // track when the branch leaves on the other side; it gets the leg over the main
            let crossing_out = left == net.side_of(fwd);
            let plain_out = !crossing_out;
            let nt = net.node_compiled(j);
            let left_sign = if rside == 1 { 1.0 } else { -1.0 };
            let plain_side = if left { left_sign } else { -left_sign };
            let pick = |out: bool, side_sign: f64| -> Option<u32> {
                nt.ends
                    .iter()
                    .filter(|x| net.track(x.track).piece == back && net.compiled_port_side(j, x.port) != rside && if out { x.arrive } else { x.leave })
                    .max_by(|a, b| (a.pos as f64 * side_sign).total_cmp(&(b.pos as f64 * side_sign)))
                    .and_then(|x| {
                        let id = net.end_at(j, x).id;
                        (id != 0).then_some(id)
                    })
            };
            let joined = match (pick(plain_out, plain_side), pick(crossing_out, -plain_side)) {
                (Some(pt), Some(lt)) => {
                    let re_w = usize::from(net.edge_a[re as usize] != j);
                    let old_re: Vec<u32> = net.edge_recs[re as usize].recs().iter().map(|t| t.end[re_w]).filter(|&id| id != 0).collect();
                    let conns = net.conns_at(j).iter().copied().filter(|&(a, b)| !old_re.contains(&a) && !old_re.contains(&b)).collect();
                    (pt, lt, conns)
                }
                _ => return None,
            };
            let limit = match route.stop {
                Some((n, d)) if net.platform_len(n) > 0 => d - net.platform_len(n) as f64 / 2.0 - CLEAR,
                Some((_, d)) => d - 50.0,
                None => route.len - 50.0,
            }
            .min(REACH);
            let main_room = match main.stop {
                Some((n, d)) => d - net.platform_len(n) as f64 / 2.0 - CLEAR,
                None => main.len,
            };
            let kind = net.edge_kind[re as usize];
            let leg_min = kind.spec().min_radius + LEG_MIN_OVER;
            (level, scaled, jx, jy, shift, k, u, nrm, far_gap, shore, crossing_out, plain_out, joined, route, main, limit, main_room, kind, leg_min)
        };
        // the main's frame at J, ground m: `a` along the main, `l` toward the branch's side
        let local = |x: f64, y: f64| (((x - jx) * u.0 + (y - jy) * u.1) / k, ((x - jx) * nrm.0 + (y - jy) * nrm.1) / k);
        let plane = |a: f64, l: f64| Pi::new(quant(jx + (u.0 * a + nrm.0 * l) * k), quant(jy + (u.1 * a + nrm.1 * l) * k), 0.0, level);
        // T-3169: every curve of the leg at the flyover target's radius where there is the room, else
        // at the radius of each `AIM_STEP` km/h less in turn, else as tight as the leg goes
        // never faster than the route's own target max speed: its curves hold it to that anyway
        let v_aim = (A_LAT * self.flyover_r.min(self.route_cap)).sqrt() * 3.6;
        let mut aims: Vec<(f64, f64)> = (0..).map(|s| v_aim - AIM_STEP * s as f64).take_while(|&v| v >= 2.0 * AIM_STEP).map(|v| (v, design_radius(v))).filter(|&(_, r)| r > leg_min).collect();
        aims.push(((A_LAT * leg_min).sqrt() * 3.6, leg_min));
        let mut alloc: Option<(u32, u32, u32)> = None;
        // T-6484: try all aimed speeds at `ramp_aim` (160 m) first; only if nothing fits,
        // retry the aimed speeds at `ramp_floor` (120 m) with a fresh `RAMP_TRIES` budget.
        for tight in [false, true] {
            let mut tries = 0;
            for &(aim_kmh, r_aim) in &aims {
                if tries >= RAMP_TRIES {
                    break;
                }
                let ramp_m = if tight {
                    kind.spec().ramp_floor as u16
                } else {
                    ramp_for(aim_kmh.min(kind.spec().v_cap_kmh), kind.spec().ramp_aim)
                };
                let stored = super::draw::stored_ramp(ramp_m, kind);
            let ramps = geom::Ramps::of(stored, kind);
            // (a leg that stays on `meet` has no ramp after the crossing)
            let room_j3 = ramp_room(if meet == level { ramp_m } else { 0 });
            // Keep the crossing past `derive_node`'s rank sample so J ranks the leg on the main's far side.
            let room_j = ramp_room(ramp_m).max(crate::track::net::RANK_D + shore);
            let floor = leg_min.max(r_aim * AIM_SLACK);
            let cap = self.route_cap.max(r_aim);
            // where a curve under the aim wants a crossing further on (case B), how much further, m
            let grow = (r_aim > leg_min).then_some(0.25 * r_aim);
            // The leg's far side, J to the corner where it turns across the main at `phi`, crossing at
            // `x_c`. `swing` 0: a jog out to -far_gap, then beside the main. Else straight out at `swing`
            // (rad) to that corner, more track for a crossing close to J.
            let jog = s_turn(r_aim, JOG, far_gap);
            let jog_t = far_gap / jog.sin() / 2.0;
            let jog_d = (jog_t / (jog / 2.0).tan()).min(cap) * (jog / 2.0).tan();
            let swing_r = SWING_R.max(r_aim).min(cap);
            // At J3 the leg runs `lead` along the route, then parts from it by GAP over `split_len`.
            let split_a = s_turn(r_aim, (GAP / SPLIT_LEN).atan(), GAP);
            let split_len = GAP / split_a.tan();
            let lead = SPLIT_LEAD.max(1.02 * r_aim * (split_a / 2.0).tan());
            let far_side = |x_c: f64, phi: f64, swing: f64| -> Option<Vec<(f64, f64)>> {
                if swing == 0.0 {
                    let (e, c) = (jog_d + far_gap / jog.tan(), x_c - far_gap / phi.tan());
                    return (c - e > 1.0).then(|| vec![(0.0, 0.0), (jog_d, 0.0), (e, -far_gap), (c, -far_gap)]);
                }
                let d = swing_r * (swing / 2.0).tan();
                let l1 = (x_c - d) * phi.sin() / (phi + swing).sin();
                (x_c - d > 2.0 * d).then(|| vec![(0.0, 0.0), (d, 0.0), (d + l1 * swing.cos(), -l1 * swing.sin())])
            };
            // The leg from J through `far` and `near` (the near side's corners, from the crossing on) to
            // J3 at `p3` (plane `at3`), its corners rounded, and where it crosses the main. Err(Some(m)):
            // m more metres of far side wanted (less, where m is under 0).
            let leg = |net: &Network, far: Vec<(f64, f64)>, near: &[(f64, f64)], p3: (f64, f64), at3: (f64, f64), d3: f64| -> Result<(Vec<Pi>, f64), Option<f64>> {
                let mut v: Vec<Pi> = far.iter().chain(near).chain([&p3]).map(|&(a, l)| plane(a, l)).collect();
                let last = v.len() - 1;
                (v[0].x, v[0].y, v[last].x, v[last].y) = (jx, jy, at3.0, at3.1);
                let fit = set_radii(&mut v, scaled, cap, floor).ok_or(grow)?;
                let mut hits = vec![];
                let mut s_x = f64::MAX;
                for &(e, fwd, s0, start) in &main.segs {
                    hits.clear();
                    crate::track::cross::intersect_alignments(&fit.pieces, net.edge_pieces(e), false, &mut hits);
                    // (the walk can stop at a blueprint node partway along the piece)
                    let ahead = 0.0..=main.len - s0;
                    s_x = hits.iter().filter(|h| ahead.contains(&if fwd { h.1 - start } else { start - h.1 })).map(|h| h.0).filter(|&s| s > SHARED_NODE_CLEAR + 5.0).fold(s_x, f64::min);
                }
                if s_x == f64::MAX {
                    return Err(None);
                }
                // T-3188: a crossing too near J3 wants that much less far side
                if fit.len - s_x < room_j3 {
                    return Err(Some(fit.len - s_x - room_j3));
                }
                if s_x < room_j {
                    return Err(Some(room_j - s_x));
                }
                // GAP or more from the route from where it is beside the main to J3's split, and so
                // never across it
                let mut s = 2.0 * jog_d + far_gap / jog.tan();
                while s < fit.len - lead - split_len {
                    let (lx, ly, _) = geom::pos_at(&fit.pieces, s);
                    if route.segs.iter().filter(|g| g.2 < d3).any(|g| net.project(g.0, lx, ly).1 < (GAP - 0.5) * k) {
                        return Err(None);
                    }
                    s += 10.0;
                }
                Ok((v, s_x))
            };
            let step = J3_STEP.max(r_aim / 60.0);
            let mut d3 = J3_MIN.max(lead + split_len);
            'search: loop {
                d3 += step;
                if d3 > limit || tries >= RAMP_TRIES {
                    break;
                }
                let (e, t, f, x, y, th) = {
                    let net = &self.w.net;
                    let Some((e, t, f)) = seg_at(net, &route, d3) else { continue };
                    if t < 10.0 || t > net.edge_len[e as usize] - 10.0 {
                        continue;
                    }
                    // Skip spots on a ramp or at another level before fitting any shapes at this spot.
                    let vert = net.edge_vert(e);
                    if (geom::height_at(vert, t) - meet.m()).abs() >= 0.01 || geom::on_ramp(vert, t - 1.0, t + 1.0) {
                        continue;
                    }
                    let Some((x, y, th)) = at(net, &route, d3) else { break };
                    (e, t, f, x, y, th)
                };
                let p3 = local(x, y);
                let psi = (th.cos() * nrm.0 + th.sin() * nrm.1).atan2(th.cos() * u.0 + th.sin() * u.1);
                // T-3188: a route nearly parallel to the main takes a flyover too, J3 two GAPs off it
                let shallow = psi < SHALLOWEST;
                if !(-SHALLOWEST..=STEEPEST).contains(&psi) || p3.1 < if shallow { 2.0 * GAP } else { GAP + 5.0 } {
                    continue;
                }
                // back along the route from J3, and toward the main square to it
                let b = (-psi.cos(), -psi.sin());
                let m = (psi.sin(), -psi.cos());
                let mut can_cut = false;
                for &(beside, swing) in &LEGS {
                    enum TryShape {
                        NoFit,
                        SkipSpot,
                        RampFailed,
                        Ready(Line),
                    }
                    let res = geom::with_ramps(ramps, || {
                        let net = &self.w.net;
                        let found = if beside {
                            // case A: GAP beside J3's tangent from the split back, then straight to the
                            // main at `phi`: along that tangent where it meets the main far enough
                            // ahead, else (T-3169, T-3188) further ahead and steeper, so the crossing
                            // curve has the room its radius wants
                            let n0 = (p3.0 + (lead + split_len) * b.0 + GAP * m.0, p3.1 + (lead + split_len) * b.1 + GAP * m.1);
                            let near = [n0, (p3.0 + lead * b.0, p3.1 + lead * b.1)];
                            // the far side's last corner, far_gap across the main
                            let mut c = (n0.0 - (n0.1 + far_gap) / psi.max(SHALLOWEST).tan()).max(jog_d + far_gap / jog.tan() + 2.0);
                            let mut got = None;
                            for _ in 0..if grow.is_some() { 12 } else { 4 } {
                                let phi = (n0.1 + far_gap).atan2(n0.0 - c);
                                let x_c = c + far_gap / phi.tan();
                                if phi > CROSS_MAX || x_c > main_room {
                                    break;
                                }
                                let Some(far) = far_side(x_c, phi, swing) else {
                                    c += 0.25 * r_aim;
                                    continue;
                                };
                                match leg(net, far, &near, p3, (x, y), d3) {
                                    Ok(r) => {
                                        got = Some(r);
                                        break;
                                    }
                                    Err(Some(more)) => c += more + more.signum(),
                                    Err(None) => break,
                                }
                            }
                            got
                        } else {
                            // case B: from just past J3 straight to a crossing far enough ahead, a little
                            // further out where the turn is sharp, so its arc holds the radius aimed for
                            let mut x_need = room_j;
                            let mut got = None;
                            for _ in 0..if grow.is_some() { 12 } else { 4 } {
                                let mut lead = SPLIT_LEAD;
                                for _ in 0..3 {
                                    let phi = (p3.1 + lead * b.1).atan2(p3.0 + lead * b.0 - x_need);
                                    lead = SPLIT_LEAD.max(1.2 * r_aim * ((phi - psi).max(0.0) / 2.0).tan());
                                }
                                let p1 = (p3.0 + lead * b.0, p3.1 + lead * b.1);
                                let phi = p1.1.atan2(p1.0 - x_need);
                                if phi - psi < 0.03 || phi > CROSS_MAX || x_need > main_room {
                                    break;
                                }
                                let Some(far) = far_side(x_need, phi, swing) else { break };
                                match leg(net, far, &[p1], p3, (x, y), d3) {
                                    Ok(r) => {
                                        got = Some(r);
                                        break;
                                    }
                                    Err(Some(more)) if more > 0.0 => x_need += more + 1.0,
                                    Err(_) => break,
                                }
                            }
                            got
                        };
                        let Some((v, s_x)) = found else { return TryShape::NoFit };
                        if !can_cut {
                            let Ok((nd3, _)) = net.split_joint(e, t) else {
                                return TryShape::SkipSpot;
                            };
                            if nd3.level != meet || (nd3.x - x).hypot(nd3.y - y) > 0.01 * k {
                                return TryShape::SkipSpot;
                            }
                            can_cut = true;
                        }
                        tries += 1;
                        let at_j: Vec<u32> = net.ports_at(j).ends().iter().map(|&c| c >> 1).collect();
                        let on = [&at_j[..], &[e][..]];
                        match ramp_leg(net, &v, [level, meet], s_x, shore, reach, on) {
                            Some(shape) => TryShape::Ready(shape),
                            None => TryShape::RampFailed,
                        }
                    });
                    let shape = match res {
                        TryShape::NoFit => continue,
                        TryShape::SkipSpot => continue 'search,
                        TryShape::RampFailed => {
                            if tries >= RAMP_TRIES {
                                break 'search;
                            }
                            continue;
                        }
                        TryShape::Ready(s) => s,
                    };
                    let (j3, e3b, leg_e) = *alloc.get_or_insert_with(|| (self.w.net.alloc_node(), self.w.net.alloc_edge(), self.w.net.alloc_edge()));
                    let saved_ids = *ids;
                    let Ok((_, first3, second3)) = self.w.net.split_plan(e, t) else { continue 'search };
                    let built = build_flyover(
                        &self.w.net, j, re, &route, &joined, plain_out, crossing_out,
                        (j3, e3b, leg_e), (e, t, f, d3, first3, second3),
                        (&shape, shift), stored, ids,
                    );
                    if let Some(more) = built {
                        let laid = match self.w.sketch(Op::Batch(more.clone()), true) {
                            Ok(inv) => {
                                let net = &self.w.net;
                                let clean = !crate::track::capacity::junction_crosses(net, j) && !crate::track::capacity::junction_crosses(net, j3);
                                self.w.unsketch(inv);
                                clean
                            }
                            Err(_) => false,
                        };
                        if laid {
                            return Some((more, vec![j3], vec![e3b, leg_e], shape));
                        }
                    }
                    *ids = saved_ids;
                    if tries >= RAMP_TRIES {
                        break 'search;
                    }
                }
            }
            }
        }
        if let Some((j3, e3b, leg_e)) = alloc {
            self.release(&[j3], &[e3b, leg_e]);
        }
        None
    }
}

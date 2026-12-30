//! Joining pieces across plain joints into one (T-244, T-418).

use super::*;
use crate::track::geom::{Corner, Lv};
use crate::track::heights::{self, LaidRamp, Line};
use crate::track::lateral::beside_s;
use crate::track::net::EndShift;

/// An edge's vertices (`Network::line_points`); `moved` puts nodes somewhere else.
pub(crate) fn vertices_of(net: &Network, d: &EdgeData, moved: &[(u32, f64, f64)]) -> Vec<Corner> {
    net.line_points([d.a, d.b], d.shift, &d.pis, |n| moved.iter().find(|m| m.0 == n).map(|m| (m.1, m.2)))
}

/// An edge's line, with its nodes at their levels now (`vertices_of`).
pub(crate) fn line_of(net: &Network, d: &EdgeData, moved: &[(u32, f64, f64)]) -> Line {
    Line { v: vertices_of(net, d, moved), from: net.node_level[d.a as usize], ramps: d.ramps.clone() }
}

/// Join the vertex lists (each paired with its fitted radii) of consecutive pieces into one vertex list,
/// dropping collinear joints and freezing any corner radius that re-fitting would shift.
fn concat_part_pis(net: &Network, parts: Vec<(Vec<Corner>, Vec<f64>)>) -> Vec<Corner> {
    let mut verts: Vec<(Corner, f64)> = vec![];
    let last = parts.len() - 1;
    let mut before: Option<Corner> = None;
    for (p, (v, r)) in parts.into_iter().enumerate() {
        if let Some(prev) = before {
            if !geom::near_straight(prev, v[0], v[1]) {
                verts.push((v[0], 0.0));
            }
        }
        let keep = if p == last { v.len() } else { v.len() - 1 };
        before = v.len().checked_sub(2).map(|k| v[k]);
        verts.extend(v.into_iter().zip(r).take(keep).skip(1.min(p)));
    }
    let mut pis: Vec<Corner> = verts.iter().map(|v| v.0).collect();
    let want: Vec<f64> = verts.iter().map(|v| v.1).collect();
    net.keep_radii(&mut pis, &want);
    pis
}

/// The line `by` m left of the one through `v`, whose corners have the radii `r`: every curve about the same middle.
pub(crate) fn line_beside(net: &Network, v: Vec<Corner>, r: Vec<f64>, by: f64) -> (Vec<Corner>, Vec<f64>) {
    if by == 0.0 {
        return (v, r);
    }
    let scaled = net.frame().scaled();
    let legs: Vec<(f64, f64)> = v
        .windows(2)
        .map(|w| {
            let (x, y) = (if scaled { crate::track::frame::near_x(w[1].x, w[0].x) } else { w[1].x } - w[0].x, w[1].y - w[0].y);
            let l = x.hypot(y).max(1e-9);
            (x / l, y / l)
        })
        .collect();
    let last = v.len() - 1;
    let moved = v.iter().enumerate().map(|(i, p)| {
        let (from, to) = (legs[i.max(1) - 1], legs[i.min(last - 1)]);
        let (dx, dy) = geom::corner_aside(from, to, by * if scaled { crate::track::frame::merc_k(p.y) } else { 1.0 });
        let left = from.0 * to.1 - from.1 * to.0 > 0.0;
        let radius = if r[i] > 0.0 { quant((if left { r[i] - by } else { r[i] + by }).max(1.0)) } else { 0.0 };
        (Corner::new(quant(p.x + dx), quant(p.y + dy), radius), radius)
    });
    moved.unzip()
}

/// A stretch of laid track as it lies along a line beside it.
pub(crate) struct Beside {
    /// Its vertices on that line, with each corner's radius.
    verts: (Vec<Corner>, Vec<f64>),
    from: Lv,
    ramps: Vec<LaidRamp>,
    /// How its own line runs along that (`beside_s`).
    along: Vec<[f64; 2]>,
    pub(crate) len: f64,
}

impl Beside {
    /// Where chainage `s` of its own line, turned as here, lies on the line beside it.
    pub(crate) fn at(&self, s: f64) -> f64 {
        beside_s(&self.along, s)
    }

    /// `line`, turned round first where `flip`, `by` m to its left.
    pub(crate) fn new(net: &Network, line: Line, flip: bool, by: f64) -> Self {
        let fit = net.fit_shape(&line.v);
        let mut r = fit.radius;
        // where its straights and curves start and end
        let cuts = |pieces: &[geom::Piece]| [0.0].into_iter().chain(pieces.iter().map(|p| p.s0 + p.len)).collect::<Vec<f64>>();
        let mut own = cuts(&fit.pieces);
        let mut line = line;
        if flip {
            line = line.flipped(fit.len);
            r.reverse();
            own = own.iter().rev().map(|s| fit.len - s).collect();
        }
        let Line { v, from, mut ramps } = line;
        let verts = line_beside(net, v, r, by);
        let (mut along, mut len) = (vec![], fit.len);
        if by != 0.0 {
            let on = net.fit_shape(&verts.0);
            let to = cuts(&on.pieces);
            along = if to.len() == own.len() { own.into_iter().zip(to).map(|(s, t)| [s, t]).collect() } else { vec![[0.0, 0.0], [fit.len, on.len]] };
            len = beside_s(&along, fit.len);
            for r in &mut ramps {
                let (a, b) = r.span();
                *r = LaidRamp::new(beside_s(&along, a), beside_s(&along, b), r.to);
            }
        }
        Self { verts, from, ramps, along, len }
    }

    /// Stretches put end to end as one line: the shape unchanged, each corner keeping its radius, a joint dropped as a
    /// vertex where it can be.
    pub(crate) fn joined(net: &Network, parts: &[&Beside]) -> Line {
        // A joint is dropped as a vertex unless it is more than `JOINT_KINK_M` off the straight between its neighbours. Two pieces may meet
        // at up to twice the heading tolerance (T-1964); dropping such a joint moves the track by at
        // most `JOINT_KINK_M`, where a corner kept there would slow trains and squeeze the curves
        // beside it.
        let v = concat_part_pis(net, parts.iter().map(|p| p.verts.clone()).collect());
        Line { v, from: parts[0].from, ramps: heights::concat(parts.iter().map(|p| (p.len, &p.ramps[..]))) }
    }
}

/// One piece as it lies along the line it is joined into.
struct Laid {
    piece: u32,
    data: EdgeData,
    /// Whether it runs against the joined line.
    flip: bool,
    /// How far left of the joined line its own runs.
    aside: f64,
    on: Beside,
}

impl Laid {
    fn new(net: &Network, piece: u32, data: EdgeData, flip: bool, aside: f64) -> Self {
        let on = Beside::new(net, line_of(net, &data, &[]), flip, -aside);
        Self { piece, data, flip, aside, on }
    }
    /// The node at its end where the joined line starts (`k` 0) or ends (1).
    fn node(&self, k: usize) -> u32 {
        if (k == 0) == self.flip { self.data.b } else { self.data.a }
    }
}

/// Whether edge `e` can be laid as `line`: a curve of a piece moved onto its line may come out too tight.
fn can_be_laid(net: &Network, e: u32, parts: &[&Laid], line: &Line) -> bool {
    parts.iter().all(|p| p.aside == 0.0) || {
        let f = geom::at_least(net.fit_shape(&line.v), net.edge_kind[e as usize].spec().min_radius);
        f.issues.is_empty() && f.clamped.is_empty() && heights::issues(line.from, &line.ramps, net.edge_ramps(e).floor, Lv::MIN).is_empty()
    }
}

impl TrackWorld {
    /// Ops joining edge `e` with the pieces at its joints (T-244, `Network::plain_joint_other`) within `reach` of
    /// chainage `s`, so something placed at `s` has room; and where `s` is on the joined edge,
    /// which keeps `e`'s id and direction. The shape is unchanged (a radius the joined fit would
    /// change is set to the one it had; a joint up to `JOINT_KINK_M` off the straight is
    /// straightened), lines through it follow. Pieces join when both are
    /// constructed or both blueprint (switched alike), with the same track count (T-624) and type
    /// (high speed or not, T-817) and speed limit (T-3405, so a limit is never lost or spread); a built piece's cost is derived from its shape, so the joined
    /// edge costs what the two did. None if no joint is that near.
    pub(crate) fn unjoin_near(&self, e: u32, s: f64, reach: f64) -> Option<(Vec<Op>, f64)> {
        self.unjoin_near_after(e, s, reach, &[])
    }

    /// T-5418: `unjoin_near` after `prior`, ops of the same edit not yet applied (the joins for the other pieces a
    /// station stands on). The network does not hold what `prior` does yet, so a piece `prior` writes or deletes is
    /// neither joined nor joined onto, and every line `prior` sets is rewritten from what `prior` leaves it: joins
    /// computed one after another compose in one batch.
    pub(crate) fn unjoin_near_after(&self, e: u32, s: f64, reach: f64, prior: &[Op]) -> Option<(Vec<Op>, f64)> {
        let (ops, before) = self.join_within(e, [s, self.net.edge_len[e as usize] - s], reach, prior)?;
        Some((ops, s + before))
    }

    /// The ops joining edge `e` across its end `k`'s joints while they lie nearer than `reach` from a point `gaps[k]`
    /// from that end (`unjoin_near_after`'s rule), and the length the join puts before `e`'s a end.
    fn join_within(&self, e: u32, gaps: [f64; 2], reach: f64, prior: &[Op]) -> Option<(Vec<Op>, f64)> {
        let net = &self.net;
        let taken = |p: u32| edge_set_in(prior, p);
        let d = net.edge_data(e).filter(|_| !taken(e))?;
        if !d.tracks.blueprint_nodes().is_empty() {
            return None;
        }
        // T-418: joint after joint on each side, nearest first, until the reach is clear (a
        // platform over several short segments)
        let mut sides: [Vec<Laid>; 2] = [vec![], vec![]];
        let mut seen = vec![e];
        for (k, side) in sides.iter_mut().enumerate() {
            let (mut gap, mut aside) = (gaps[k], 0.0);
            // (`cur`'s end `end` is the joint; each piece is compared with the one before it, which is alike to `e`)
            let (mut cur, mut end) = (e, k);
            while gap < reach {
                let Some((o, which)) = net.joint_joinable(cur, end).filter(|j| !seen.contains(&j.0) && !taken(j.0)) else { break };
                let Some(od) = net.edge_data(o) else { break };
                seen.push(o);
                let step = net.line_step(net.end_node(cur, end as u32), cur << 1 | end as u32, o << 1 | which);
                aside += if k == 1 { step } else { -step };
                let part = Laid::new(net, o, od, which as usize == k, aside);
                gap += part.on.len;
                (cur, end) = (o, 1 - which as usize);
                side.push(part);
            }
        }
        if sides.iter().all(|m| m.is_empty()) {
            return None;
        }
        // Where the joined line can't be laid, the outermost piece goes (the side reaching farther first) until it can.
        let own = Laid::new(net, e, d.clone(), false, 0.0);
        let (line, eases) = loop {
            let parts: Vec<&Laid> = sides[0].iter().rev().chain([&own]).chain(&sides[1]).collect();
            let line = Beside::joined(net, &parts.iter().map(|p| &p.on).collect::<Vec<_>>());
            let order: Vec<_> = parts.iter().map(|p| (p.piece, p.flip, &p.data.tracks, &p.on.along[..])).collect();
            let eases = net.joined_eases(&d.tracks, &order);
            if let Some(eases) = eases.filter(|_| can_be_laid(net, e, &parts, &line)) {
                break (line, eases);
            }
            let far = |k: usize| sides[k].iter().map(|m| m.on.len).sum::<f64>() + gaps[k];
            let k = if sides[1].is_empty() || (!sides[0].is_empty() && far(0) >= far(1)) { 0 } else { 1 };
            sides[k].pop();
            if sides.iter().all(|m| m.is_empty()) {
                return None;
            }
        };
        let before = sides[0].iter().map(|m| m.on.len).sum::<f64>();
        let [a, b] = [0, 1].map(|k| sides[k].last().unwrap_or(&own).node(k));
        // T-3137: the joined edge's ends are its outer pieces' far ends, each track's by its slot along the joined edge
        let (mut tracks, mut shift) = (d.tracks.clone(), d.shift);
        tracks.set_eases(eases);
        for (k, side) in sides.iter().enumerate() {
            if let Some(m) = side.last() {
                shift[k] = if m.flip { EndShift::turned(m.data.shift) } else { m.data.shift }[k].moved(-m.aside);
                let outer = if m.flip { m.data.tracks.reversed() } else { m.data.tracks.clone() };
                for (t, o) in tracks.recs_mut().iter_mut().zip(outer.recs()) {
                    t.join[k] = o.join[k];
                    t.end[k] = o.end[k];
                }
                tracks.mark_branch(k, outer.is_branch_end(k));
            }
        }
        let joined = EdgeData { a, b, tracks, pis: line.corners(), ramps: line.ramps, built: d.built, off: d.off, kind: d.kind, sep: d.sep, limit: d.limit, ramp: d.ramp, day: sides.iter().flatten().fold(d.day, |day, m| crate::track::net::earliest_day(day, m.data.day)), bundle: d.bundle, shift };
        let (mut off, mut base) = (0.0, 0);
        let pieces = sides[0].iter().rev().chain([&own]).chain(&sides[1]);
        let parts: Vec<JoinPart> = pieces
            .map(|m| {
                let p = JoinPart { along: m.on.along.clone(), aside: m.aside, ..JoinPart::new(net, &d.tracks, m.piece, m.flip, off, base) };
                off += m.on.len;
                base += p.cuts;
                p
            })
            .collect();
        let remap = TrackRemap::Join { onto: e, parts: parts.clone() };
        let mut ops = vec![Op::Edge { id: e, data: Some(joined) }];
        ops.extend(remap.carried_stations(net));
        ops.push(Op::JoinSpread { target: e, parts });
        for (k, side) in sides.iter().enumerate() {
            for m in side {
                ops.push(Op::Edge { id: m.piece, data: None });
                ops.push(Op::Node { id: m.node(1 - k), data: None });
            }
        }
        carry_lines(net, &mut ops, prior, std::slice::from_ref(&remap));
        debug_assert!(!ops.iter().any(|o| matches!(o, Op::Edge { id, .. } if taken(*id))), "a join writes or deletes a piece the batch already set");
        Some((ops, before))
    }
}
//! Joining pieces across plain joints into one (T-244, T-418).

use super::*;
use crate::track::geom::Pi;
use crate::track::net::Tracks;

/// An edge's vertices: its a node, its PIs, its b node; `moved` puts one node somewhere else.
pub(crate) fn vertices_of(net: &Network, d: &EdgeData, moved: &[(u32, f64, f64)]) -> Vec<Pi> {
    let at = |n: u32| -> Pi {
        let i = n as usize;
        match moved.iter().find(|m| m.0 == n) {
            Some(&(_, x, y)) => Pi::new(x, y, 0.0, net.node_level[i]),
            None => Pi::new(net.node_x[i], net.node_y[i], 0.0, net.node_level[i]),
        }
    };
    let mut v = vec![at(d.a)];
    v.extend_from_slice(&d.pis);
    v.push(at(d.b));
    v
}

/// Join the vertex lists (each paired with its fitted radii) of consecutive pieces into one vertex list,
/// dropping collinear level-matching joints and freezing any corner radius that re-fitting would shift.
pub(crate) fn concat_part_pis(net: &Network, parts: Vec<(Vec<Pi>, Vec<f64>)>) -> Vec<Pi> {
    let mut verts: Vec<(Pi, f64)> = vec![];
    let last = parts.len() - 1;
    let mut before: Option<Pi> = None;
    for (p, (v, r)) in parts.into_iter().enumerate() {
        if let Some(prev) = before {
            if !(prev.level == v[0].level && v[0].level == v[1].level) || !geom::near_straight(prev, v[0], v[1]) {
                verts.push((v[0], 0.0));
            }
        }
        let keep = if p == last { v.len() } else { v.len() - 1 };
        before = v.len().checked_sub(2).map(|k| v[k]);
        verts.extend(v.into_iter().zip(r).take(keep).skip(1.min(p)));
    }
    let mut pis: Vec<Pi> = verts.iter().map(|v| v.0).collect();
    let f = net.fit(&pis);
    for j in 1..pis.len() - 1 {
        let want = verts[j].1;
        if want > 0.0 && (f.radius[j] - want).abs() > 0.01 {
            pis[j].radius = quant(want);
        }
    }
    pis
}

/// How far a ramp may sit from where it was after pieces join, m (`heights_kept`).
const RAMP_KEPT_M: f64 = 0.5;

/// The pieces joined onto an edge on each side, nearest first: (edge, its end at the joint nearer the edge, data).
type Sides = [Vec<(u32, u32, EdgeData)>; 2];

/// The PIs of edge `own` joined with the pieces in `sides` (`unjoin_near`): the shape unchanged,
/// each corner keeping its radius, a joint dropped as a vertex where it can be.
fn joined_pis(net: &Network, own: &[Pi], sides: &Sides) -> Vec<Pi> {
    // the vertices of each part in the joined edge's direction, with each corner's radius
    let radii = |v: &[Pi]| net.fit(v).radius;
    let oriented = |od: &EdgeData, flip: bool| {
        let mut v = vertices_of(net, od, &[]);
        let mut r = radii(&v);
        if flip {
            v.reverse();
            r.reverse();
        }
        (v, r)
    };
    let mut parts: Vec<(Vec<Pi>, Vec<f64>)> = sides[0].iter().rev().map(|(_, which, od)| oriented(od, *which == 0)).collect();
    parts.push((own.to_vec(), radii(own)));
    parts.extend(sides[1].iter().map(|(_, which, od)| oriented(od, *which == 1)));
    // A joint is dropped as a vertex unless its level differs from a neighbour's (a ramp is
    // centred between two vertices of different levels, so dropping it would move the ramp) or
    // it is more than `JOINT_KINK_M` off the straight between its neighbours. Two pieces may meet
    // at up to twice the heading tolerance (T-1964); dropping such a joint moves the track by at
    // most `JOINT_KINK_M`, where a corner kept there would slow trains and squeeze the curves
    // beside it.
    concat_part_pis(net, parts)
}

/// T-5418b: the stored records of edge `e` (`d`) joined with the pieces in `sides` (`Network::joined_eases`).
fn joined_eases(net: &Network, e: u32, d: &EdgeData, sides: &Sides) -> Option<Vec<crate::track::tracks::TrackEase>> {
    let order: Vec<_> = sides[0].iter().rev().map(|(o, which, od)| (*o, *which == 0, &od.tracks)).chain([(e, false, &d.tracks)]).chain(sides[1].iter().map(|(o, which, od)| (*o, *which == 1, &od.tracks))).collect();
    net.joined_eases(&d.tracks, &order)
}

/// Whether the joined shape `pis` of edge `e` and the pieces in `sides` has the heights those
/// pieces have, each ramp where it was (`RAMP_KEPT_M`).
fn heights_kept(net: &Network, e: u32, sides: &Sides, pis: &[Pi]) -> bool {
    let mut was: Vec<[f64; 2]> = vec![];
    let mut at = 0.0;
    let mut add = |o: u32, flip: bool| {
        let len = net.edge_len[o as usize];
        let v = net.edge_vert(o);
        if flip {
            was.extend(v.iter().rev().map(|p| [at + len - p[0], p[1]]));
        } else {
            was.extend(v.iter().map(|p| [at + p[0], p[1]]));
        }
        at += len;
    };
    for &(o, which, _) in sides[0].iter().rev() {
        add(o, which == 0);
    }
    add(e, false);
    for &(o, which, _) in &sides[1] {
        add(o, which == 1);
    }
    geom::same_profile(&was, &net.fit_edge(e, pis).vert, RAMP_KEPT_M)
}

impl TrackWorld {
    /// Ops joining edge `e` with the pieces at its joints (T-244, `Network::plain_joint_other`) within `reach` of
    /// chainage `s`, so something placed at `s` has room; and where `s` is on the joined edge,
    /// which keeps `e`'s id and direction. The shape is unchanged (a radius the joined fit would
    /// change is set to the one it had; a joint up to `JOINT_KINK_M` off the straight is
    /// straightened), lines through it follow. Pieces join when both are
    /// constructed or both blueprint (switched alike), with the same track count (T-624) and type
    /// (high speed or not, T-817) and speed limit (T-3405, so a limit is never lost or spread); a built piece's cost is derived from its shape, so the joined
    /// edge costs what the two did. A piece whose joining would move a ramp is left as it is (T-1917). None if no joint is that near.
    #[cfg(feature = "track-api")]
    pub(crate) fn unjoin_near(&self, e: u32, s: f64, reach: f64) -> Option<(Vec<Op>, f64)> {
        self.unjoin_near_after(e, s, reach, &[])
    }

    /// T-5418: `unjoin_near` after `prior`, ops of the same edit not yet applied (the joins for the other pieces a
    /// station stands on). The network does not hold what `prior` does yet, so a piece `prior` writes or deletes is
    /// neither joined nor joined onto, and every line `prior` sets is rewritten from what `prior` leaves it: joins
    /// computed one after another compose in one batch.
    #[cfg(feature = "track-api")]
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
        if !d.thru.is_empty() {
            return None;
        }
        let own = vertices_of(net, &d, &[]);
        // T-418: joint after joint on each side, nearest first, until the reach is clear (a
        // platform over several short segments)
        let mut sides: Sides = [vec![], vec![]];
        let mut seen = vec![e];
        for (k, side) in sides.iter_mut().enumerate() {
            let mut gap = gaps[k];
            // (`cur`'s end `end` is the joint; each piece is compared with the one before it, which is alike to `e`)
            let (mut cur, mut end) = (e, k);
            while gap < reach {
                let Some((o, which)) = net.joint_joinable(cur, end).filter(|j| !seen.contains(&j.0) && !taken(j.0)) else { break };
                let Some(od) = net.edge_data(o) else { break };
                seen.push(o);
                gap += net.edge_len[o as usize];
                (cur, end) = (o, 1 - which as usize);
                side.push((o, which, od));
            }
        }
        if sides.iter().all(|m| m.is_empty()) {
            return None;
        }
        // T-1917: a ramp is laid within the room of the legs at its two levels, so joined pieces can
        // give it more room and it moves. Pieces join only where heights stay as they are: the
        // outermost piece goes (the side reaching farther first) until they do.
        let (pis, eases) = loop {
            let pis = joined_pis(net, &own, &sides);
            if let Some(eases) = joined_eases(net, e, &d, &sides).filter(|_| heights_kept(net, e, &sides, &pis)) {
                break (pis, eases);
            }
            let far = |k: usize| sides[k].iter().map(|m| net.edge_len[m.0 as usize]).sum::<f64>() + gaps[k];
            let k = if sides[1].is_empty() || (!sides[0].is_empty() && far(0) >= far(1)) { 0 } else { 1 };
            sides[k].pop();
            if sides.iter().all(|m| m.is_empty()) {
                return None;
            }
        };
        let before = sides[0].iter().map(|m| net.edge_len[m.0 as usize]).sum::<f64>();
        let a =sides[0].last().map_or(d.a, |m| net.end_node(m.0, 1 - m.1));
        let b = sides[1].last().map_or(d.b, |m| net.end_node(m.0, 1 - m.1));
        // T-3137: the joined edge's ends are its outer pieces' far ends, each track's by its slot along the joined edge
        let mut tracks = d.tracks.clone();
        tracks.set_eases(eases);
        for (k, side) in sides.iter().enumerate() {
            if let Some(m) = side.last() {
                let outer = if m.1 as usize == k { m.2.tracks.reversed() } else { m.2.tracks.clone() };
                for (t, o) in tracks.recs_mut().iter_mut().zip(outer.recs()) {
                    t.join[k] = o.join[k];
                    t.end[k] = o.end[k];
                }
            }
        }
        let joined = EdgeData { a, b, tracks, pis: pis[1..pis.len() - 1].to_vec(), built: d.built, off: d.off, thru: vec![], kind: d.kind, sep: d.sep, limit: d.limit, ramp: d.ramp, day: sides.iter().flatten().fold(d.day, |day, m| crate::track::net::earliest_day(day, m.2.day)), bundle: d.bundle };
        // each part's direction that runs the joined edge's way, and its tracks
        let mut forward: Vec<(u32, u32, &Tracks)> = vec![(e, 0, &d.tracks)];
        forward.extend(sides[0].iter().map(|(o, which, od)| (*o, if *which == 1 { 0 } else { 1 }, &od.tracks)));
        forward.extend(sides[1].iter().map(|(o, which, od)| (*o, if *which == 0 { 0 } else { 1 }, &od.tracks)));
        // T-4037: the pieces in the joined edge's order, each whether it runs against it, its tracks, where it starts
        // along the joined edge and the joined edge's part its first part becomes (the cuts before it)
        let mut order: Vec<(u32, bool, &Tracks, f64, u32)> = vec![];
        let (mut off, mut base) = (0.0, 0);
        let pieces = sides[0].iter().rev().map(|(o, which, od)| (*o, *which == 0, &od.tracks)).chain([(e, false, &d.tracks)]).chain(sides[1].iter().map(|(o, which, od)| (*o, *which == 1, &od.tracks)));
        for (q, flip, recs) in pieces {
            order.push((q, flip, recs, off, base));
            off += net.edge_len[q as usize];
            base += net.stops_cut_on(q).count() as u32;
        }
        // slot i carries on as slot i along the joined edge (T-4033: the track keeps its place)
        let joined_key = |recs: &Tracks, key: u8, flip: bool| d.tracks.joined_key(recs, key, flip);
        let mut ops = vec![Op::Edge { id: e, data: Some(joined) }];
        // anchors on the pieces go along with them, at the same place, their tracks renamed
        let mut renamed: Vec<(u32, bool, &Tracks)> = vec![];
        for &(q, flip, recs, off, _) in &order {
            let len = net.edge_len[q as usize];
            for m in net.stops_cut_on(q) {
                let Some(was) = net.station_data(m) else { continue };
                let mut sd = was.clone();
                sd.at.slots_moved(|k| joined_key(recs, k, flip));
                sd.at.carried_onto(e, off, len, flip);
                renamed.push((m, flip, recs));
                if sd != was {
                    ops.push(Op::Station { node: m, data: Some(sd) });
                }
            }
        }
        // T-5170: carry stored spread pushes across the joined pieces onto `e` at apply time (so multiple joins in one
        // batch compose sequentially without overwriting each other).
        let parts: Vec<(u32, bool, f64, f64, Vec<(u8, u8)>)> = order
            .iter()
            .map(|&(p, flip, recs, off, _)| {
                let map = recs.recs().iter().map(|r| (r.key, joined_key(recs, r.key, flip))).collect();
                (p, flip, net.edge_len[p as usize], off, map)
            })
            .collect();
        ops.push(Op::JoinSpread { target: e, parts });
        for &(o, which, _) in sides.iter().flatten() {
            ops.push(Op::Edge { id: o, data: None });
            ops.push(Op::Node { id: net.end_node(o, which), data: None });
        }
        let on_forward = |piece: u32| forward.iter().any(|f| f.0 == piece);
        let over = |path: &[PathEntry], vias: &[crate::track::vias::Via]| path.iter().any(|&p| on_forward(path_edge(p))) || vias.iter().any(|v| on_forward(v.piece));
        let joined_path = |from: &[PathEntry]| {
            let mut path: Vec<PathEntry> = vec![];
            for &p in from {
                let pe = path_edge(p);
                match forward.iter().find(|f| f.0 == pe) {
                    Some(&(_, fwd, recs)) => {
                        let key = joined_key(recs, crate::track::net::path_key(p), fwd == 1);
                        // T-4037: its part counted along the joined edge
                        let &(_, flip, _, _, base) = order.iter().find(|x| x.0 == pe).unwrap();
                        let (j, c) = (path_part(p), net.stops_cut_on(pe).count() as u32);
                        let part = base + if flip { c.saturating_sub(j) } else { j };
                        let step = crate::track::net::entry_part(e, key, part, if path_dir(p) == fwd { 0 } else { 1 });
                        if path.last() != Some(&step) {
                            path.push(step);
                        }
                    }
                    None => path.push(p),
                }
            }
            path
        };
        for l in 0..net.line_count() as u32 {
            if !net.line_ok(l) {
                continue;
            }
            let back_over = |b: &Option<RoutedBack>| b.as_ref().is_some_and(|b| over(&b.path, &[]));
            let mut ld = match last_line(prior, l) {
                Some(Some(ld)) => {
                    if !over(&ld.path, &ld.vias) && !back_over(&ld.back) {
                        continue;
                    }
                    ld.clone()
                }
                None if over(net.line_path(l), net.line_vias(l)) || back_over(&net.line_back[l as usize]) => net.line_data(l)?,
                _ => continue,
            };
            // T-4929: its waypoints on those pieces go along with them, at the same place on their track
            for v in ld.vias.iter_mut() {
                if let Some(&(_, flip, recs, off, _)) = order.iter().find(|x| x.0 == v.piece) {
                    let len = net.edge_len[v.piece as usize];
                    (v.key, v.s, v.piece) = (joined_key(recs, v.key, flip), (off + if flip { len - v.s as f64 } else { v.s as f64 }) as f32, e);
                }
            }
            ld.path = joined_path(&ld.path);
            if let Some(b) = &mut ld.back {
                b.path = joined_path(&b.path);
            }
            ops.push(Op::Line { id: l, data: Some(ld) });
        }
        // T-4771: a line's platform pick at one of those anchors names its track as the platforms now do, its side along
        // the joined edge
        plats_renamed_after(net, &mut ops, prior, |m, side, k| match renamed.iter().find(|x| x.0 == m) {
            Some(&(_, flip, recs)) => (side ^ flip as u8, joined_key(recs, k, flip)),
            None => (side, k),
        });
        ones_flipped_after(net, &mut ops, prior, |m| renamed.iter().any(|x| x.0 == m && x.1));
        debug_assert!(!ops.iter().any(|o| matches!(o, Op::Edge { id, .. } if taken(*id))), "a join writes or deletes a piece the batch already set");
        Some((ops, before))
    }
}
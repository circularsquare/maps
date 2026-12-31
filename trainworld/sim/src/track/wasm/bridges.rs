//! Where a drawn route's levels become ramps (`shaped`), and what that needs (`bridged`, `raise_end`, `flat_spans`).

use super::*;

fn end_levels(shape: &[Pi]) -> [Lv; 2] {
    [shape[0].level, shape[shape.len() - 1].level]
}

impl TrackApi {
    /// T-656: `shape` as a bridge over wide water it crosses at ground level, or None where it needs
    /// none. With no room on land for the ramps it is left as drawn and `bridge_failed` set, so other
    /// ways are tried. `lift`: which ends are new nodes, free to stay up on the bridge where they are
    /// over water (T-1269).
    fn bridged(&mut self, shape: &[Pi], lift: [bool; 2], full: bool) -> Option<Line> {
        let mask = self.w.net.water_mask.as_ref();
        // T-3106: street tram track follows a street, which crosses water on a bridge of its own
        if self.route_kind == TrackKind::StreetTram || mask.is_empty() || shape.iter().all(|p| !p.level.is_ground()) {
            return None;
        }
        // The bridge lays its own ramps. A short leg can stay up even when the drawing's ramp would not fit.
        let f = geom::at_least(self.w.net.fit_shape(shape), self.route_kind.spec().min_radius);
        let wet = bridge::water(mask, &f, lift, end_levels(shape));
        let least = if full { geom::ramps().per_level } else { geom::ramps().floor };
        let b = bridge::over(&f, shape, &wet, [Lv::GROUND, Lv::of(1)], lift, least);
        self.bridge_failed |= b.is_err();
        let line = b.ok().flatten();
        self.route_on_bridge = line.is_some();
        line
    }

    /// Check the finished drawing because laid track has a looser limit for cuts and older crossings.
    /// `lift` marks the new nodes.
    pub(super) fn low_over_water(&self, line: &Line, lift: [bool; 2]) -> Option<f64> {
        let net = &self.w.net;
        let mask = net.water_mask.as_ref();
        if self.route_kind == TrackKind::StreetTram || mask.is_empty() {
            return None;
        }
        let f = geom::at_least(net.fit_shape(&line.v), self.route_kind.spec().min_radius);
        if !f.issues.is_empty() {
            return None;
        }
        geom::low_wet(&heights::vert(line.from, &line.ramps, f.len), &bridge::water(mask, &f, lift, [line.from, line.to()]))
    }

    /// T-2414: what a bridge refusal names: the end of `shape` (start first) with water within a
    /// ramp and its shore, where the end cannot move up (a station, a junction, built track); else
    /// `BridgeNoRoom`. `free`: which ends are new nodes; `station`: which are at a station.
    pub(super) fn short_end(&self, shape: &[Pi], ends: [&Resolved; 2], free: [bool; 2], station: [bool; 2]) -> Issue {
        let net = &self.w.net;
        let f = net.fit_shape(shape);
        let wet = bridge::water(net.water_mask.as_ref(), &f, free, end_levels(shape));
        let (Some(first), Some(last)) = (wet.first(), wet.last()) else { return Issue::BridgeNoRoom };
        let reach = geom::ramps().floor + 2.0 * WATER_STEP;
        for k in 0..2 {
            let near = if k == 0 { first[0] < reach } else { f.len - last[1] < reach };
            if !near || free[k] {
                continue;
            }
            let r = ends[k];
            let i = r.node as usize;
            let on_track = net.node_ok(r.node);
            if station[k] {
                return Issue::BridgeNoRoomStation;
            }
            if r.new_junction || on_track && net.port_count(i as u32) >= 2 {
                return Issue::BridgeNoRoomJunction;
            }
            if on_track && net.node_ports[i].ends().iter().any(|&c| net.edge_built[(c >> 1) as usize]) {
                return Issue::BridgeNoRoomBuilt;
            }
        }
        Issue::BridgeNoRoom
    }

    /// T-2414: the ops that put `n`, a dead end of blueprint track at ground level (no station), a
    /// level up, its piece of track ramping up to it as near it as the bridge's ramps fit. The
    /// piece is at ground level or one up (a bridge, or a ramp over track); what is up
    /// now stays up, its ramps laid again, so a bridge just before `n` carries on to it. None for
    /// any other node, or where the ramp has no room on that piece.
    pub(super) fn raise_end(&self, n: u32) -> Option<Vec<Op>> {
        if !self.dead_end_on_ground(n) {
            return None;
        }
        let net = &self.w.net;
        let e = net.node_ports[n as usize].ends()[0] >> 1;
        // T-3027: its ramps laid again as its own are
        let _ramps = geom::ramps_scope(net.edge_ramps(e));
        let mut d = net.edge_data(e)?;
        if d.built || d.a == d.b || d.ramps.iter().any(|r| !(Lv::GROUND..=Lv::of(1)).contains(&r.to)) {
            return None;
        }
        let at_b = d.b == n;
        let mut line = net.edge_line(e);
        if !at_b {
            line = line.flipped(net.edge_len[e as usize]);
        }
        // the stretches up now, along the piece from its far end
        let g = net.fit_line(&line);
        let now = line.drawn(&g);
        let mut held: Vec<[f64; 2]> = vec![];
        let mut s = 0.0;
        while s <= g.len {
            if geom::height_at(&g.vert, s) >= LEVEL_H - 0.01 {
                match held.last_mut() {
                    Some(h) if s - h[1] < 2.5 => h[1] = s,
                    _ => held.push([s, s]),
                }
            }
            s += 2.0;
        }
        let last = now.len() - 1;
        let shape: Vec<Pi> = now.iter().enumerate().map(|(i, p)| if i == 0 || i == last { *p } else { Pi { level: Lv::GROUND, ..*p } }).collect();
        let mut wet = if d.kind == TrackKind::StreetTram { vec![] } else { bridge::water(net.water_mask.as_ref(), &g, [false, true], end_levels(&shape)) };
        // Separate crossings on this piece may already be legal at ground level.
        wet.retain(|w| w[1] == g.len);
        wet.extend(held);
        wet.push([g.len - 1e-3, g.len]);
        wet.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let up_node = |m: u32| net.node_data(m).map(|p| Op::Node { id: m, data: Some(NodeData { level: Lv::of(1), ..p }) });
        let far = if at_b { d.a } else { d.b };
        let mut ops = vec![up_node(n)?];
        match bridge::over(&g, &shape, &wet, [Lv::GROUND, Lv::of(1)], [false, true], geom::ramps().per_level) {
            Ok(Some(up)) => d.ramps = if at_b { up.ramps } else { up.flipped(g.len).ramps },
            // a piece too short for the ramp from another dead end goes up whole, as a new end
            // with no room would have
            _ if self.dead_end_on_ground(far) && now[0].level.is_ground() => {
                d.ramps.clear();
                ops.extend(up_node(far));
            }
            _ => return None,
        }
        ops.extend(Op::lay(e, d));
        Some(ops)
    }

    /// A plain node at ground level with one track end, no station (T-2414).
    pub(super) fn dead_end_on_ground(&self, n: u32) -> bool {
        let net = &self.w.net;
        let i = n as usize;
        net.node_ok(n) && !net.station_at_end(n) && net.port_count(i as u32) == 1 && net.node_level[i].is_ground()
    }

    /// The pieces a stroke's end `r` meets: the one it cuts, else those at its node.
    pub(super) fn pieces_met(net: &Network, r: &Resolved, other: &Resolved) -> Vec<u32> {
        if let Some(e) = r.split_orig(net, other) {
            return vec![e];
        }
        let n = Self::shifted_orig(net, r).map_or(r.node, |s| s.2.node);
        if net.node_ok(n) { net.ports_at(n).ends().iter().map(|&c| c >> 1).collect() } else { vec![] }
    }

    /// The drawing `shape` as the line it is laid as: its corners, and its levels as ramps. It is bridged over water, or
    /// ramped over or under track it crosses (`ramped`), else as drawn, a ramp in the middle of each leg that changes level,
    /// or where it clears track it crosses (`heights::clear_of`). `route_ramp_m` is then the length its ramps have.
    /// `full`: over water, require full-length ramps so a blueprint loose end can be lifted before shortening.
    pub(super) fn shaped(&mut self, shape: &[Pi], lift: [bool; 2], on: [&[u32]; 2], full: bool) -> Line {
        let now = geom::ramps();
        self.route_ramp_m = now.per_level.round() as u16;
        if let Some(line) = self.ramped(shape, lift, on, full) {
            return line;
        }
        let net = &self.w.net;
        let mut line = Line { v: geom::corners(shape), from: shape[0].level, ramps: net.decide(shape, now) };
        if !line.ramps.is_empty() {
            let f = net.fit_line(&line);
            let (kind, tracks) = (self.route_kind_of(self.route_tracks), self.route_tracks);
            let crossed = to_clear(net, &f, on, kind, |_| true, |e| net.drawing_hits(&f, tracks, self.route_pitch, e));
            let room = Room { crossed, water: water_on(net, &f, kind, lift, &line), ..Room::default() };
            let lengths = ramp_tries(self.route_kmh, kind).into_iter().filter(|&m| m as f64 <= now.per_level).map(|m| Ramps::of(m, kind));
            let tries = heights::tries(line.from, &line.ramps, f.len, now, lengths, &[]);
            if let Some((ramps, r)) = heights::moved_clear(line.from, &line.ramps, f.len, tries, &room) {
                line.ramps = ramps;
                self.route_ramp_m = r.per_level.round() as u16;
            }
        }
        line
    }

    /// `shape` as `bridged` makes it; with a ramp to try (T-1615) and track crossed at the shape's
    /// own level, ramped over or under that track instead: up first from level 0 or above, down
    /// first from -1 or below. Going up from level 0 clears the water in the same pass. Sets
    /// `ramp_found` where there is such track, and `ramp_failed` where the ramps have no room. `on`: the pieces the
    /// shape meets at each end (`pieces_met`). `full`: passed to `bridged` when no track is crossed.
    pub(super) fn ramped(&mut self, shape: &[Pi], lift: [bool; 2], on: [&[u32]; 2], full: bool) -> Option<Line> {
        self.route_on_bridge = false;
        let n = shape.len();
        if self.ramp_try == Ramp::Flat || n < 2 {
            return self.bridged(shape, lift, full);
        }
        let net = &self.w.net;
        let mut f = net.fit(shape);
        let mut levels = end_levels(shape);
        if !f.issues.is_empty() || levels[0] != levels[1] && (levels[0] - levels[1]).fifths().abs() != Lv::STEP
            || shape.windows(2).filter(|w| w[0].level != w[1].level).nth(1).is_some()
        {
            return self.bridged(shape, lift, full);
        }
        // If both levels have crossings, the same physical level wins in either drawing direction.
        levels.sort_unstable();
        let spans = flat_spans(net, &f, levels, on, false);
        let crossed = levels.into_iter().zip(spans).find(|c| !c.1.is_empty());
        let Some((base, crossed)) = crossed else { return self.bridged(shape, lift, full) };
        let changing = levels[0] != levels[1];
        let prefer_up = if changing { base == levels[0] } else { base >= Lv::GROUND };
        let up = prefer_up == (self.ramp_try == Ramp::First);
        let to = base.up(if up { 1 } else { -1 });
        // street tram track stays on its street: neither raised over water nor left off the ground at an end
        let street = self.route_kind == TrackKind::StreetTram;
        let near = shape[0].level == to;
        let far = shape[n - 1].level == to;
        let bridge_water = up && base.is_ground();
        let water = if !street && (bridge_water || near != far && (base.is_ground() || to.is_ground())) {
            bridge::water(net.water_mask.as_ref(), &f, lift, end_levels(shape))
        } else { vec![] };
        let wet = if bridge_water { &water[..] } else { &[] };
        // A crossing on land must not take away the level chosen for an open end.
        let lift = if street { [false; 2] } else if changing {
            [lift[0] && wet.first().is_some_and(|w| w[0] == 0.0), lift[1] && wet.last().is_some_and(|w| w[1] == f.len)]
        } else { lift };
        // T-1708: full length with room for a station beside each crossed track's station, then without;
        // then down to 200 m with that room, then down to the floor without
        let line = if to.out_of_reach(base, self.level_reach) {
            None
        } else {
            let mut padded = crossed.clone();
            for w in &mut padded {
                let (x, y, _) = geom::pos_at(&f.pieces, w[0]);
                let h = station_room(net, x, y);
                (w[0], w[1]) = ((w[0] - h).max(0.0), (w[1] + h).min(f.len));
            }
            padded.extend(wet);
            padded.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let mut plain = crossed;
            plain.extend(wet);
            plain.sort_by(|a, b| a[0].total_cmp(&b[0]));
            let r = geom::ramps();
            let std = RAMP_PER_LEVEL.min(r.per_level);
            let len = f.len;
            let mut lay = |padded: &[[f64; 2]], plain: &[[f64; 2]], joined: bool| {
                let try_over = |s: &[[f64; 2]], least: f64| bridge::over(&f, shape, s, [base, to], lift, least);
                let line = try_over(padded, r.per_level)
                    .or_else(|_| try_over(plain, r.per_level))
                    .or_else(|_| if std < r.per_level { try_over(padded, std) } else { Err(bridge::NoRoom) })
                    .or_else(|_| try_over(plain, r.floor))
                    .ok()??;
                f.vert = heights::vert(line.from, &line.ramps, f.len);
                // Separate spans can also expose a new crossing back on the original level.
                ((!joined || geom::low_wet(&f.vert, &water).is_none())
                    && flat_spans(net, &f, [base, to], on, joined).iter().all(Vec::is_empty)).then_some(line)
            };
            let joined = if near != far {
                let span = |s: &[[f64; 2]]| if far { [s[0][0], len] } else { [0.0, s.iter().map(|w| w[1]).fold(0.0, f64::max)] };
                lay(&[span(&padded)], &[span(&plain)], true)
            } else { None };
            joined.or_else(|| lay(&padded, &plain, false))
        };
        self.ramp_found = true;
        self.ramp_failed |= line.is_none();
        line
    }
}

/// Which way `route_op` tries a route that crosses track at its own level (T-1615).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ramp {
    Flat,
    /// Toward the other end's level, else up from level 0 or above, down from -1 or below.
    First,
    Second,
}

/// Where line `f` crosses other track: the piece, and how far along the line and the piece.
fn crossed(net: &Network, f: &geom::Fit, overlaps: bool) -> Vec<(u32, f64, f64, bool)> {
    let (mut out, mut hits) = (vec![], vec![]);
    for e in net.grid.near(&f.pieces).into_iter().filter(|&e| net.edge_ok(e)) {
        hits.clear();
        crate::track::cross::intersect_alignments(&f.pieces, net.edge_pieces(e), false, &mut hits);
        out.extend(hits.iter().filter(|h| overlaps || !h.2).map(|&(s, t, overlap)| (e, s, t, overlap)));
    }
    out
}

/// Where a line of track of `kind`, laid as `f`, crosses the track that `meets` says its ramps have to clear, measured as
/// `find_crossings` does: where the center lines cross, and at a junction's own crossing where the rails do too
/// (`rail_hits`, with a piece). None within `SHARED_NODE_CLEAR` of a node the two share. `on`: the pieces it meets at each end.
fn to_clear<'a>(
    net: &'a Network, f: &geom::Fit, on: [&[u32]; 2], kind: TrackKind, meets: impl Fn(u32) -> bool,
    rail_hits: impl Fn(u32) -> Vec<(f64, f64, bool, f64, f64)>,
) -> Vec<heights::Crossed<'a>> {
    let ends = [0.0, f.len].map(|s| geom::pos_at(&f.pieces, s));
    let past_node = |e: u32, x: f64, y: f64| !(0..2).any(|w| on[w].contains(&e) && (x - ends[w].0).hypot(y - ends[w].1) < SHARED_NODE_CLEAR * net.k_at(y));
    let mut all = crossed(net, f, false);
    all.retain(|&(e, s, _, _)| {
        let (x, y, _) = geom::pos_at(&f.pieces, s);
        meets(e) && past_node(e, x, y)
    });
    let mut out = vec![];
    for &(e, at, t, _) in &all {
        let own = (0..2).any(|w| on[w].contains(&e) && crate::track::net::parts_across(&f.pieces, w, at, net.edge_pieces(e)));
        let crossed = |s, t| heights::Crossed { s, vert: net.edge_vert(e), t, flat: kind.crosses_flat(net.edge_kind[e as usize]), own };
        out.push(crossed(at, t));
        if own {
            // Each rail crossing belongs to the nearest one of the center lines.
            let nearest = |s: f64| all.iter().filter(|c| c.0 == e).map(|c| c.1).min_by(|a, b| (a - s).abs().total_cmp(&(b - s).abs()));
            for (s, t, _, x, y) in rail_hits(e) {
                if past_node(e, x, y) && nearest(s) == Some(at) {
                    // A metre either way: a curve's chords start elsewhere once its ramp has moved, and the crossing with them.
                    out.extend([crossed(s - 1.0, t), crossed(s + 1.0, t)]);
                }
            }
        }
    }
    out
}

/// What a laid line's ramps on piece `e` have to respect: the track it crosses, but for the pairs of pieces in `but`, its
/// platforms and planned joints, and water. `old`: the ramps that stay.
pub(super) fn room_on<'a>(net: &'a Network, e: u32, line: &Line, old: &'a [(Lv, LaidRamp)], but: &BTreeSet<(u32, u32)>) -> Room<'a> {
    let (f, kind) = (net.fit_line(line), net.edge_kind[e as usize]);
    let on = [0, 1].map(|w| net.ports_at(net.end_node(e, w)).ends().iter().map(|c| c >> 1).filter(|&o| o != e).collect::<Vec<_>>());
    let meets = |o: u32| o != e && !but.contains(&(e.min(o), e.max(o)));
    let platform = |n: u32| net.platform_len(n) as f64 / 2.0 + 1.0;
    let mut taken: Vec<[f64; 2]> = net.platforms_on(e, 1.0).iter().map(|p| [p.mid - platform(p.node), p.mid + platform(p.node)]).collect();
    taken.extend(net.edge_recs[e as usize].blueprint_nodes().iter().map(|b| [b.chainage() - 1.0, b.chainage() + 1.0]));
    Room {
        crossed: to_clear(net, &f, [&on[0], &on[1]], kind, meets, |o| net.rail_hits(e, o)),
        taken,
        water: water_on(net, &f, kind, [false; 2], line),
        old,
        ..Room::default()
    }
}

/// The water that track of `kind` laid as `f` crosses, with its shores.
fn water_on(net: &Network, f: &geom::Fit, kind: TrackKind, free: [bool; 2], line: &Line) -> Vec<[f64; 2]> {
    // T-3106: street tram track lies on the street's own bridge
    if kind == TrackKind::StreetTram {
        return vec![];
    }
    bridge::water(net.water_mask.as_ref(), f, free, [line.from, line.to()]).into_iter().map(|w| [w[0] - bridge::SHORE, w[1] + bridge::SHORE]).collect()
}

/// The pairs of pieces, one of them in `laid`, that cross less than a level apart: an edit isn't refused for one that was
/// there before it.
pub(super) fn too_close(net: &Network, laid: &BTreeMap<u32, RampsLaid>) -> BTreeSet<(u32, u32)> {
    let near = |e: u32| laid.contains_key(&e);
    net.crossings.iter().filter(|c| c.kind == CrossKind::Bad && (near(c.e1) || near(c.e2))).map(|c| (c.e1, c.e2)).collect()
}

/// The ramps an edit laid on a piece, for `clear_ramps`.
#[derive(Default)]
pub(super) struct RampsLaid {
    /// Those that were there before, which stay.
    pub old: Vec<(Lv, LaidRamp)>,
    /// The level the piece was put on.
    pub level: Option<Lv>,
    /// The lengths per level they may have, longest first; none for the piece's own.
    pub lengths: Vec<u16>,
    /// The ramps each length starts from, where that isn't about the middle of the ramps laid (`ramp_in`).
    pub starts: Vec<(u16, Vec<LaidRamp>)>,
    /// Its heights before, for a change that may not turn a crossing on one level into one a level apart, or back.
    pub was: Option<Vec<[f64; 2]>>,
}

/// The level `ops` put node `n` on, else the one it has.
fn level_after(net: &Network, ops: &[Op], n: u32) -> Option<Lv> {
    let laid = ops.iter().rev().find_map(|o| match o {
        Op::Node { id, data: Some(p) } if *id == n => Some(p.level),
        _ => None,
    });
    laid.or_else(|| net.node_level.get(n as usize).copied())
}

/// The ramps `op`, a drawing's, lays on each of `pieces`, with the level each starts from.
pub(super) fn ramps_in(net: &Network, op: &Op, pieces: &[u32]) -> Vec<Vec<(Lv, LaidRamp)>> {
    let ops = if let Op::Batch(v) = op { &v[..] } else { std::slice::from_ref(op) };
    let of = |e: u32| ops.iter().rev().find_map(|o| match o {
        Op::Edge { id, data: Some(d) } if *id == e => Some(heights::with_starts(level_after(net, ops, d.a)?, &d.ramps)),
        _ => None,
    });
    pieces.iter().map(|&e| of(e).unwrap_or_default()).collect()
}

/// The ramps piece `e` has, each with the level it starts from, and whether it keeps them as `d`, how `ops` lay it: a ramp
/// from another level is another ramp.
pub(super) fn ramps_kept(net: &Network, ops: &[Op], e: u32, d: &EdgeData) -> (Vec<(Lv, LaidRamp)>, bool) {
    if !net.edge_ok(e) {
        return (vec![], false);
    }
    let from = net.node_level[net.edge_a[e as usize] as usize];
    let kept = level_after(net, ops, d.a) == Some(from) && heights::same(&d.ramps, net.laid_ramps(e));
    (heights::with_starts(from, net.laid_ramps(e)), kept)
}

impl TrackApi {
    /// An edit's `ops` with the ramps it lays, piece by piece in `laid`, moved off track they cross less than a level
    /// apart, where there is room (`heights::clear_of`). Returns the pieces changed.
    pub(super) fn clear_ramps(&mut self, ops: &mut [Op], laid: &BTreeMap<u32, RampsLaid>) -> Vec<u32> {
        if laid.is_empty() {
            return vec![];
        }
        let before = too_close(&self.w.net, laid);
        let Ok(inv) = self.w.sketch(Op::Batch(ops.to_vec()), false) else { return vec![] };
        let mut undo = vec![inv];
        let moved = self.clear_laid_ramps(laid, &before, &mut undo);
        for inv in undo.into_iter().rev() {
            self.w.unsketch(inv);
        }
        fn put(ops: &mut [Op], to: &EdgeData, e: u32) {
            for o in ops {
                match o {
                    Op::Batch(v) => put(v, to, e),
                    Op::Edge { id, data: Some(d) } if *id == e => (d.ramps, d.ramp) = (to.ramps.clone(), to.ramp),
                    _ => {}
                }
            }
        }
        moved.iter().for_each(|(e, d)| put(ops, d, *e));
        moved.into_iter().map(|m| m.0).collect()
    }

    /// `clear_ramps` on an edit that is sketched already, `before` it the pairs `too_close`: the pieces changed, sketched
    /// too, their inverses put on `undo`.
    pub(super) fn clear_laid_ramps(&mut self, laid: &BTreeMap<u32, RampsLaid>, before: &BTreeSet<(u32, u32)>, undo: &mut Vec<Sketch>) -> Vec<(u32, EdgeData)> {
        let mut moved = vec![];
        let mut bad = too_close(&self.w.net, laid);
        for (&e, l) in laid {
            let net = &self.w.net;
            if !bad.iter().any(|p| (p.0 == e || p.1 == e) && !before.contains(p)) {
                continue;
            }
            let Some(mut d) = net.edge_data(e) else { continue };
            let (line, len, now) = (net.edge_line(e), net.edge_len[e as usize], net.edge_ramps(e));
            let own = [now.per_level.round() as u16];
            let lengths = if l.lengths.is_empty() { &own[..] } else { &l.lengths[..] };
            let mut tries = heights::tries(line.from, &line.ramps, len, now, lengths.iter().map(|&m| Ramps::of(m, d.kind)), &l.old);
            tries.extend(l.starts.iter().map(|(m, ramps)| (Ramps::of(*m, d.kind), ramps.clone())));
            let room = Room { was: l.was.as_deref(), keeps: l.level, ..room_on(net, e, &line, &l.old, before) };
            let Some((ramps, r)) = heights::moved_clear(line.from, &line.ramps, len, tries, &room) else { continue };
            if ramps == d.ramps {
                continue;
            }
            d.ramps = ramps;
            if r.per_level != now.per_level {
                d.ramp = stored_ramp(r.per_level.round() as u16, d.kind);
            }
            if let Ok(inv) = self.w.sketch(Op::Edge { id: e, data: Some(d.clone()) }, false) {
                undo.push(inv);
                moved.push((e, d));
                bad = too_close(&self.w.net, laid);
            }
        }
        moved
    }
}

/// Where alignment `f`, at each requested level, crosses other track within `LEVEL_H` of that level
/// (flat, fractional or on a ramp, T-5118), as spans of no length; none within `SHARED_NODE_CLEAR`
/// of its ends, where it meets the track it leaves, or at that junction's own crossing (`junctions_own`).
/// `on`: the pieces it meets at each end.
pub(super) fn flat_spans<const N: usize>(net: &Network, f: &geom::Fit, levels: [Lv; N], on: [&[u32]; 2], overlaps: bool) -> [Vec<[f64; 2]>; N] {
    let mut out = levels.map(|_| vec![]);
    for (e, s, t, overlap) in crossed(net, f, overlaps) {
        let v = net.edge_vert(e);
        if overlap {
            if CrossKind::at(&f.vert, s, v, t).is_some() { out[0].push([s, s]); }
            continue;
        }
        if s < SHARED_NODE_CLEAR || s > f.len - SHARED_NODE_CLEAR {
            continue;
        }
        let h = geom::height_at(&f.vert, s);
        let Some(i) = levels.iter().position(|l| (h - l.m()).abs() < 1e-6) else { continue };
        if (geom::height_at(v, t) - levels[i].m()).abs() >= LEVEL_H - 1e-6 {
            continue;
        }
        let kind = CrossKind::at(&f.vert, s, v, t);
        if !(0..2).any(|w| on[w].contains(&e) && kind.is_some_and(|k| crate::track::net::junctions_own(k, &f.pieces, w, s, net.edge_pieces(e)))) {
            out[i].push([s, s]);
        }
    }
    for spans in &mut out {
        spans.sort_by(|a, b| a[0].total_cmp(&b[0]));
    }
    out
}

/// How far each way a crossing at (x, y) is padded, ground m (T-1708): with a station within
/// `STATION_ROOM_REACH`, half its platform and 10 m, so the bridge over the crossed track keeps a
/// level stretch for a station of the new track beside it; else 0.
fn station_room(net: &Network, x: f64, y: f64) -> f64 {
    let k = net.k_at(y);
    let reach = STATION_ROOM_REACH * k;
    let mut h: f64 = 0.0;
    let mut consider = |n: u32| {
        let m = n as usize;
        let p = net.platform_len(n);
        if p == 0 || !net.node_ok(n) || crate::track::frame::wrap_dx(net.node_x[m] - x).abs() > reach || (net.node_y[m] - y).abs() > reach {
            return;
        }
        if crate::track::frame::wrap_dx(net.node_x[m] - x).hypot(net.node_y[m] - y) <= reach {
            h = h.max(p as f64 / 2.0 + 10.0);
        }
    };
    if let Some(edges) = net.grid.in_box([x - reach, y - reach, x + reach, y + reach]) {
        for e in edges.into_iter().filter(|&e| net.edge_ok(e)) {
            let i = e as usize;
            net.stops_cut_on(e).chain([net.edge_a[i], net.edge_b[i]]).for_each(&mut consider);
        }
    } else {
        (0..net.node_count() as u32).for_each(consider);
    }
    h
}

/// A station this near a crossing makes the bridge over it room for one (T-1708), ground m.
const STATION_ROOM_REACH: f64 = 400.0;

/// T-1269: a new node the bridge leaves up, at the level its track reaches.
pub(super) fn lift_end(ops: &mut [Op], r: &mut Resolved, level: Lv) {
    if r.level != level {
        r.level = level;
        set_node_level(ops, r.node, level);
    }
}

/// The level of the node `node` that `ops` create.
pub(super) fn set_node_level(ops: &mut [Op], node: u32, level: Lv) {
    for op in ops {
        if let Op::Node { id, data: Some(d) } = op {
            if *id == node {
                d.level = level;
            }
        }
    }
}

/// T-3027, T-6484: the ramp lengths per level a tool tries, m: the target's (up to the kind's top
/// speed, at least `ramp_aim`), then 200 m, `ramp_aim`, and `ramp_floor` where shorter.
pub(super) fn ramp_tries(kmh: f64, kind: TrackKind) -> Vec<u16> {
    let aim = kind.spec().ramp_aim;
    let floor = kind.spec().ramp_floor;
    let want = ramp_for(kmh.min(kind.spec().v_cap_kmh), aim);
    let mut out = vec![want];
    for l in [RAMP_PER_LEVEL as u16, aim as u16, floor as u16] {
        if l < *out.last().unwrap() {
            out.push(l);
        }
    }
    out
}

/// T-3027: what a drawn piece stores for ramps of `m` per level: 0 for 200 m on track capped at 160 km/h or less,
/// where old track's 200 m ramps (no limit) and new ones (160 km/h) run alike under the track's
/// cap, so a save with none of the other kinds is as it was.
pub(super) fn stored_ramp(m: u16, kind: TrackKind) -> u16 {
    if m == RAMP_PER_LEVEL as u16 && kind.v_cap() <= TrackKind::Regular.v_cap() { 0 } else { m }
}

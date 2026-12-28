//! Drawing beside track (T-1685): a route laid parallel to existing track at `beside_gap`, its
//! corners concentric with the track's (`express_verts`).

use super::*;

/// Pieces walked from the start's piece, all told, finding the run holding both pieces.
const BESIDE_WALK: usize = 400;

/// Centre-to-centre gap between two side-by-side groups of track laid together, ground m:
/// Track spacing between their nearest tracks plus each group's outer track offset.
pub(super) fn pair_gap(pitch: f64, near_outer: f64, new_outer: f64) -> f64 {
    pitch + near_outer + new_outer
}

/// Result of `beside_ends`: a line beside the run, a line that folds across the run on the inside
/// of a curve tighter than the spacing, or no beside line.
pub(super) enum BesideEnds {
    Line(Vec<f64>, Vec<f64>, bool, Vec<u32>, Vec<u32>),
    Folds,
    None,
}

impl TrackApi {
    /// `route_op`'s ends and PIs for a route beside the run of track holding both the start's piece
    /// (`beside_from`) and `eb` (or through `eb` alone when they don't connect), whether its start is on that run's
    /// line already, and the run's pieces.
    /// That line is `spacing` (`beside_gap`) from the track, its corners concentric with the track's, on the start's
    /// side (T-1895: never across the track), or the pointer's where the start is on the track. A start on the line
    /// (within half the spacing of it) runs along it to the end, an open-ground start moving onto it level with itself
    /// (T-5437). Any other start comes in (T-1721): its route turns onto the line somewhere from where it has run along
    /// the track the start's distance from it (at most half the way to the end). The end moves onto the line.
    /// Distances and sides are taken from the track as fitted, curves and all, and the line is cut
    /// where the start and end are, inside a curve too. Returns `BesideEnds::Line` with the run's pieces along the
    /// stretch the route is beside, `BesideEnds::Folds` when the offset line itself crosses the run (on the inside of
    /// a curve tighter than the spacing), or `BesideEnds::None` when there is no beside line (e.g. an end is on track
    /// or no turn-in place clears the run).
    pub(super) fn beside_ends(&self, ends: &[f64], eb: u32, spacing: f64, tracks: u8) -> BesideEnds {
        let net = &self.w.net;
        let at = |k: usize| -> Option<(f64, f64, bool)> {
            let c = &ends[5 * k..5 * k + 5];
            match c[0] as i32 {
                0 => Some((c[2], c[3], false)),
                1 if net.node_ok(c[1] as u32) => Some(self.node_end_at(c[1] as u32, k)).map(|(x, y)| (x, y, true)),
                _ => None,
            }
        };
        let (Some(a), Some(b)) = (at(0), at(1)) else {
            return BesideEnds::None;
        };
        let scaled = net.frame().scaled();
        let from = self.beside_from.unwrap_or(eb);
        let side_in = self.start_side_on(from, ends);
        let Some((mut v, run)) = self.beside_run(from, eb, side_in, scaled).or_else(|| self.beside_run(eb, eb, 0.0, scaled)) else {
            return BesideEnds::None;
        };
        let mut f = geom::fit_shape(&v, scaled, R_CAP);
        if f.pieces.is_empty() {
            return BesideEnds::None;
        }
        // an end at a node of the run is on it, whichever of its rails it takes
        let onto = |p: (f64, f64, bool), c: &[f64]| {
            if !p.2 || !net.ports_at(c[1] as u32).ends().iter().any(|&q| run.contains(&(q >> 1))) {
                return p;
            }
            let (x, y, _) = geom::pos_at(&f.pieces, along(&f, p.0, p.1).0);
            (x, y, true)
        };
        let (a, b) = (onto(a, &ends[0..5]), onto(b, &ends[5..10]));
        let (mut pa, mut pb) =(along(&f, a.0, a.1), along(&f, b.0, b.1));
        if pb.0 < pa.0 {
            v.reverse();
            f = geom::fit_shape(&v, scaled, R_CAP);
            (pa, pb) = (along(&f, a.0, a.1), along(&f, b.0, b.1));
        }
        let k = kk(scaled, a.1);
        let gap = spacing * k;
        let da = pa.1.abs();
        let sign = |o: f64| if o >= 0.0 { 1.0 } else { -1.0 };
        // T-5437: the start's own side, so nothing the end does swings it across; only a start on the track has none
        let side = if a.2 && da <= gap / 2.0 { sign(pb.1) } else { sign(pa.1) };
        let level = Lv::of_levels(ends[9]);
        let line_at = |s: f64| line_at(&f, side, spacing, k, s);
        let exact = (da - gap).abs() < 0.05;
        // T-5437: an open-ground start `beside_start` placed for this route's `spacing` is not moved again: on this run's
        // line it runs along it, beside another run (past a junction) it comes in like any start off the line
        let pinned = !a.2 && self.beside_from.is_some();
        let on_line = if pinned { exact } else { (da - gap).abs() <= gap / 2.0 || !a.2 && da <= gap * 3.0 };
        let start_on = on_line && (a.2 || exact);
        // the line from chainage `from` to the end, its own ends, and whether any arcs were joined
        let line = |from: f64, join: bool| -> Option<(Vec<Pi>, (f64, f64), (f64, f64), bool)> {
            if pb.0 - from < 1.0 {
                return None;
            }
            let (sub, joined) = cut(&f, from, pb.0, level, scaled, join);
            let oa = if start_on { (a.0, a.1) } else { line_at(from) };
            let ob = line_at(pb.0);
            let (ex, _, _) = express_verts(&sub, 1, sub.len() - 2, scaled, side, spacing, MIN_RADIUS, Some((oa.0, oa.1, false)), Some((ob.0, ob.1, false)))?;
            Some((ex, oa, ob, joined))
        };
        let min_r = draw::route_min_radius(self.route_kind_of(tracks), tracks, self.route_pitch);
        // a start on the track meets it there, which is no crossing
        let crosses = |route: &[Pi]| route_crosses(route, &f.pieces, scaled, if da <= gap / 2.0 { gap } else { 0.0 });
        let find_stored = || -> Result<(Vec<Pi>, (f64, f64), (f64, f64)), BesideEnds> {
            if on_line {
                let Some((ex, oa, ob, _)) = line(pa.0, false) else {
                    return Err(BesideEnds::None);
                };
                if crosses(&ex) {
                    return Err(BesideEnds::Folds);
                }
                Ok((ex, oa, ob))
            } else {
                // T-1781: coming in, the turn onto the line where its auto radius is largest (to the
                // design radius, then the nearest), the line's corners still fitting and the way in
                // clear of the track; at the least the start's own distance along
                let near = pa.0 + (da / k).min((pb.0 - pa.0) / 2.0);
                let mut best: Option<(f64, (Vec<Pi>, (f64, f64), (f64, f64)))> = None;
                for t in 0..=TURN_IN_TRIES {
                    let l = near + (pb.0 - near) * 0.9 * t as f64 / TURN_IN_TRIES as f64;
                    let Some((ex, oa, ob, _)) = line(l, false) else { continue };
                    // the route's own fit sizes the turn, the line's corners keeping their radii
                    let mut route = vec![Pi::new(a.0, a.1, 0.0, level)];
                    route.extend(ex.iter().map(|p| Pi { level, ..*p }));
                    route[1].radius = 0.0;
                    let g = geom::fit_capped(&route, scaled, self.route_cap);
                    if (!g.issues.is_empty() || !g.clamped.is_empty()) && t > 0 || crosses(&route) {
                        continue;
                    }
                    let r = g.radius[1];
                    if best.as_ref().map_or(true, |b| r > b.0 + 1.0) {
                        best = Some((r, (ex, oa, ob)));
                    }
                }
                match best {
                    Some((_, c)) => Ok(c),
                    None => {
                        // Check whether the offset line itself folds across the run; skip = 0 because
                        // `c.0` starts on the offset line at `line_at(near)`, never on the track.
                        if line(near, false).is_some_and(|c| route_crosses(&c.0, &f.pieces, scaled, 0.0)) {
                            Err(BesideEnds::Folds)
                        } else {
                            Err(BesideEnds::None)
                        }
                    }
                }
            }
        };
        let (ex, oa, ob) = if on_line {
            match line(pa.0, true) {
                Some((ex, oa, ob, false)) => {
                    if crosses(&ex) {
                        return BesideEnds::Folds;
                    }
                    (ex, oa, ob)
                }
                Some((ex, oa, ob, true)) if !crosses(&ex) && geom::fit_min(&ex, scaled, R_CAP, min_r).issues.is_empty() => (ex, oa, ob),
                _ => match find_stored() {
                    Ok(c) => c,
                    Err(e) => return e,
                },
            }
        } else {
            let near = pa.0 + (da / k).min((pb.0 - pa.0) / 2.0);
            let joined = cut(&f, near, pb.0, level, scaled, true).1.then(|| {
                let mut best: Option<(f64, usize, (Vec<Pi>, (f64, f64), (f64, f64)))> = None;
                for t in 0..=TURN_IN_TRIES {
                    let l = near + (pb.0 - near) * 0.9 * t as f64 / TURN_IN_TRIES as f64;
                    let Some((ex, oa, ob, _)) = line(l, true) else { continue };
                    let mut route = vec![Pi::new(a.0, a.1, 0.0, level)];
                    route.extend(ex.iter().map(|p| Pi { level, ..*p }));
                    route[1].radius = 0.0;
                    let g = geom::fit_min(&route, scaled, self.route_cap, min_r);
                    if !g.issues.is_empty() || !g.clamped.is_empty() || crosses(&route) {
                        continue;
                    }
                    let r = g.radius[1];
                    if best.as_ref().map_or(true, |b| r > b.0 + 1.0) {
                        best = Some((r, t, (ex, oa, ob)));
                    }
                }
                let (r_join, t_join, c_join) = best?;
                if t_join > 0 {
                    // A later turn-in with a smaller radius must not beat the stored look's nearest one.
                    if let Some((ex0, _, _, _)) = line(near, false) {
                        let mut route0 = vec![Pi::new(a.0, a.1, 0.0, level)];
                        route0.extend(ex0.iter().map(|p| Pi { level, ..*p }));
                        route0[1].radius = 0.0;
                        if !crosses(&route0) && geom::fit_capped(&route0, scaled, self.route_cap).radius[1] > r_join {
                            return None;
                        }
                    }
                }
                Some(c_join)
            }).flatten();
            match joined.ok_or(()).or_else(|()| find_stored()) {
                Ok(c) => c,
                Err(e) => return e,
            }
        };
        let mut e = ends.to_vec();
        if e[0] as i32 == 0 && on_line {
            (e[2], e[3]) = oa;
        }
        if e[5] as i32 == 0 {
            (e[7], e[8]) = ob;
        }
        // coming in, the line's first point is a corner of the route (auto radius)
        let lo = if on_line { 1 } else { 0 };
        // at the end's level throughout: the track's own ramps are not copied (T-1722), the route
        // ramps over what it crosses by itself
        let pis = ex[lo..ex.len() - 1].iter().flat_map(|p| [p.x, p.y, p.radius, ends[9]]).collect();
        // T-3949: the run's pieces along the stretch the route is beside, which it shares a bundle with
        let at = |n: u32| geom::project(&f.pieces, net.node_x[n as usize], net.node_y[n as usize]).0;
        let along = run.iter().copied().filter(|&p| {
            let (sa, sb) = (at(net.edge_a[p as usize]), at(net.edge_b[p as usize]));
            sa.max(sb) > pa.0 && sa.min(sb) < pb.0
        }).collect();
        BesideEnds::Line(e, pis, on_line, run, along)
    }

    /// T-5437: `route_op` with a start placed beside track (`set_route_beside`'s `from_edge`) moved onto the line there
    /// first, so every way the route is then laid starts from that one spot, the gap being that of the stretch to the
    /// end. `beside_from` stays set while `route_op` runs only if it placed one, for `beside_ends` to keep it there.
    pub(super) fn route_op_placed(&mut self, ends: &[f64], pis: &[f64], tracks: u8, flying: bool) -> Result<(Op, Vec<Pi>, Vec<u32>, Vec<u32>), Issue> {
        let to = self.route_beside.filter(|_| pis.is_empty());
        let placed = self.beside_from.and_then(|from| {
            let side = self.start_side_on(from, ends);
            let to = to.filter(|&eb| self.beside_pieces(from, eb, side).is_some()).unwrap_or(from);
            self.beside_start(ends, from, to, side, self.beside_gap(from, to, side, tracks))
        });
        self.beside_from = self.beside_from.filter(|_| placed.is_some());
        let r = self.route_op(placed.as_deref().unwrap_or(ends), pis, tracks, flying);
        self.beside_from = None;
        r
    }

    /// T-5437: `ends` with its start on open ground moved onto the line beside the run of track holding both `from`
    /// and `to` (or through `from` alone when they don't connect), `spacing` m out (`beside_gap`'s), level with where
    /// it was and on its side. None if the start is not on open ground or there is no such run.
    pub(super) fn beside_start(&self, ends: &[f64], from: u32, to: u32, side_in: f64, spacing: f64) -> Option<Vec<f64>> {
        if ends.len() < 10 || ends[0] as i32 != 0 {
            return None;
        }
        let scaled = self.w.net.frame().scaled();
        let (v, _) = self.beside_run(from, to, side_in, scaled).or_else(|| self.beside_run(from, from, 0.0, scaled))?;
        let f = geom::fit_shape(&v, scaled, R_CAP);
        if f.pieces.is_empty() {
            return None;
        }
        let (s, o) = along(&f, ends[2], ends[3]);
        let k = kk(scaled, ends[3]);
        let side = if o >= 0.0 { 1.0 } else { -1.0 };
        let mut e = ends.to_vec();
        (e[2], e[3]) = line_at(&f, side, spacing, k, s);
        Some(e)
    }

    /// Where a stroke's end `k` (0 its start) at node `n` lies: on the rail picked there, else on the line of the one piece
    /// there, else at the node.
    fn node_end_at(&self, n: u32, k: usize) -> (f64, f64) {
        let net = &self.w.net;
        let ports = net.ports_at(n);
        let ends = ports.ends();
        if let Some((c, pk)) = self.pick_at[k].and_then(|pk| Some((*ends.iter().find(|&&c| c >> 1 == pk.piece)?, pk))) {
            if net.edge_recs[pk.piece as usize].slot_of(pk.key).is_some() {
                let (x, y, _) = net.track_pos_at(pk.piece, pk.key, net.port_s(n, c));
                return (x, y);
            }
        }
        match ends {
            &[c] if net.end_node(c >> 1, c & 1) == n => net.line_end(c >> 1, (c & 1) as usize),
            _ => (net.node_x[n as usize], net.node_y[n as usize]),
        }
    }

    /// The run of track holding both `ea` and `eb`, through plain joints and stations (or joined across branch nodes
    /// between them when they lie on different runs), as one vertex list on `ea`'s line and its parallels past it, with
    /// every curve's radius as fitted (so a cut leg keeps its curves' size), and its pieces. None if `eb` is unreachable
    /// from `ea`.
    pub(super) fn beside_run(&self, ea: u32, eb: u32, side: f64, scaled: bool) -> Option<(Vec<Corner>, Vec<u32>)> {
        let net = &self.w.net;
        let run = self.beside_pieces(ea, eb, side)?;
        let mut v: Vec<Corner> = vec![];
        for (&(e, rev), aside) in run.iter().zip(self.run_asides(&run, ea)) {
            let mut s = net.edge_vertices(e);
            if rev {
                s.reverse();
            }
            let r = geom::fit_shape(&s, scaled, R_CAP).radius;
            let (mut s, r) = line_beside(net, s, r, -aside);
            for i in 1..s.len() - 1 {
                if r[i] > 0.0 {
                    s[i].radius = quant(r[i]);
                }
            }
            if !v.is_empty() {
                s.remove(0);
            }
            v.extend(s);
        }
        Some((v, run.iter().map(|r| r.0).collect()))
    }

    /// How far from the run of track holding `ea` and `eb` (or through `eb` when they don't connect)
    /// a route of `tracks` is drawn beside it, m: `route_pitch` from the outermost track on `side` (`start_side_on`'s)
    /// of the pieces from `ea` to `eb`.
    pub(super) fn beside_gap(&self, ea: u32, eb: u32, side: f64, tracks: u8) -> f64 {
        // `side` is by `ea`'s direction, which says nothing about a run not holding `ea`
        let run = self.beside_pieces(ea, eb, side).map(|r| (r, ea, side)).or_else(|| Some((self.beside_pieces(eb, eb, 0.0)?, eb, 0.0)));
        let near_outer = run.map_or(0.0, |(r, on, side)| self.run_outer(&r, on, eb, side));
        let new_outer = outer_offset_at(tracks as usize, self.route_pitch);
        pair_gap(self.route_pitch, near_outer, new_outer)
    }

    /// Start's side of piece `ea` (+1 left of a->b, -1 right, 0 if undetermined), falling back to the end point when
    /// the start lies on `ea` itself.
    pub(super) fn start_side_on(&self, ea: u32, ends: &[f64]) -> f64 {
        let net = &self.w.net;
        if ends.len() < 5 || !net.edge_ok(ea) {
            return 0.0;
        }
        let pcs = net.edge_pieces(ea);
        if pcs.is_empty() {
            return 0.0;
        }
        let side_of = |x: f64, y: f64| {
            let (s, _) = geom::project(pcs, x, y);
            let (px, py, th) = geom::pos_at(pcs, s);
            let o = th.cos() * (y - py) - th.sin() * (x - px);
            if o > 1e-6 { 1.0 } else if o < -1e-6 { -1.0 } else { 0.0 }
        };
        let s = match ends[0] as i32 {
            0 => side_of(ends[2], ends[3]),
            1 if net.node_ok(ends[1] as u32) && !net.ports_at(ends[1] as u32).ends().iter().any(|&c| c >> 1 == ea) => {
                let (x, y) = self.node_end_at(ends[1] as u32, 0);
                side_of(x, y)
            }
            _ => 0.0,
        };
        if s != 0.0 || ends.len() < 10 || ends[5] as i32 != 0 {
            s
        } else {
            side_of(ends[7], ends[8])
        }
    }

    /// How far left of `on`'s line, carried along `run`, the line of each of its pieces runs, m looking along the run.
    fn run_asides(&self, run: &[(u32, bool)], on: u32) -> Vec<f64> {
        let asides = self.w.net.line_asides(run.iter().map(|&(e, rev)| (e, !rev)));
        let base = run.iter().position(|r| r.0 == on).map_or(0.0, |i| asides[i]);
        asides.into_iter().map(|a| a - base).collect()
    }

    /// How far the outermost track of `run`'s pieces from `on` to `to` lies from the line `beside_run` gives it, `on`'s,
    /// m: on `side` of `on` (+1 left a->b), or either side where 0.
    fn run_outer(&self, run: &[(u32, bool)], on: u32, to: u32, side: f64) -> f64 {
        let at = |e: u32| run.iter().position(|r| r.0 == e);
        let i = at(on).unwrap_or(0);
        let j = at(to).unwrap_or(i);
        let side = if run.get(i).is_some_and(|r| r.1) { -side } else { side };
        let asides = self.run_asides(run, on);
        (i.min(j)..=i.max(j)).fold(0.0, |out, k| {
            let ((e, rev), aside) = (run[k], asides[k]);
            let recs = &self.w.net.edge_recs[e as usize];
            (0..recs.n() as usize)
                .map(|s| recs.slot_off_m(s).on_copy(!rev).own_line_m() + aside)
                .map(|v| if side == 0.0 { v.abs() } else { v * side })
                .fold(out, f64::max)
        })
    }

    /// The pieces of the run holding both `ea` and `eb`: `run_through(ea)` when it holds `eb`, else the fewest-piece
    /// train path joining `ea` to `eb` across branch nodes (preferring more tracks, then the leg toward `side` — left
    /// of `ea`'s a->b when positive — so parallel legs keep the line on the outer side, at most `BESIDE_WALK` pieces
    /// visited), extended outward at both ends through plain joints. None if `eb` is unreachable from `ea`.
    fn beside_pieces(&self, ea: u32, eb: u32, side: f64) -> Option<Vec<(u32, bool)>> {
        let net = &self.w.net;
        if !net.edge_ok(ea) || !net.edge_ok(eb) {
            return None;
        }
        let run = self.run_through(ea);
        if run.iter().any(|r| r.0 == eb) {
            return Some(run);
        }
        // Each queue item is ((piece, rev), start's side left-of-travel, parent index).
        let mut queue: Vec<((u32, bool), f64, Option<usize>)> = vec![((ea, false), side, None), ((ea, true), -side, None)];
        let mut seen = std::collections::HashSet::from([ea]);
        let mut head = 0;
        let mut found = None;
        while head < queue.len() && found.is_none() && seen.len() < BESIDE_WALK {
            let cur = head;
            head += 1;
            let ((e, rev), travel_left, _) = queue[cur];
            let w = if rev { 0 } else { 1 };
            let node = net.end_node(e, w);
            let p = &net.node_ports[node as usize];
            let Some(j) = p.find(e, w) else { continue };
            let mut next: Vec<usize> = (0..p.n as usize).filter(|&q| p.side[q] != p.side[j]).collect();
            // More tracks first, then rank toward the start's side (side 1 leaves along +node_heading where rank grows left).
            let want_high = (travel_left > 0.0) == (p.side[j] == 0);
            next.sort_by(|&a, &b| {
                net.edge_recs[(p.end[b] >> 1) as usize]
                    .n()
                    .cmp(&net.edge_recs[(p.end[a] >> 1) as usize].n())
                    .then_with(|| {
                        if travel_left == 0.0 {
                            std::cmp::Ordering::Equal
                        } else if want_high {
                            p.rank[b].cmp(&p.rank[a])
                        } else {
                            p.rank[a].cmp(&p.rank[b])
                        }
                    })
            });
            for q in next {
                let c = p.end[q];
                let oe = c >> 1;
                if !net.edge_ok(oe) || !seen.insert(oe) {
                    continue;
                }
                queue.push(((oe, c & 1 == 1), travel_left, Some(cur)));
                if oe == eb {
                    found = Some(queue.len() - 1);
                    break;
                }
                if seen.len() >= BESIDE_WALK {
                    break;
                }
            }
        }
        let mut idx = found?;
        let mut chain = vec![];
        loop {
            chain.push(queue[idx].0);
            match queue[idx].2 {
                Some(p) => idx = p,
                None => break,
            }
        }
        chain.reverse();
        self.extend_plain(&mut chain);
        Some(chain)
    }

    /// Extend `run` outward at both ends through plain joints and stations (at most `BESIDE_WALK` pieces).
    fn extend_plain(&self, run: &mut Vec<(u32, bool)>) {
        let net = &self.w.net;
        for back in [false, true] {
            while run.len() < BESIDE_WALK {
                let (from, rev) = if back { run[0] } else { *run.last().unwrap() };
                let w = u32::from(back == rev);
                let node = net.end_node(from, w);
                let p = &net.node_ports[node as usize];
                if net.port_count(node) != 2 || p.side[0] == p.side[1] {
                    break;
                }
                let Some(&c) = p.ends().iter().find(|&&c| c >> 1 != from) else { break };
                let e = c >> 1;
                if run.iter().any(|r| r.0 == e) {
                    break;
                }
                if back {
                    run.insert(0, (e, c & 1 == 0));
                } else {
                    run.push((e, c & 1 == 1));
                }
            }
        }
    }

    /// The run of track through piece `ea`, through plain joints and stations (at most `BESIDE_WALK` pieces): its pieces in
    /// order, and whether each runs b to a.
    fn run_through(&self, ea: u32) -> Vec<(u32, bool)> {
        let mut run = vec![(ea, false)];
        self.extend_plain(&mut run);
        run
    }
}

/// Turn-in points tried along the track coming in to the line beside it (T-1781).
const TURN_IN_TRIES: usize = 16;
/// A curve cut shorter than this at an end of the line is left out, m.
const MIN_CUT_ARC: f64 = 0.5;
/// Max lateral drift (ground m) allowed when joining consecutive arcs of one curve in `cut`.
const JOIN_ARC_TOL: f64 = 0.02;
/// Max relative plane-radius difference allowed between a joined circle and each stored arc.
const JOIN_RADIUS_REL: f64 = 0.01;
/// Max heading drift (rad) from intervening short arcs (`< MIN_CUT_ARC`) before rejecting a join.
const JOIN_KINK_RAD: f64 = 1e-4;

/// The line's point at chainage `s` along alignment `f`, `spacing` to `side` of it (`k` plane units per ground
/// m): the one rule placing a start, an end and every point between. `spacing` is the stretch's (`beside_gap`), so an
/// end dragged past a wider part moves the whole line out, its start too, on the same side.
fn line_at(f: &geom::Fit, side: f64, spacing: f64, k: f64, s: f64) -> (f64, f64) {
    let (x, y, th) = geom::pos_at(&f.pieces, s);
    let o = side * spacing * k;
    (quant(x - th.sin() * o), quant(y + th.cos() * o))
}

/// Chainage along alignment `f` of the point (x, y), and its offset from it (plane units, left positive).
fn along(f: &geom::Fit, x: f64, y: f64) -> (f64, f64) {
    let (s, d) = geom::project(&f.pieces, x, y);
    let (px, py, th) = geom::pos_at(&f.pieces, s);
    (s, if th.cos() * (y - py) - th.sin() * (x - px) >= 0.0 { d } else { -d })
}

struct CutSlice<'a> {
    p: &'a geom::Piece,
    a: f64,
    b: f64,
    da: f64,
    db: f64,
}

/// Fit one circular arc in the plane to `group` (first and last are eligible arcs `>= MIN_CUT_ARC`
/// of the same sign), returning `((cx, cy), r_plane, delta, single_pi)` when every eligible arc's
/// plane radius matches within `JOIN_RADIUS_REL`, intervening short arcs do not bend the heading
/// past `JOIN_KINK_RAD`, and every slice in `group` stays within `JOIN_ARC_TOL` ground m of that
/// circle all along.
fn joined_circle(group: &[CutSlice<'_>], scaled: bool) -> Option<((f64, f64), f64, f64, Option<(f64, f64)>)> {
    let is_arc = |s: &CutSlice<'_>| s.p.k != 0.0 && s.b - s.a >= MIN_CUT_ARC;
    let sign = group[0].p.k.signum();
    let delta: f64 = group.iter().filter(|s| is_arc(s)).map(|s| (s.db - s.da) * s.p.k).sum();
    let turn = delta.abs();
    if turn < 1e-12 || delta * sign <= 0.0 {
        return None;
    }
    let (x0, y0, th0) = group[0].p.at_plane(group[0].da);
    let last = group.last().unwrap();
    let (x1, y1, th1) = last.p.at_plane(last.db);
    let kink = ((th1 - (th0 + delta)) + PI).rem_euclid(2.0 * PI) - PI;
    if kink.abs() > JOIN_KINK_RAD {
        return None;
    }
    let mut single_pi = None;
    let chord_circle = || -> Option<((f64, f64), f64)> {
        let sin_half = (turn / 2.0).sin();
        if sin_half.abs() < 1e-12 {
            return None;
        }
        let r = (x1 - x0).hypot(y1 - y0) / (2.0 * sin_half);
        Some(((x0 - sign * r * th0.sin(), y0 + sign * r * th0.cos()), r))
    };
    let ((cx, cy), r) = if turn <= PI / 2.0 + 1e-9 {
        let (u0x, u0y) = (th0.cos(), th0.sin());
        let (u1x, u1y) = (th1.cos(), th1.sin());
        let denom = u0x * u1y - u0y * u1x;
        if denom.abs() > 1e-12 {
            let (dx, dy) = (x1 - x0, y1 - y0);
            let t0 = (dx * u1y - dy * u1x) / denom;
            let t1 = (u0x * dy - u0y * dx) / denom;
            if t0 <= 0.0 || t1 <= 0.0 {
                return None;
            }
            let t_min = t0.min(t1);
            let r = t_min / (turn / 2.0).tan();
            let (px, py) = (x0 + t0 * u0x, y0 + t0 * u0y);
            single_pi = Some((px, py));
            ((px - t_min * u0x - sign * r * u0y, py - t_min * u0y + sign * r * u0x), r)
        } else {
            chord_circle()?
        }
    } else {
        chord_circle()?
    };
    let ok_pt = |x: f64, y: f64| ((x - cx).hypot(y - cy) - r).abs() <= JOIN_ARC_TOL * kk(scaled, y);
    for s in group {
        if is_arc(s) && (s.p.radius() - r).abs() > JOIN_RADIUS_REL * r {
            return None;
        }
        let (xa, ya, tha) = s.p.at_plane(s.da);
        let (xb, yb, _) = s.p.at_plane(s.db);
        let (xm, ym, _) = s.p.at_plane((s.da + s.db) / 2.0);
        if !ok_pt(xa, ya) || !ok_pt(xb, yb) || !ok_pt(xm, ym) {
            return None;
        }
        if s.p.k == 0.0 {
            let foot = ((cx - xa) * tha.cos() + (cy - ya) * tha.sin()).clamp(0.0, s.db - s.da);
            let (xf, yf, _) = s.p.at_plane(s.da + foot);
            if !ok_pt(xf, yf) {
                return None;
            }
        } else {
            let (c1x, c1y) = s.p.center();
            let (dx, dy) = (c1x - cx, c1y - cy);
            if dx.hypot(dy) > 1e-12 {
                let th_ext = (-dx).atan2(dy);
                let sg = s.p.k.signum();
                for th_e in [th_ext, th_ext + PI] {
                    let d_rel = ((th_e - tha) * sg).rem_euclid(2.0 * PI) / s.p.k.abs();
                    if d_rel > 0.0 && d_rel < s.db - s.da {
                        let (xe, ye, _) = s.p.at_plane(s.da + d_rel);
                        if !ok_pt(xe, ye) {
                            return None;
                        }
                    }
                }
            }
        }
    }
    Some(((cx, cy), r, delta, single_pi))
}

/// Alignment `f` from chainage `s0` to `s1` as corners at `level`: a point at each end, and for
/// each curve (or part of one) between, a corner where the tangents at that part's ends cross,
/// with the curve's radius set. Fitted, it is the same track, cut inside a curve if need be.
/// When `join` is true, consecutive arcs of the same plane circle are merged into one arc before
/// corners are made (split into equal sub-arcs of at most 90 degrees when a joined curve turns
/// past that); unjoined arcs keep their single stored corner. Returns `(verts, any_joined)`.
pub(super) fn cut(f: &geom::Fit, s0: f64, s1: f64, level: Lv, scaled: bool, join: bool) -> (Vec<Pi>, bool) {
    let pt = |s: f64| {
        let (x, y, _) = geom::pos_at(&f.pieces, s);
        Pi::new(quant(x), quant(y), 0.0, level)
    };
    let stored_corner = |p: &geom::Piece, a: f64, b: f64, da: f64, db: f64| {
        let (x, y, th) = p.at_plane(da);
        let t = p.radius() * ((db - da) * p.k.abs() / 2.0).tan();
        Pi::new(quant(x + t * th.cos()), quant(y + t * th.sin()), quant(p.radius() / p.scale_mid(a - p.s0, b - p.s0, scaled)), level)
    };
    let mut out = vec![pt(s0)];
    if !join {
        for p in &f.pieces {
            let (a, b) = (p.s0.max(s0), (p.s0 + p.len).min(s1));
            if p.k == 0.0 || b - a < MIN_CUT_ARC {
                continue;
            }
            out.push(stored_corner(p, a, b, p.plane_d(a - p.s0), p.plane_d(b - p.s0)));
        }
        out.push(pt(s1));
        return (out, false);
    }
    let slices: Vec<CutSlice<'_>> = f
        .pieces
        .iter()
        .filter_map(|p| {
            let (a, b) = (p.s0.max(s0), (p.s0 + p.len).min(s1));
            (b > a).then(|| CutSlice { p, a, b, da: p.plane_d(a - p.s0), db: p.plane_d(b - p.s0) })
        })
        .collect();
    let is_arc = |s: &CutSlice<'_>| s.p.k != 0.0 && s.b - s.a >= MIN_CUT_ARC;
    let mut joined = false;
    let mut i = 0;
    while i < slices.len() {
        if !is_arc(&slices[i]) {
            i += 1;
            continue;
        }
        let sign = slices[i].p.k.signum();
        let mut end = i;
        let mut best = None;
        for j in (i + 1)..slices.len() {
            if is_arc(&slices[j]) {
                if slices[j].p.k * sign > 0.0 {
                    if let Some(fit) = joined_circle(&slices[i..=j], scaled) {
                        end = j;
                        best = Some(fit);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        if let Some(((cx, cy), r, delta, single_pi)) = best {
            joined = true;
            let (_, _, th0) = slices[i].p.at_plane(slices[i].da);
            if let Some((px, py)) = single_pi {
                let y_mid = cy - sign * r * (th0 + delta / 2.0).cos();
                out.push(Pi::new(quant(px), quant(py), quant(r / kk(scaled, y_mid)), level));
            } else {
                let n = (delta.abs() / (PI / 2.0) - 1e-9).ceil().max(1.0) as usize;
                let step = delta / n as f64;
                let t = r * (step.abs() / 2.0).tan();
                for j in 0..n {
                    let ha = th0 + step * j as f64;
                    let hb = th0 + step * (j + 1) as f64;
                    let (ax, ay) = (cx + sign * r * ha.sin(), cy - sign * r * ha.cos());
                    let y_mid = cy - sign * r * ((ha + hb) / 2.0).cos();
                    out.push(Pi::new(quant(ax + t * ha.cos()), quant(ay + t * ha.sin()), quant(r / kk(scaled, y_mid)), level));
                }
            }
        } else {
            let s = &slices[i];
            out.push(stored_corner(s.p, s.a, s.b, s.da, s.db));
        }
        i = end + 1;
    }
    out.push(pt(s1));
    (out, joined)
}

/// Whether `route`, fitted, crosses the track `pieces` anywhere past `skip` along it.
pub(super) fn route_crosses(route: &[Pi], pieces: &[geom::Piece], scaled: bool, skip: f64) -> bool {
    let g = geom::fit_in(route, scaled);
    let mut hits = vec![];
    crate::track::cross::intersect_alignments(&g.pieces, pieces, false, &mut hits);
    hits.iter().any(|h| h.0 > skip)
}

//! Drawing beside track (T-1685): a route laid parallel to existing track at `BESIDE_SPACING`, its
//! corners concentric with the track's (`express_verts`).

use super::*;
use crate::track::net::{push_at, Push};

/// Pieces walked from the start's piece, all told, finding the run holding both pieces.
const BESIDE_WALK: usize = 400;
/// Centre line to centre line between track and a route drawn beside it, m (T-1685; T-1895), the least: wider pieces
/// keep `BESIDE_CLEAR_M` between their nearest tracks (`beside_gap`).
pub const BESIDE_SPACING: f64 = 12.0;
/// T-4776: between the nearest tracks of track and a route drawn beside it, m: `BESIDE_SPACING` between two doubles.
const BESIDE_CLEAR_M: f64 = 8.0;

impl TrackApi {
    /// `route_op`'s ends and PIs for a route beside the run of track holding both the start's piece
    /// (`beside_from`) and `eb` (or through `eb` alone when they don't connect), whether its start is on that run's
    /// line already, and the run's pieces.
    /// That line is `BESIDE_SPACING` from the track, its corners concentric with the track's, jogging out round
    /// station spreads (`beside_jogs`), on the start's side (T-1895: never across the track), or the pointer's where
    /// the start is on the track. A start on the line (within half the spacing of it) runs along it to the end, an
    /// open-ground start moving onto it level with itself (T-5437). Any other start comes in
    /// (T-1721): its route turns onto the line somewhere from where it has run along the track the
    /// start's distance from it (at most half the way to the end). The end moves onto the line.
    /// Distances and sides are taken from the track as fitted, curves and all, and the line is cut
    /// where the start and end are, inside a curve too. None if an end is on track, or every way
    /// onto the line would cross the track. Last, the run's pieces along the stretch the route is beside.
    /// T-4776: `spacing` is `beside_gap`'s.
    pub(super) fn beside_ends(&self, ends: &[f64], eb: u32, spacing: f64) -> Option<(Vec<f64>, Vec<f64>, bool, Vec<u32>, Vec<u32>)> {
        let net = &self.w.net;
        let at = |c: &[f64]| -> Option<(f64, f64, bool)> {
            match c[0] as i32 {
                0 => Some((c[2], c[3], false)),
                1 if net.node_ok(c[1] as u32) => Some((net.node_x[c[1] as usize], net.node_y[c[1] as usize], true)),
                _ => None,
            }
        };
        let (a, b) = (at(&ends[0..5])?, at(&ends[5..10])?);
        let scaled = net.frame().scaled();
        let from = self.beside_from.unwrap_or(eb);
        let side_in = self.start_side_on(from, ends);
        let (mut v, run) = self.beside_run(from, eb, side_in, scaled).or_else(|| self.beside_run(eb, eb, 0.0, scaled))?;
        let mut f = geom::fit_in(&v, scaled);
        if f.pieces.is_empty() {
            return None;
        }
        let (mut pa, mut pb) = (along(&f, a.0, a.1), along(&f, b.0, b.1));
        if pb.0 < pa.0 {
            v.reverse();
            f = geom::fit_in(&v, scaled);
            (pa, pb) = (along(&f, a.0, a.1), along(&f, b.0, b.1));
        }
        let k = kk(scaled, a.1);
        let gap = spacing * k;
        let da = pa.1.abs();
        let sign = |o: f64| if o >= 0.0 { 1.0 } else { -1.0 };
        // T-5437: the start's own side, so nothing the end does swings it across; only a start on the track has none
        let side = if a.2 && da <= gap / 2.0 { sign(pb.1) } else { sign(pa.1) };
        // `express_verts` takes the spacing as a multiple of the quad's
        let scale = side * spacing / QUAD_SPACING;
        let level = Lv::of_levels(ends[9]);
        let jogs = self.beside_jogs(&f, &run, side, k);
        let line_at = |s: f64| line_at(&f, &jogs, side, spacing, k, s);
        let exact = (da - line_off(&jogs, spacing, pa.0) * k).abs() < 0.05;
        // T-5437: an open-ground start `beside_start` placed is never moved: on this run's line it runs along it, beside
        // another run (past a junction) it comes in like any start off the line
        let pinned = !a.2 && self.beside_from.is_some();
        let on_line = if pinned { exact } else { (da - gap).abs() <= gap / 2.0 || !a.2 && da <= gap * 3.0 };
        let start_on = on_line && (a.2 || exact);
        let chain = |p: &Pi| along(&f, p.x, p.y).0;
        // the line from chainage `from` to the end, and its own ends
        let line = |from: f64| -> Option<(Vec<Pi>, (f64, f64), (f64, f64))> {
            if pb.0 - from < 1.0 {
                return None;
            }
            let sub = cut(&f, from, pb.0, level, scaled);
            let oa = if start_on { (a.0, a.1) } else { line_at(from) };
            let ob = line_at(pb.0);
            let (mut ex, _, _) = express_verts(&sub, 1, sub.len() - 2, scaled, scale, Some(oa), Some(ob))?;
            for j in &jogs {
                for (c, o, r) in jog_corners(j) {
                    if c > from + 1.0 && c < pb.0 - 1.0 {
                        let (x, y, th) = geom::pos_at(&f.pieces, c);
                        let o = side * (gap + o * k);
                        let at = (1..ex.len() - 1).find(|&i| chain(&ex[i]) > c).unwrap_or(ex.len() - 1);
                        ex.insert(at, Pi::new(quant(x - th.sin() * o), quant(y + th.cos() * o), quant(r), level));
                    }
                }
            }
            Some((ex, oa, ob))
        };
        // a start on the track meets it there, which is no crossing
        let crosses = |route: &[Pi]| route_crosses(route, &f.pieces, scaled, if da <= gap / 2.0 { gap } else { 0.0 });
        let (ex, oa, ob) = if on_line {
            let c = line(pa.0)?;
            if crosses(&c.0) {
                return None;
            }
            c
        } else {
            // T-1781: coming in, the turn onto the line where its auto radius is largest (to the
            // design radius, then the nearest), the line's corners still fitting and the way in
            // clear of the track; at the least the start's own distance along
            let near = pa.0 + (da / k).min((pb.0 - pa.0) / 2.0);
            let mut best: Option<(f64, (Vec<Pi>, (f64, f64), (f64, f64)))> = None;
            for t in 0..=TURN_IN_TRIES {
                let l = near + (pb.0 - near) * 0.9 * t as f64 / TURN_IN_TRIES as f64;
                let Some(c) = line(l) else { continue };
                // the route's own fit sizes the turn, the line's corners keeping their radii
                let mut route = vec![Pi::new(a.0, a.1, 0.0, level)];
                route.extend(c.0.iter().map(|p| Pi { level, ..*p }));
                route[1].radius = 0.0;
                let g = geom::fit_capped(&route, scaled, self.route_cap);
                if (!g.issues.is_empty() || !g.clamped.is_empty()) && t > 0 || crosses(&route) {
                    continue;
                }
                let r = g.radius[1];
                if best.as_ref().map_or(true, |b| r > b.0 + 1.0) {
                    best = Some((r, c));
                }
            }
            best?.1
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
        Some((e, pis, on_line, run, along))
    }

    /// T-5437: `route_op` with a start placed beside track (`set_route_beside`'s `from_edge`) moved onto the line there
    /// first, so every way the route is then laid starts from that one spot. `beside_from` stays set while `route_op`
    /// runs only if it placed one, for `beside_ends` to keep it there.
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
        let (v, run) = self.beside_run(from, to, side_in, scaled).or_else(|| self.beside_run(from, from, 0.0, scaled))?;
        let f = geom::fit_in(&v, scaled);
        if f.pieces.is_empty() {
            return None;
        }
        let (s, o) = along(&f, ends[2], ends[3]);
        let k = kk(scaled, ends[3]);
        let side = if o >= 0.0 { 1.0 } else { -1.0 };
        let jogs = self.beside_jogs(&f, &run, side, k);
        let mut e = ends.to_vec();
        (e[2], e[3]) = line_at(&f, &jogs, side, spacing, k, s);
        Some(e)
    }

    /// The run of track holding both `ea` and `eb`, through plain joints and stations (or joined across branch nodes
    /// between them when they lie on different runs), as one vertex list with every curve's radius as fitted (so a cut
    /// leg keeps its curves' size), and its pieces. None if `eb` is unreachable from `ea`.
    pub(super) fn beside_run(&self, ea: u32, eb: u32, side: f64, scaled: bool) -> Option<(Vec<Pi>, Vec<u32>)> {
        let net = &self.w.net;
        let run = self.beside_pieces(ea, eb, side)?;
        let mut v: Vec<Pi> = vec![];
        for &(e, rev) in &run {
            let mut d = self.editable(e)?;
            if rev {
                d.pis.reverse();
                std::mem::swap(&mut d.a, &mut d.b);
            }
            let mut s = vertices_of(net, &d, &[]);
            let f = geom::fit_in(&s, scaled);
            for i in 1..s.len() - 1 {
                if f.radius[i] > 0.0 {
                    s[i].radius = quant(f.radius[i]);
                }
            }
            if !v.is_empty() {
                s.remove(0);
            }
            v.extend(s);
        }
        Some((v, run.iter().map(|r| r.0).collect()))
    }

    /// T-4776, T-4865: how far from the run of track holding `ea` and `eb` (or through `eb` when they don't connect)
    /// a route of `tracks` is drawn beside it, m (at least `BESIDE_SPACING`, keeping `BESIDE_CLEAR_M` or `route_pitch`
    /// between their nearest tracks).
    pub(super) fn beside_gap(&self, ea: u32, eb: u32, side: f64, tracks: u8) -> f64 {
        let run = self.beside_pieces(ea, eb, side).or_else(|| self.beside_pieces(eb, eb, 0.0));
        let near_outer = run.map_or(0.0, |r| self.run_outer(&r.iter().map(|x| x.0).collect::<Vec<_>>()));
        let new_outer = outer_offset_at(tracks as usize, self.route_pitch);
        BESIDE_SPACING.max(BESIDE_CLEAR_M.max(self.route_pitch) + near_outer + new_outer)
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
            1 if net.node_ok(ends[1] as u32) => side_of(net.node_x[ends[1] as usize], net.node_y[ends[1] as usize]),
            _ => 0.0,
        };
        if s != 0.0 || ends.len() < 10 || ends[5] as i32 != 0 {
            s
        } else {
            side_of(ends[7], ends[8])
        }
    }

    /// The outermost track of pieces `run` from their centre lines, m.
    fn run_outer(&self, run: &[u32]) -> f64 {
        run.iter().map(|&e| self.w.net.edge_recs[e as usize].outer_off_m()).fold(0.0, f64::max)
    }

    /// T-5437: where station spreads push the run's tracks on the line's `side` out past the run's outer track (which
    /// `beside_gap` keeps clear), as S-curves along the run fitted `f` (`push_at`'s shape: chainage and depth both ground
    /// m, as the spread's own, `k` plane units per ground m there), for the line to jog out by as much. Only where the run
    /// is straight over the whole jog, whose corners are then the S-curves' own (`jog_corners`).
    fn beside_jogs(&self, f: &geom::Fit, run: &[u32], side: f64, k: f64) -> Vec<Push> {
        let net = &self.w.net;
        let outer = self.run_outer(run);
        let spreads = net.spread_all();
        let mut out = vec![];
        for (_, p) in spreads.pushes.iter().filter(|(_, p)| run.contains(&p.piece)) {
            let (len, pieces) = (net.edge_len[p.piece as usize], net.edge_pieces(p.piece));
            let at = |s: f64| {
                let (x, y, _) = geom::pos_at(pieces, s.clamp(0.0, len));
                along(f, x, y).0
            };
            let (x, y, _) = net.track_pos_at(p.piece, p.key, ((p.s[0] + p.s[1]) / 2.0).clamp(0.0, len));
            let d = side * along(f, x, y).1 / k - outer;
            if d < 0.01 {
                continue;
            }
            let mut s = [at(p.s[0] - p.l[0]), at(p.s[0]), at(p.s[1]), at(p.s[1] + p.l[1])];
            if s[0] > s[3] {
                s.reverse();
            }
            if f.pieces.iter().any(|q| q.k != 0.0 && q.s0 < s[3] && q.s0 + q.len > s[0]) {
                continue;
            }
            out.push(Push { piece: p.piece, key: p.key, s: [s[1], s[2]], d, l: [s[1] - s[0], s[3] - s[2]], v: [0.0; 2] });
        }
        // the outermost of a station's moved tracks makes its jog, which the others' lie inside
        out.sort_by(|a, b| b.d.total_cmp(&a.d));
        let mut kept: Vec<Push> = vec![];
        for j in out {
            if !kept.iter().any(|q| q.s[0] - q.l[0] < j.s[1] + j.l[1] && j.s[0] - j.l[0] < q.s[1] + q.l[1]) {
                kept.push(j);
            }
        }
        kept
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
                let node = net.end_node(from, if back == rev { 1 } else { 0 });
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

/// T-5437: how far out the line beside track is at chainage `s`, ground m: the `spacing`, and any station's jog there.
fn line_off(jogs: &[Push], spacing: f64, s: f64) -> f64 {
    spacing + jogs.iter().map(|j| push_at(j, s, f64::INFINITY)).fold(0.0, f64::max)
}

/// T-5437: the line's point at chainage `s` along alignment `f`, `line_off` to `side` of it (`k` plane units per ground
/// m): the one rule placing a start, an end and every point between, so a start put on the line stays there however
/// the end moves.
fn line_at(f: &geom::Fit, jogs: &[Push], side: f64, spacing: f64, k: f64, s: f64) -> (f64, f64) {
    let (x, y, th) = geom::pos_at(&f.pieces, s);
    let o = side * line_off(jogs, spacing, s) * k;
    (quant(x - th.sin() * o), quant(y + th.cos() * o))
}

/// Chainage along alignment `f` of the point (x, y), and its offset from it (plane units, left positive).
fn along(f: &geom::Fit, x: f64, y: f64) -> (f64, f64) {
    let (s, d) = geom::project(&f.pieces, x, y);
    let (px, py, th) = geom::pos_at(&f.pieces, s);
    (s, if th.cos() * (y - py) - th.sin() * (x - px) >= 0.0 { d } else { -d })
}

/// T-5437: the corners of jog `j` (`beside_jogs`): for each S-curve (two arcs, `push_at`'s), where its tangents cross,
/// as (chainage, how far out, radius), ground m.
fn jog_corners(j: &Push) -> Vec<(f64, f64, f64)> {
    let m = j.d.abs();
    let mut out = vec![];
    for (i, l) in j.l.into_iter().enumerate() {
        if l <= 0.0 {
            continue;
        }
        let r = (l * l + m * m) / (4.0 * m);
        let t = r * ((l / (2.0 * r)).min(1.0).asin() / 2.0).tan();
        let (from, to) = if i == 0 { (j.s[0] - l, j.s[0]) } else { (j.s[1] + l, j.s[1]) };
        let dir = if i == 0 { 1.0 } else { -1.0 };
        let mut pair = [(from + dir * t, 0.0, r), (to - dir * t, m, r)];
        if i == 1 {
            pair.reverse();
        }
        out.extend(pair);
    }
    out
}

/// Alignment `f` from chainage `s0` to `s1` as corners at `level`: a point at each end, and for
/// each curve (or part of one) between, a corner where the tangents at that part's ends cross,
/// with the curve's radius set. Fitted, it is the same track, cut inside a curve if need be.
fn cut(f: &geom::Fit, s0: f64, s1: f64, level: Lv, scaled: bool) -> Vec<Pi> {
    let pt = |s: f64| {
        let (x, y, _) = geom::pos_at(&f.pieces, s);
        Pi::new(quant(x), quant(y), 0.0, level)
    };
    let mut out = vec![pt(s0)];
    for p in &f.pieces {
        let (a, b) = (p.s0.max(s0), (p.s0 + p.len).min(s1));
        if p.k == 0.0 || b - a < MIN_CUT_ARC {
            continue;
        }
        let (da, db) = (p.plane_d(a - p.s0), p.plane_d(b - p.s0));
        let (x, y, th) = p.at_plane(da);
        let t = p.radius() * ((db - da) * p.k.abs() / 2.0).tan();
        out.push(Pi::new(quant(x + t * th.cos()), quant(y + t * th.sin()), quant(p.radius() / p.scale_mid(a - p.s0, b - p.s0, scaled)), level));
    }
    out.push(pt(s1));
    out
}

/// Whether `route`, fitted, crosses the track `pieces` anywhere past `skip` along it.
pub(super) fn route_crosses(route: &[Pi], pieces: &[geom::Piece], scaled: bool, skip: f64) -> bool {
    let g = geom::fit_in(route, scaled);
    let mut hits = vec![];
    crate::track::cross::intersect_alignments(&g.pieces, pieces, false, &mut hits);
    hits.iter().any(|h| h.0 > skip)
}

//! Stroke cutting, street tram splitting, quad/express offsets, lead-ins, tangent arcs and preview sampling.

use super::*;
use crate::track::lateral::LineOff;
use crate::track::drawn::{offset_chainages, spaced};
use crate::track::geom::render_chainages;

/// A radius the edit itself sets (`set(pi index, pi)`) that its legs have no room for is stored
/// as the widest that fits (T-1895), as the fit draws it. Any other set radius is kept as it is: a
/// most, narrowed by the fit while the legs are short and wide again once they have room (T-1898;
/// going back to auto capped it at 160 km/h).
pub(super) fn narrow_set_radii(net: &Network, d: &mut EdgeData, moved: &[(u32, f64, f64)], set: &dyn Fn(usize, &Corner) -> bool) {
    let f = net.fit_shape(&vertices_of(net, d, moved));
    for &j in &f.clamped {
        let p = &mut d.pis[j - 1];
        if set(j - 1, p) {
            p.radius = ((f.radius[j] / QUANT) * (1.0 - 1e-9)).floor() * QUANT;
        }
    }
}

/// T-4701: the design radius corners an edit lays or moves on track of `kind` are laid out for: the
/// drawing tool's target speed (`set_design_speed`) when the tool lays that kind of rail track, else
/// the kind's own top speed. A later fit caps an auto corner at `R_CAP`, so high-speed track edited
/// while the tool is on ordinary track would otherwise come back held to 160 km/h at its corners.
pub(crate) fn edit_cap(route_cap: f64, tool: TrackKind, kind: TrackKind) -> f64 {
    kind.lay_radius(if kind == tool || (kind.is_tram() && tool.is_tram()) { route_cap } else { design_radius(kind.spec().v_cap_kmh) })
}

/// T-1898: the auto corners of `d` at `(pi index, pre-edit radius)` in `made` (ones an edit placed
/// or moved) laid out for the design radius `cap`, as drawing lays its own (`design_radii`): wider
/// than `R_CAP` where they have room, set to it. A moved auto corner is never narrowed below its
/// pre-edit radius when `cap < R_CAP`; it still widens when `cap` asks for more.
pub(super) fn design_corners(net: &Network, d: &mut EdgeData, moved: &[(u32, f64, f64)], made: &[(usize, f64)], cap: f64) {
    // T-3121, T-8144: under 160 too, never under the piece's own smallest centre-line curve
    let cap = cap.max(min_centre_radius(d.kind.spec().min_radius, d.tracks.outer_off_m()));
    if cap == R_CAP || made.is_empty() {
        return;
    }
    let at: Vec<usize> = made
        .iter()
        .filter(|&&(_, floor)| cap > R_CAP || floor <= cap + 1e-6)
        .map(|&(k, _)| k + 1)
        .collect();
    if at.is_empty() {
        return;
    }
    let mut verts = vertices_of(net, d, moved);
    design_radii(&mut verts, &at, cap, net.frame().scaled());
    for &i in &at {
        d.pis[i - 1].radius = verts[i].radius;
    }
}

/// How many corners of piece `e`, fitted as `f`, turn off the joint at each of its ends, one curve after the other from the
/// shortest lead-in on. A kind with a corner radius of its own turns at its joints wherever they are, so an edit lays them again
/// (`fresh_leads`). A corner by a free end is the player's own.
pub(super) fn joint_corners(net: &Network, e: u32, f: &geom::Fit) -> [usize; 2] {
    let run = |pieces: &mut dyn Iterator<Item = (&geom::Piece, &u32)>| {
        let short = |p: &geom::Piece| p.k == 0.0 && p.len < MIN_LEAD + 0.1;
        let mut at: Vec<u32> = pieces.take_while(|(p, _)| p.k != 0.0 || short(p)).filter(|(p, _)| p.k != 0.0).map(|(_, &v)| v).collect();
        at.dedup();
        at.len()
    };
    let joint = |n: u32, corners: usize| if net.port_count(n) >= 2 { corners } else { 0 };
    let a = joint(net.edge_a[e as usize], run(&mut f.pieces.iter().zip(&f.piece_at_vertex)));
    let b = joint(net.edge_b[e as usize], run(&mut f.pieces.iter().zip(&f.piece_at_vertex).rev()));
    [a, b.min((f.radius.len() - 2).saturating_sub(a))]
}

/// Lead-ins of `cap` for an edited piece of `d` with the corners `v` between: one at each of `ends` (place, level, heading it
/// leaves on, which end of `d`) that `gets` one.
pub(super) fn fresh_leads(d: &EdgeData, ends: [((f64, f64), Lv, f64, u32); 2], v: &[Corner], gets: [bool; 2], scaled: bool, cap: f64) -> [Option<Corner>; 2] {
    let ends = ends.map(|(at, level, dir, w)| RailEnd::of_end(at, level, dir, d.shift[w as usize], w, scaled));
    let between: Vec<Pi> = v.iter().map(|p| p.at(Lv::GROUND)).collect();
    let [near_dir, far_dir] = [0, 1].map(|i| gets[i].then_some(ends[i].dirs[0]));
    let how = LeadHow { scaled, cap, full: true, street: None, between: R_CAP };
    end_leads([&|_| near_dir, &|_| far_dir], [0, 1].map(|i| Pi::new(ends[i].x, ends[i].y, 0.0, ends[i].level)), &between, &how).map(|l| l.map(|l| l.p.corner()))
}

/// Per vertex of a fitted alignment: x, y (the middle of its curve, or the vertex where it has
/// none), radius used (0 = no curve), speed limit km/h (`vertex_kmh`; `old` as `geom::limits`).
pub(super) fn vertex_rows<V: Vertex>(f: &geom::Fit, verts: &[V], out: &mut Vec<f64>, cap: f64, old: bool) {
    let ramps: Vec<(f64, f64, f64)> = geom::ramp_limits(&f.vert, old).collect();
    for (i, v) in verts.iter().enumerate() {
        let rad = f.radius.get(i).copied().unwrap_or(0.0);
        let (x, y) = if rad > 0.0 && !f.pieces.is_empty() { let (x, y, _) = geom::pos_at(&f.pieces, f.vert_s[i]); (x, y) } else { let c = v.corner(); (c.x, c.y) };
        out.extend([x, y, rad, vertex_kmh(f, i, cap, &ramps)]);
    }
}

/// The speed limit at the middle of vertex `i`'s curve in fit `f`, km/h, as trains run it: the
/// lowest of its curve, `cap` (m/s) and (T-4349) a ramp there (`ramps`: `geom::ramp_limits`). A
/// vertex with no curve, or (T-3883) one too slight to limit speed (`MIN_TURN`), has the cap.
pub(super) fn vertex_kmh(f: &geom::Fit, i: usize, cap: f64, ramps: &[(f64, f64, f64)]) -> f64 {
    let rad = f.radius.get(i).copied().unwrap_or(0.0);
    let slight = f.pieces.iter().zip(&f.piece_at_vertex).any(|(p, &at)| at as usize == i && p.k != 0.0 && p.turn() < MIN_TURN);
    let v = if rad > 0.0 && !slight { (A_LAT * rad).sqrt().min(cap) } else { cap };
    let s = f.vert_s.get(i).copied().unwrap_or(f64::NAN);
    ramps.iter().filter(|r| r.0 <= s && s <= r.1).fold(v, |v, r| v.min(r.2)) * 3.6
}

/// A drawn stroke cut into pieces, one per corner clicked (T-244), so removing one removes only
/// that stretch. `line` is the whole stroke (end, lead-in, the `clicks` corners from index
/// `first`, lead-in, end); each piece runs from end or joint to joint or end, with the ramps that lie on it.
///
/// The cut is at the middle of the leg between two consecutive corners. That point is on the
/// straight (an auto curve takes at most half of a leg between corners), so each corner stays a
/// PI of its own piece with its auto radius, and the radius is the same as in the whole stroke: a
/// corner next to an end may use the whole leg, which is now the half leg it had anyway. No joint goes on a
/// ramp, since a node must be at a whole level. Any radius that would still come out different (rounding to the
/// millimetre grid) is set to the whole stroke's, so the track is where it was drawn.
/// `r_min` is the smallest radius of the track kind (`geom::fit_min`).
pub(super) fn stroke_pieces(line: &Line, first: usize, clicks: usize, scaled: bool, r_min: f64) -> Vec<Line> {
    let f = fit_stroke_line(line, scaled, r_min);
    let cuts = if f.issues.is_empty() { mid_cuts(line, &f, first, clicks, scaled, &|_| true) } else { vec![] };
    cut_at(line, &f, &cuts, scaled)
}

/// The whole stroke's shape, judged by the smallest radius `r_min` (`geom::fit_min`), and its heights.
fn fit_stroke_line(line: &Line, scaled: bool, r_min: f64) -> geom::Fit {
    let mut f = geom::at_least(geom::fit_shape(&line.v, scaled, R_CAP), r_min);
    f.vert = heights::vert(line.from, &line.ramps, f.len);
    f
}

/// Where a stroke is cut: on leg `leg`, at `at`, chainage `s`.
struct Joint {
    leg: usize,
    at: Corner,
    s: f64,
}

impl Joint {
    /// A share `t` of the way along the straight of leg `leg`; None on a ramp.
    fn on_leg(v: &[Corner], f: &geom::Fit, leg: usize, t: f64) -> Option<Joint> {
        let (p, q) = (v[leg], v[leg + 1]);
        let at = Corner::new(quant(p.x + t * (q.x - p.x)), quant(p.y + t * (q.y - p.y)), 0.0);
        let on = geom::piece_at(&f.pieces, f.vert_s[leg])..=geom::piece_at(&f.pieces, f.vert_s[leg + 1]);
        let s = geom::project(&f.pieces[on], at.x, at.y).0;
        (!geom::on_ramp(&f.vert, s, s)).then_some(Joint { leg, at, s })
    }
}

/// `stroke_pieces`' cuts: the middle of each leg between consecutive clicked corners where it is on
/// the straight, and of the legs `ok` allows.
fn mid_cuts(line: &Line, f: &geom::Fit, first: usize, clicks: usize, scaled: bool, ok: &dyn Fn(usize) -> bool) -> Vec<Joint> {
    (first..(first + clicks).saturating_sub(1))
        .filter(|&i| {
            let (p, q) = (line.v[i], line.v[i + 1]);
            let leg = (q.x - p.x).hypot(q.y - p.y);
            ok(i) && leg >= 2.0 * MIN_JOINT_LEG * kk(scaled, p.y) && f.tangent[i].max(f.tangent[i + 1]) <= leg / 2.0 + 1e-6
        })
        .filter_map(|i| Joint::on_leg(&line.v, f, i, 0.5))
        .collect()
}

/// T-2927: a curve of street tram track whose middle lies more than this from its two legs (the
/// street's line the route was fitted to) leaves the street, m.
pub(crate) const OFF_STREET_M: f64 = 5.0;
/// The straight left on each side of a curve cut out as tram track of its own, m.
const OFF_STREET_PAD: f64 = 1.0;
/// T-2927: street tram track further than this from the street's line it was fitted to (where the
/// fit cut a corner or rounded a sharp one wide) is off the street, ground m: about half a street.
pub(crate) const STREET_HALF_M: f64 = 10.0;
/// The straight of a leg is measured against the street every this many ground m.
const STREET_STEP_M: f64 = 5.0;

/// Ground distance from plane point `p` to the polyline `line`.
fn line_dist(line: &[(f64, f64)], p: (f64, f64), scaled: bool) -> f64 {
    let mut best = f64::INFINITY;
    for w in line.windows(2) {
        let ((ax, ay), (bx, by)) = (w[0], w[1]);
        let (dx, dy) = (bx - ax, by - ay);
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 0.0 { (((p.0 - ax) * dx + (p.1 - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((ax + t * dx - p.0).hypot(ay + t * dy - p.1));
    }
    best / kk(scaled, p.1)
}

/// T-2927: a street tram stroke as `stroke_pieces` cuts it, each curve that leaves the street
/// (`OFF_STREET_M`) cut out as a piece of tram track of its own from just before its arc to just
/// after; the rest street tram track. With `street` (the line the stroke was fitted to, plane), a
/// curve whose middle or a straight any part of which lies more than `STREET_HALF_M` from it is off
/// the street too, a straight from corner to corner. Where there is no room for a joint between
/// such a curve and the next (a street corner's arc, a ramp, under `MIN_JOINT_LEG` of straight to
/// an end or to the next such curve), the off-street piece takes it in too.
pub(super) fn street_pieces(line: &Line, first: usize, clicks: usize, scaled: bool, street: &[(f64, f64)]) -> Vec<(Line, TrackKind)> {
    let (on, own) = (TrackKind::StreetTram, TrackKind::Tram);
    let verts = &line.v[..];
    let f = fit_stroke_line(line, scaled, on.spec().min_radius);
    let n = verts.len();
    if !f.issues.is_empty() || n < 2 {
        return vec![(line.clone(), on)];
    }
    let leg = |i: usize| (verts[i + 1].x - verts[i].x).hypot(verts[i + 1].y - verts[i].y);
    let heading = |i: usize| (verts[i + 1].y - verts[i].y).atan2(verts[i + 1].x - verts[i].x);
    let far = |p: (f64, f64)| street.len() > 1 && line_dist(street, p, scaled) > STREET_HALF_M;
    // each leg's straight, from tangent point to tangent point
    let leg_off: Vec<bool> = (0..n - 1)
        .map(|i| {
            let (p, l) = (verts[i], leg(i));
            let (from, to) = (f.tangent[i], l - f.tangent[i + 1]);
            let steps = ((to - from) / (STREET_STEP_M * kk(scaled, p.y))).ceil().max(1.0) as usize;
            to > from && (0..=steps).any(|s| {
                let t = (from + (to - from) * s as f64 / steps as f64) / l;
                far((p.x + t * (verts[i + 1].x - p.x), p.y + t * (verts[i + 1].y - p.y)))
            })
        })
        .collect();
    if n == 2 {
        return vec![(line.clone(), if leg_off[0] { own } else { on })];
    }
    let mut off = vec![false; n];
    for i in 1..n - 1 {
        let (h0, h1) = (heading(i - 1), heading(i));
        let turn = geom::wrap(h1 - h0).abs();
        let r = f.radius[i];
        // the arc's middle: from the corner towards the inside, r (sec - 1) along the bisector
        let bis = h0 + geom::wrap(h1 - h0) / 2.0 + if geom::wrap(h1 - h0) > 0.0 { PI / 2.0 } else { -PI / 2.0 };
        let mid = r * (1.0 / (turn / 2.0).cos() - 1.0) * kk(scaled, verts[i].y);
        off[i] = r > 0.0 && (r * (1.0 - (turn / 2.0).cos()) > OFF_STREET_M || far((verts[i].x + mid * bis.cos(), verts[i].y + mid * bis.sin())));
    }
    for i in 0..n - 1 {
        if leg_off[i] {
            (off[i], off[i + 1]) = (true, true);
        }
    }
    // the joints either side of each off-street run;
    // `off` at an end means a run reaches it, with no joint there
    let joint = |i: usize, d: f64| Joint::on_leg(verts, &f, i, d / leg(i));
    let mut cuts: Vec<Joint>;
    loop {
        cuts = vec![];
        let mut grew = false;
        for i in 0..n - 1 {
            let (a, b) = (off[i], off[i + 1]);
            if a == b {
                // two off-street curves: a street stretch between them only where it is worth a piece
                let k = kk(scaled, verts[i].y);
                let (pad, l) = (OFF_STREET_PAD * k, leg(i));
                if a && !leg_off[i] && i > 0 && i + 1 < n - 1 && l - f.tangent[i] - f.tangent[i + 1] - 2.0 * pad >= MIN_JOINT_LEG * k {
                    if let (Some(p), Some(q)) = (joint(i, f.tangent[i] + pad), joint(i, l - f.tangent[i + 1] - pad)) {
                        cuts.extend([p, q]);
                    }
                }
                continue;
            }
            let k = kk(scaled, verts[i].y);
            let (pad, l) = (OFF_STREET_PAD * k, leg(i));
            let (at, far) = if a { (f.tangent[i] + pad, i + 1) } else { (l - f.tangent[i + 1] - pad, i) };
            // room beyond the joint for the far corner's curve, or for a piece to the end
            let room = if a { l - at } else { at };
            let need = if far == 0 || far == n - 1 { MIN_JOINT_LEG * k } else { f.tangent[far] };
            match joint(i, at).filter(|_| room >= need - 1e-6) {
                Some(j) => cuts.push(j),
                None => (off[far], grew) = (true, true),
            }
        }
        if !grew {
            break;
        }
    }
    let in_run = |i: usize| off[i] && i > 0 && i < n - 1;
    cuts.extend(mid_cuts(line, &f, first, clicks, scaled, &|i| !off[i] && !off[i + 1]));
    cuts.sort_by(|a, b| a.s.total_cmp(&b.s));
    // each piece's kind: tram track if it holds an off-street curve
    let mut kinds = vec![];
    let mut start = 0;
    for i in cuts.iter().map(|c| c.leg).chain([n - 1]) {
        kinds.push(if (start + 1..=i.min(n - 2)).any(in_run) { own } else { on });
        start = i;
    }
    cut_at(line, &f, &cuts, scaled).into_iter().zip(kinds).collect()
}

/// T-3130: a street route's ground-level piece of tram track over water is street track: it rounds a
/// corner of a street that crosses there on a bridge of its own (T-3106), and as tram track it would be
/// refused at ground level, while the rest of the route may not leave the ground.
pub(super) fn street_over_water(net: &Network, pieces: Vec<(Line, TrackKind)>) -> Vec<(Line, TrackKind)> {
    pieces
        .into_iter()
        .map(|(p, k)| {
            let wet = k == TrackKind::Tram && p.from.is_ground() && p.ramps.is_empty() && !bridge::water(net.water_mask.as_ref(), &net.fit_shape(&p.v), false).is_empty();
            (p, if wet { TrackKind::StreetTram } else { k })
        })
        .collect()
}

/// A stroke cut at `cuts` (in order along it), each piece's corners keeping the
/// whole stroke's radii (`stroke_pieces`).
fn cut_at(line: &Line, f: &geom::Fit, cuts: &[Joint], scaled: bool) -> Vec<Line> {
    let last = line.v.len() - 1;
    let mut out = vec![];
    let (mut start, mut head, mut from) = (0, line.v[0], 0.0);
    for (i, joint, to) in cuts.iter().map(|c| (c.leg, c.at, c.s)).chain([(last, line.v[last], f.len)]) {
        let mut p = vec![head];
        p.extend_from_slice(&line.v[start + 1..=i.min(last - 1)]);
        p.push(joint);
        // what the whole stroke uses at each corner of the piece
        let pf = geom::fit_shape(&p, scaled, R_CAP);
        for j in 1..p.len() - 1 {
            let g = start + j;
            if f.radius[g] > 0.0 && (pf.radius[j] - f.radius[g]).abs() > 0.01 {
                p[j].radius = quant(f.radius[g]);
            }
        }
        // T-727: in the Mercator frame a curve that ended exactly at the cut can overrun it by a
        // centimetre once its radius is set (the scale is taken at the arc's middle), so it is
        // eased by a hundredth of a percent at a time until it fits
        for _ in 0..4 {
            let over = geom::fit_shape(&p, scaled, R_CAP).clamped;
            if over.is_empty() {
                break;
            }
            for j in over {
                if p[j].radius > 0.0 {
                    p[j].radius = quant(p[j].radius * (1.0 - 1e-4));
                }
            }
        }
        let (level, ramps) = heights::slice(line.from, &line.ramps, from, to);
        out.push(Line { v: p, from: level, ramps });
        (start, head, from) = (i, joint, to);
    }
    out
}

/// Ground metres within which a point of a bundle's track has its neighbour across (`TrackApi::pair_beside`),
/// or a loose end has the other pair's beside it (`bundle_end_beside`), to still count as its twin.
pub(super) const LEVEL_WITH_M: f64 = 15.0;
/// How much nearer the drawn track an express curve may come where its concentric radius would
/// be under `MIN_RADIUS` and it is widened to it instead, m (T-1678).
const QUAD_EASE_TOL: f64 = 0.5;
/// How long the express pair takes to swing out to its place beside the drawn pair, m.
pub(super) const QUAD_TAPER: f64 = 150.0;
/// A route through more vertices than this is cut into many pieces, so the water along it is read finely (`bridge::water`).
pub(super) const LONG_ROUTE_VERTS: usize = 16;

/// The express pair of a quad route (T-255): from the drawn route's `verts` (end, lead-in, the
/// `clicks` corners from index `first`, lead-in, end), a double track starting and ending at the
/// same nodes, leaving each end along its heading, swinging out to `offset` ground m to `side` of
/// the drawn direction over `QUAD_TAPER` (less on a short leg), and running parallel between,
/// each corner concentric with the drawn one (radius smaller by the offset on the inside of the
/// turn, larger outside). Returns its vertices, the index of its first corner-like vertex and how
/// many there are (the taper ends and the corners), for `stroke_pieces`. None if degenerate.
///
/// `side` is 1 for the express pair on the left, -1 on the right. An end given as
/// `own_a` or `own_b` (the express pair's own end node there, from `quad_beside`, with whether
/// to swing from it to `offset`) has no swing when `false`: the pair runs parallel right to that
/// end, every PI of the drawn route concentric. When `true` (a carried end at another gap), it
/// leaves along the drawn heading and tapers to `offset` over `QUAD_TAPER`.
pub(super) fn express_verts(verts: &[Pi], first: usize, clicks: usize, scaled: bool, side: f64, offset: f64, min_r: f64, own_a: Option<(f64, f64, bool)>, own_b: Option<(f64, f64, bool)>) -> Option<(Vec<Pi>, usize, usize)> {
    let n = verts.len();
    let f = geom::fit_in(verts, scaled);
    let leg = |i: usize| -> Option<(f64, f64, f64)> {
        let (dx, dy) = (verts[i + 1].x - verts[i].x, verts[i + 1].y - verts[i].y);
        let l = dx.hypot(dy);
        (l > 1e-6).then(|| (dx / l, dy / l, l))
    };
    // Ground spacing for the radii; plane spacing (times k at the stroke's start) for positions.
    let kp = kk(scaled, verts[0].y);
    let dg = offset;
    let d = offset * kp * side;
    let swing_a = own_a.map_or(true, |o| o.2);
    let swing_b = own_b.map_or(true, |o| o.2);
    // the corners offset: every PI between a non-swinging own end and the next, else the clicked ones
    let lo = if !swing_a { 1 } else { first };
    let hi = if !swing_b { n - 1 } else { first + clicks };
    // the legs the tapers lie on: from the vertex before the first corner, into the one after the last
    let (s, e) = (lo - 1, hi);
    let (ux, uy, la) = leg(s)?;
    let (vx, vy, lb) = leg(e - 1)?;
    let share = if s == e - 1 { 0.3 } else { 0.4 };
    let ta = (QUAD_TAPER * kp).min(share * la);
    let tb = (QUAD_TAPER * kp).min(share * lb);
    let qa = Pi::new(quant(verts[s].x + ux * ta - uy * d), quant(verts[s].y + uy * ta + ux * d), 0.0, verts[s].level);
    let qb = Pi::new(quant(verts[e].x - vx * tb - vy * d), quant(verts[e].y - vy * tb + vx * d), 0.0, verts[e].level);
    let mut corners = vec![];
    for i in lo..hi {
        let (ax, ay, _) = leg(i - 1)?;
        let (bx, by, _) = leg(i)?;
        let dot = ax * bx + ay * by;
        if f.radius[i] <= 0.0 || dot < -0.9 {
            continue; // no curve here (straight on), or turning back
        }
        let (mx, my) = geom::corner_aside((ax, ay), (bx, by), d);
        let inside = (ax * by - ay * bx > 0.0) == (side > 0.0);
        let mut r = if inside { f.radius[i] - dg } else { f.radius[i] + dg };
        // T-1678: an inside corner under the minimum widens to it where that brings the arc's
        // middle at most QUAD_EASE_TOL nearer the drawn track (its PI stays, so it moves
        // (min_r - r)(sec(turn / 2) - 1) outwards)
        if inside && r < min_r && f.radius[i] >= min_r - 1e-6 && (min_r - r) * ((2.0 / (1.0 + dot)).sqrt() - 1.0) <= QUAD_EASE_TOL {
            r = min_r;
        }
        corners.push(Pi::new(quant(verts[i].x + mx), quant(verts[i].y + my), quant(r.max(1.0)), verts[i].level));
    }
    let (a, b) = (verts[0], verts[n - 1]);
    let mut out = vec![];
    let (ax, ay) = own_a.map_or((a.x, a.y), |o| (o.0, o.1));
    out.push(Pi::new(ax, ay, 0.0, a.level));
    if swing_a {
        let (hx, hy, _) = leg(0)?;
        if let Some(p) = lead_in_along(ax, ay, a.level, hy.atan2(hx), (qa.x, qa.y), scaled) {
            out.push(p);
        }
    }
    let first_out = out.len();
    if swing_a {
        out.push(qa);
    }
    out.extend(corners.iter().copied());
    if swing_b {
        out.push(qb);
    }
    let count = out.len() - first_out;
    let (bx, by) = own_b.map_or((b.x, b.y), |o| (o.0, o.1));
    if swing_b {
        let (gx, gy, _) = leg(n - 2)?;
        if let Some(p) = lead_in_along(bx, by, b.level, (-gy).atan2(-gx), (qb.x, qb.y), scaled) {
            out.push(p);
        }
    }
    out.push(Pi::new(bx, by, 0.0, b.level));
    // T-708: a corner whose curve fills its legs is ill-conditioned when the turn is slight (a
    // capped curve of a fraction of a degree has tangents of a metre or two): the millimetre grid
    // tilts its legs enough that the concentric radius overruns them. Auto fills them instead,
    // within millimetres of concentric. An auto curve takes half of each leg, so a set one beside
    // it may then not fit either (T-727f: one left in 5,692 kept the whole pair from being cut into
    // pieces, and the 5,400 km single edge took 3 s to add).
    for _ in 0..8 {
        let mut eased = false;
        for j in geom::fit_in(&out, scaled).clamped {
            out[j].radius = 0.0;
            eased = true;
        }
        if !eased {
            break;
        }
    }
    Some((out, first_out, count))
}

fn is_quad_twin(net: &Network, e: u32, f: u32) -> bool {
    net.edge_recs[e as usize].n() == 2
        && net.edge_recs[f as usize].n() == 2
        && net.edge_kind[f as usize].spec().family == net.edge_kind[e as usize].spec().family
}

/// The other pair's loose end beside track end `node` on quad track drawn through points (T-423, T-3949): the nearest
/// loose end at the same level, within `LEVEL_WITH_M`, of a piece in another slot of the bundle of the piece ending at
/// `node`. With the side it lies on, 1 left of the way on out of `node` and -1 right.
pub(super) fn bundle_end_beside(net: &Network, node: u32) -> Option<(u32, f64)> {
    if !net.node_ok(node) || net.port_count(node) != 1 {
        return None;
    }
    let i = node as usize;
    let p = &net.node_ports[i];
    let h = if p.side[0] == 1 { net.node_heading[i] + PI } else { net.node_heading[i] };
    let (ux, uy) = (h.cos(), h.sin());
    let reach = LEVEL_WITH_M * net.k_at(net.node_y[i]);
    let e0 = p.ends()[0] >> 1;
    let mut best: Option<(u32, f64, f64)> = None;
    for f in net.across(e0) {
        if !is_quad_twin(net, e0, f) {
            continue;
        }
        for m in [net.edge_a[f as usize], net.edge_b[f as usize]] {
            let j = m as usize;
            if m == node || net.port_count(j as u32) != 1 || net.node_level[j] != net.node_level[i] {
                continue;
            }
            let (dx, dy) = (crate::track::frame::wrap_dx(net.node_x[j] - net.node_x[i]), net.node_y[j] - net.node_y[i]);
            let d = dx.hypot(dy);
            if d <= reach && !best.is_some_and(|b| b.2 <= d) {
                best = Some((m, if ux * dy - uy * dx >= 0.0 { 1.0 } else { -1.0 }, d));
            }
        }
    }
    best.map(|b| (b.0, b.1))
}

/// T-3949: the piece beside edge `e` at chainage `s`: the nearest piece of another slot of `e`'s bundle, and the
/// chainage on it level with `s`; none where that is over `LEVEL_WITH_M` off (the other pair ends short of `s`, or
/// swings away to a junction).
pub(super) fn piece_beside(net: &Network, e: u32, s: f64) -> Option<(u32, f64)> {
    let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
    let reach = LEVEL_WITH_M * net.k_at(y);
    let mut best: Option<(u32, f64, f64)> = None;
    for f in net.across(e) {
        if !is_quad_twin(net, e, f) {
            continue;
        }
        let (sf, dist) = net.project(f, x, y);
        if dist <= reach && !best.is_some_and(|b| b.2 <= dist) {
            best = Some((f, sf, dist));
        }
    }
    best.map(|b| (b.0, b.1))
}

/// T-3949: the new pieces `edges` among `ops` go in bundle `b`.
pub(super) fn put_in_bundle(ops: &mut [Op], edges: &[u32], b: Bundle) {
    for op in ops {
        if let Op::Edge { id, data: Some(d) } = op {
            if edges.contains(id) {
                d.bundle = b;
            }
        }
    }
}

/// T-3949: the bundle a piece ending at loose end `node` is in, if any.
pub(super) fn end_bundle(net: &Network, node: u32) -> Bundle {
    let p = &net.node_ports[node as usize];
    if net.port_count(node) == 1 { net.edge_bundle[(p.ends()[0] >> 1) as usize] } else { Bundle::NONE }
}

/// Where the express pair's own end goes beside the drawn route's end `at` (0 start, 1 end) on
/// open ground (T-423): `offset` ground m to `side` of the track's heading there.
pub(super) fn express_end(verts: &[Pi], at: usize, side: f64, offset: f64, scaled: bool) -> (f64, f64) {
    let n = verts.len();
    let (p, q) = if at == 0 { (verts[0], verts[1]) } else { (verts[n - 2], verts[n - 1]) };
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let l = dx.hypot(dy).max(1e-9);
    let d = offset * kk(scaled, verts[0].y) * side;
    let o = if at == 0 { p } else { q };
    (quant(o.x - dy / l * d), quant(o.y + dx / l * d))
}

/// Whether a carried express end at `pt` lies at a different lateral gap than `offset` and must swing to it.
pub(super) fn express_swing(verts: &[Pi], at: usize, pt: (f64, f64), side: f64, offset: f64, scaled: bool) -> bool {
    let n = verts.len();
    let (p, q) = if at == 0 { (verts[0], verts[1]) } else { (verts[n - 2], verts[n - 1]) };
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let l = dx.hypot(dy).max(1e-9);
    let o = if at == 0 { p } else { q };
    let lat = (-dy / l * (pt.0 - o.x) + dx / l * (pt.1 - o.y)) * side;
    let kp = kk(scaled, verts[0].y);
    (lat - offset * kp).abs() > 0.05 * kp
}

/// Where a point along track goes (T-338, now the route's ends): a split of an edge at a chainage, or a plain joint.
#[derive(Clone, Copy, Debug)]
pub(super) enum Loc {
    Split(u32, f64),
    Node(u32),
    Loose(u32),
}

/// How near a plain joint a point uses the joint instead of a split, m (a split needs
/// 5 m from a node).
pub(super) const JOINT_SNAP: f64 = 8.0;

impl TrackPick {
    /// Reverse the view because clicked_end selects the rail behind a departing stroke.
    pub(super) fn ahead(self, net: &Network, n: u32, heading: f64) -> Option<(Self, u32)> {
        let follow = |key| net.clicked_end(n, heading + std::f64::consts::PI, Self { key, ..self });
        let (piece, w, slot) = follow(self.key)?;
        let recs = net.edge_recs[piece as usize].recs();
        let key2 = self.key2.and_then(follow).and_then(|(e, end, s)| {
            (e == piece && end == w && s != slot).then(|| recs[s].key)
        });
        let chainage = net.edge_len[piece as usize] * w as f64;
        Some((Self { piece, key: recs[slot].key, key2, chainage }, w as u32))
    }
}

/// The point chainage `s` along edge `e` in slide direction `dir_fwd` (true = toward b, false = toward a), which may
/// be off the front end: follow a named rail's joins. Without a pick it follows plain joints and stops on the first
/// junction, even one short of `s`, since the way on from there is ambiguous. Snaps forward
/// onto a plain joint or a planned junction within `JOINT_SNAP` ahead of `s`, and otherwise never pulls `s` backward
/// toward the station (if `s` lands within `SPLIT_ROOM` past a plain joint, advances to `CUT_ROOM` so `split_room` keeps
/// it past the joint).
/// Err: the station's node in the way (None: it walked too far).
pub(super) fn locate_or_stop(net: &Network, mut e: u32, mut s: f64, mut dir_fwd: bool, pick: &mut Option<TrackPick>) -> Result<Loc, Option<u32>> {
    for _ in 0..16 {
        let len = net.edge_len[e as usize];
        if dir_fwd && s < CUT_ROOM {
            s = CUT_ROOM;
        } else if !dir_fwd && s > len - CUT_ROOM {
            s = len - CUT_ROOM;
        }
        let planned = net.edge_recs[e as usize].blueprint_nodes().iter()
            .map(|b| (if dir_fwd { b.chainage() - s } else { s - b.chainage() }, b))
            .filter(|(ahead, _)| (0.0..JOINT_SNAP).contains(ahead))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, b)) = planned {
            if let Some(pk) = pick { pk.chainage = b.chainage(); }
            return Ok(Loc::Node(b.node));
        }
        let which = u32::from(dir_fwd);
        let over = if which == 0 { -s } else { s - len };
        if over <= -JOINT_SNAP {
            if let Some(pk) = pick { pk.chainage = s; }
            return Ok(Loc::Split(e, s));
        }
        let n = net.end_node(e, which);
        if net.platform_len(n) > 0 {
            return Err(Some(n));
        }
        let mut other_ends = net.node_ports[n as usize].ends().iter().filter(|&&c| c != (e << 1 | which));
        let (next, o, ow) = if let Some(pk) = pick {
            pk.chainage = len * which as f64;
            let heading = geom::pos_at(net.edge_pieces(e), pk.chainage).2;
            let Some((next, w)) = pk.ahead(net, n, if dir_fwd { heading } else { heading + std::f64::consts::PI }) else {
                return Ok(Loc::Loose(n));
            };
            (Some(next), next.piece, w)
        } else {
            match (net.port_count(n), other_ends.next()) {
                (1, _) => return Ok(Loc::Loose(n)),
                (2, Some(&c)) => (None, c >> 1, c & 1),
                _ => return Ok(Loc::Node(n)),
            }
        };
        if over <= 0.0 {
            return Ok(Loc::Node(n));
        }
        *pick = next;
        dir_fwd = ow == 0;
        // `over` metres on from `n` into `o`
        s = if dir_fwd { over } else { net.edge_len[o as usize] - over };
        e = o;
    }
    Err(None)
}

/// T-656: a segment that needed a bridge and had no room for the ramps fails ground over water;
/// the player is told about the ramps instead, `short` naming the end that has no room (T-2414).
pub(super) fn bridge_refusal(issues: Vec<Issue>, short: &Issue) -> Vec<Issue> {
    let mut out: Vec<Issue> = vec![];
    for i in issues {
        let i = if matches!(i, Issue::GroundOverWater { .. }) { short.clone() } else { i };
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// Plane metres per ground metre at plane `y` in a scaled (Mercator) frame, else exactly 1.
pub(super) fn kk(scaled: bool, y: f64) -> f64 {
    if scaled { crate::track::frame::merc_k(y) } else { 1.0 }
}

/// The shortest leg either side of a joint between pieces of a stroke, m (T-244).
pub(super) const MIN_JOINT_LEG: f64 = 20.0;

/// The shortest leg of a lead-in, m: on a shorter one the grid would turn the track off its heading.
const MIN_LEAD: f64 = 0.5;

/// How `end_leads` lays out its corners.
pub(super) struct LeadHow {
    pub scaled: bool,
    /// The widest curve of a lead-in, ground m.
    pub cap: f64,
    /// Whether a curve of `cap` is laid wherever it fits; a crossover keeps its shorter lead-ins.
    pub full: bool,
    /// A street route's smallest curve, which each lead-in leaves room for (`tram_ends`).
    pub street: Option<f64>,
    /// The widest curve the corners between the ends can have, ground m.
    pub between: f64,
}

/// A lead-in's corner, and whether it has the leg `LeadHow::cap`'s curve needs: `tighten_leads` would take back the
/// room that has for rounding.
#[derive(Clone, Copy)]
pub(super) struct Lead {
    pub p: Pi,
    pub full: bool,
}

/// The lead-ins at the two `ends` of a stretch (`dirs`: the heading that end leaves on toward a point, none where it gets
/// no lead-in), with the corners `between`. With none, an end the other lies straight ahead of gets no
/// lead-in, and the other end's lead-in would then move its straight off the heading, a kink at the
/// node (T-4152): such an end is aimed at the other's lead-in instead. When only one end gets a
/// lead-in and no corner lies between, its second leg is an end leg (used whole by `geom::fit`), so
/// a lead-in clamped by the shared-leg room stretches to the full-leg room (T-3353).
///
/// T-8189: `how.cap`'s own curve comes first, wherever it fits and leaves no corner between a tighter curve.
pub(super) fn end_leads(dirs: [&dyn Fn((f64, f64)) -> Option<f64>; 2], ends: [Pi; 2], between: &[Pi], how: &LeadHow) -> [Option<Lead>; 2] {
    let at = ends.map(|e| (e.x, e.y));
    let lead = |i: usize, toward: (f64, f64)| {
        let dir = dirs[i](toward)?;
        let p = lead_in_capped(at[i].0, at[i].1, ends[i].level, dir, toward, how.scaled, how.cap)?;
        let (dist, delta) = off_heading(at[i], dir, toward);
        let need = how.street.and_then(|r| full_lead(dist, delta, 1.02 * r * kk(how.scaled, at[i].1)));
        let longer = need.filter(|&d| d <= dist && d > (p.x - at[i].0).hypot(p.y - at[i].1));
        Some((longer.map_or(p, |d| along(ends[i], dir, d)), dir))
    };
    let mut got = match (between.first(), between.last()) {
        (Some(f), Some(l)) => [lead(0, (f.x, f.y)), lead(1, (l.x, l.y))],
        _ => [lead(0, at[1]), lead(1, at[0])],
    };
    if between.is_empty() {
        for (i, j) in [(0, 1), (1, 0)] {
            let (None, Some((q, dir))) = (got[i], got[j]) else { continue };
            got[i] = lead(i, (q.x, q.y));
            if got[i].is_none() {
                let q2 = stretch_lone_lead(at[j], at[i], q);
                if lead(i, (q2.x, q2.y)).is_none() {
                    got[j] = Some((q2, dir));
                }
            }
            break;
        }
    }
    let mut out = got.map(|g| g.map(|(p, _)| Lead { p, full: false }));
    if !how.full {
        return out;
    }
    let leg = |i: usize, dir: f64, toward: (f64, f64), shared: bool| full_leg(at[i], dir, toward, how.cap, how.scaled, shared);
    let fits = |i: usize, dir: f64, toward: (f64, f64), shared: bool| {
        leg(i, dir, toward, shared).filter(|l| l.1).map(|l| Lead { p: along(ends[i], dir, l.0), full: true })
    };
    match got {
        _ if !between.is_empty() => {
            let radii = |l: &[Option<Lead>; 2]| {
                let corner = |l: Option<Lead>| l.map(|l| Pi { radius: if l.full { how.cap } else { 0.0 }, ..l.p });
                let verts: Vec<Pi> = [ends[0]].into_iter().chain(corner(l[0])).chain(between.iter().copied()).chain(corner(l[1])).chain([ends[1]]).collect();
                geom::fit_shape(&verts, how.scaled, how.between).radius
            };
            for (i, next) in [between[0], between[between.len() - 1]].into_iter().enumerate() {
                let Some(l) = got[i].and_then(|(_, dir)| fits(i, dir, (next.x, next.y), true)) else { continue };
                let mut with = out;
                with[i] = Some(l);
                let (now, was) = (radii(&with), radii(&out));
                let own = if i == 0 { 1 } else { now.len() - 2 };
                // (a next corner of a set radius can take more than half the way)
                if now[own] >= (1.0 - 1e-6) * how.cap && (0..now.len()).all(|k| k == own || now[k] >= was[k] - 1e-6) {
                    out = with;
                }
            }
        }
        [Some((p, dir_a)), Some((q, dir_b))] => {
            // each corner's curve turns toward the other corner, so they settle in turn
            let (dir, mut p) = ([dir_a, dir_b], [p, q]);
            for _ in 0..12 {
                let (was, mut fit) = (p, [false; 2]);
                for i in 0..2 {
                    let Some((d, ok)) = leg(i, dir[i], (p[1 - i].x, p[1 - i].y), true) else { return out };
                    (p[i], fit[i]) = (along(ends[i], dir[i], d), ok);
                }
                if (0..2).all(|i| (p[i].x - was[i].x).hypot(p[i].y - was[i].y) <= QUANT) {
                    return if fit == [true; 2] { p.map(|p| Some(Lead { p, full: true })) } else { out };
                }
            }
        }
        [Some((_, dir)), None] | [None, Some((_, dir))] => {
            let i = usize::from(got[0].is_none());
            if let Some(l) = fits(i, dir, at[1 - i], false).filter(|l| lead(1 - i, (l.p.x, l.p.y)).is_none()) {
                out[i] = Some(l);
            }
        }
        [None, None] => {}
    }
    out
}

/// The point `d` along heading `dir` from `end`, at its level.
fn along(end: Pi, dir: f64, d: f64) -> Pi {
    Pi::new(end.x + dir.cos() * d, end.y + dir.sin() * d, 0.0, end.level).quantised()
}

/// How far `toward` is from `at`, and the angle (0 to PI) it lies off heading `dir`.
fn off_heading(at: (f64, f64), dir: f64, toward: (f64, f64)) -> (f64, f64) {
    let (dx, dy) = (toward.0 - at.0, toward.1 - at.1);
    (dx.hypot(dy), geom::wrap(dy.atan2(dx) - dir).abs())
}

/// T-8189: how far along its heading a curve of radius `r` has its corner, once it turns to a point `dist` away at angle
/// `delta` off the heading. None where the point is inside that curve. (`leg = r tan(turn / 2)`, and the way on from the
/// corner gives `tan(turn / 2)` too.)
fn full_lead(dist: f64, delta: f64, r: f64) -> Option<f64> {
    let (a, h) = (dist * delta.cos(), dist * delta.sin());
    let root = dist * dist - 2.0 * r * h;
    let over = a + root.max(0.0).sqrt();
    (root >= 0.0 && over > 0.0).then(|| r * h / over)
}

/// T-8144: what a corner rounded one grid step to the side can take from the leg `t` of a curve of radius `r`: each leg
/// gets that much more, or the curve would not fit. The curve itself moves by about a millimetre.
fn rounding_room(t: f64, r: f64) -> f64 {
    ((t * t + 2.0 * r * QUANT).sqrt() - t) / 2.0
}

/// The leg of a curve of `r` (ground m) that starts at `at` on heading `dir` and goes on to `toward`, with room for rounding
/// where there is any, and whether it fits: no longer than what `geom::fit` gives its corner of the way on (half of it where
/// another corner has a share), nor than `lead_full_room`.
fn full_leg(at: (f64, f64), dir: f64, toward: (f64, f64), r: f64, scaled: bool, shared: bool) -> Option<(f64, bool)> {
    let (dist, delta) = off_heading(at, dir, toward);
    let mut plane_r = r * kk(scaled, at.1);
    let mut t = full_lead(dist, delta, plane_r)?;
    if scaled {
        // The scale at the curve's middle, where the fit takes it. Three rounds settle it.
        let side = geom::wrap((toward.1 - at.1).atan2(toward.0 - at.0) - dir).signum();
        for _ in 0..3 {
            let quarter = (t / plane_r).atan() / 2.0;
            plane_r = r * kk(scaled, at.1 + 2.0 * plane_r * quarter.sin() * (dir + side * quarter).sin());
            t = full_lead(dist, delta, plane_r)?;
        }
    }
    let most = if shared { lead_half_room(dist, delta) } else { lead_full_room(dist, delta) };
    let roomy = full_lead(dist, delta, plane_r * (1.0 + rounding_room(t, plane_r) / t)).map_or(t, |d| d.min(most).max(t));
    let leg = roomy.max(MIN_LEAD);
    Some((leg, leg <= most))
}

/// Pull lead-in PIs back along their leave headings so each end's curve starts right at its node
/// (`geom::fit_capped` tangent == lead-in length) instead of leaving a collinear straight on top
/// of the existing track (CrossingOverlap on wye legs and tight branches, T-5297).
pub(super) fn tighten_leads(verts: &mut [Pi], has_a: bool, has_b: bool, cap: f64, scaled: bool) {
    let n = verts.len();
    if n < 3 || (!has_a && !has_b) {
        return;
    }
    let (ax, ay) = (verts[0].x, verts[0].y);
    let (bx, by) = (verts[n - 1].x, verts[n - 1].y);
    let unit = |x0: f64, y0: f64, p: Pi| -> Option<(f64, f64)> {
        let (dx, dy) = (p.x - x0, p.y - y0);
        let d = dx.hypot(dy);
        (d > 1e-6).then_some((dx / d, dy / d))
    };
    let ua = if has_a { unit(ax, ay, verts[1]) } else { None };
    let ub = if has_b { unit(bx, by, verts[n - 2]) } else { None };
    for _ in 0..12 {
        let f = geom::fit_capped(verts, scaled, cap);
        let mut moved = false;
        if let Some((uax, uay)) = ua {
            if f.tangent[1] > 0.0 {
                let d = (verts[1].x - ax).hypot(verts[1].y - ay);
                let want = f.tangent[1].max(0.5);
                if d - want > 0.05 {
                    let next = if f.radius[1] >= cap - 1e-3 { want } else { 0.5 * (d + want) };
                    verts[1] = Pi::new(ax + uax * next, ay + uay * next, verts[1].radius, verts[1].level).quantised();
                    moved = true;
                }
            }
        }
        if let Some((ubx, uby)) = ub {
            if f.tangent[n - 2] > 0.0 {
                let d = (verts[n - 2].x - bx).hypot(verts[n - 2].y - by);
                let want = f.tangent[n - 2].max(0.5);
                if d - want > 0.05 {
                    let next = if f.radius[n - 2] >= cap - 1e-3 { want } else { 0.5 * (d + want) };
                    verts[n - 2] = Pi::new(bx + ubx * next, by + uby * next, verts[n - 2].radius, verts[n - 2].level).quantised();
                    moved = true;
                }
            }
        }
        if !moved {
            break;
        }
    }
}

/// Lead-in distance `d` from an end along its heading where the first leg equals half the second
/// (`L1 = L2 / 2`), for a target `dist` away at angle `delta` off the heading (T-3353).
fn lead_half_room(dist: f64, delta: f64) -> f64 {
    let c = delta.cos();
    dist * ((c * c + 3.0).sqrt() - c) / 3.0
}

/// Lead-in distance `d` where the first leg fits inside the whole second leg (`L1 <= L2`, exact
/// `L1 = L2` tangent arc up to `cos delta > 1/3`, capped at `1.5 * dist` above it; T-3353).
fn lead_full_room(dist: f64, delta: f64) -> f64 {
    let c = delta.cos();
    if c > 1.0 / 3.0 { dist / (2.0 * c) } else { 1.5 * dist }
}

/// Stretch a lone lead-in `p` (from `end` toward `other`, no other corner on the segment) from
/// shared-leg room to full-leg room when `lead_in_capped` was clamped by `lead_half_room` rather
/// than the design-speed cap (T-3353).
fn stretch_lone_lead(end: (f64, f64), other: (f64, f64), p: Pi) -> Pi {
    let dist = (other.0 - end.0).hypot(other.1 - end.1);
    let d0 = (p.x - end.0).hypot(p.y - end.1);
    if dist < 1.0 || d0 < 1e-6 {
        return p;
    }
    let dir = (p.y - end.1).atan2(p.x - end.0);
    let delta = geom::wrap((other.1 - end.1).atan2(other.0 - end.0) - dir).abs();
    if d0 < lead_half_room(dist, delta) - 0.01 {
        return p;
    }
    let d = lead_full_room(dist, delta).max(d0);
    Pi::new(end.0 + dir.cos() * d, end.1 + dir.sin() * d, p.radius, p.level).quantised()
}

/// The furthest off its start's heading a tangent segment's end may be (T-442): a turn of up to
/// 350 degrees; right behind the start the circle grows without bound.
const TANGENT_MAX_OFF: f64 = 175.0 * PI / 180.0;

/// T-418: the PIs that make a segment from (x, y), leaving on heading `dir`, one circular arc
/// through `to`. For a chord d at angle a off the heading the arc turns 2a with radius
/// d / (2 sin a). Up to a quarter turn that is one PI d / (2 cos a) along the heading, both legs
/// that long, so the auto radius, which may use an end leg whole, is the arc's. A wider turn
/// (T-442) is split into n equal corners of at most 90 degrees, each PI r tan(2a / 2n) from the
/// arc's tangent points: the legs between are twice that, of which the auto radius uses half, so
/// it is the arc's again; the express pair of quad track offsets each corner concentric, which it
/// cannot do for one corner turning back. Empty where `to` is on the heading; Err where it is more
/// than `TANGENT_MAX_OFF` off it. An arc wider than `cap` (the design speed's radius, T-817)
/// becomes the capped curve then a straight (T-471). Also the curve's circle (centre x, y, ground
/// radius); None for a straight.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(super) fn tangent_arc(x: f64, y: f64, level: Lv, level_to: Lv, dir: f64, to: (f64, f64), scaled: bool, cap: f64) -> (Result<Vec<Pi>, ()>, Option<[f64; 3]>) {
    let (dx, dy) = (to.0 - x, to.1 - y);
    let d = dx.hypot(dy);
    let off = geom::wrap(dy.atan2(dx) - dir);
    if d < 1.0 || off.abs() < 0.002 {
        return (Ok(vec![]), None);
    }
    let a = off.abs();
    let k = kk(scaled, y);
    let (ux, uy) = (dir.cos(), dir.sin());
    let (nx, ny) = (-uy * off.signum(), ux * off.signum());
    let r = d / (2.0 * a.sin());
    let rc = cap * k;
    if a > TANGENT_MAX_OFF {
        return (Err(()), Some([x + nx * r, y + ny * r, r / k]));
    }
    let rim = r.min(rc);
    let circle = Some([x + nx * rim, y + ny * rim, rim / k]);
    let split = |turn: f64| (turn / (PI / 2.0) - 1e-9).ceil().max(1.0);
    // how far a circle of `radius` turns before its tangent runs through the click
    let turn_of = |radius: f64| {
        let (fx, fy) = (d * a.cos(), d * a.sin() - radius); // the click from the circle's centre
        let reach = fx.hypot(fy);
        (fy.atan2(fx) + PI / 2.0 - (radius / reach).min(1.0).acos()).rem_euclid(2.0 * PI)
    };
    // T-471: one round curve however far the click; at r = rc the straight is nil, so the shape
    // does not jump as the click crosses the cap
    let (radius, turn) = if r <= rc {
        (r, 2.0 * a)
    } else {
        let turn = turn_of(rc);
        let half = (turn / split(turn) / 2.0).tan();
        let radius = (rc + rounding_room(rc * half, rc) / half).min(r);
        (radius, turn_of(radius))
    };
    let n = split(turn) as usize;
    if n == 1 && r <= rc {
        let t = d / (2.0 * a.cos());
        return (Ok(vec![Pi::new(x + ux * t, y + uy * t, 0.0, level).quantised()]), circle);
    }
    let step = turn * off.signum() / n as f64;
    let t = radius * (step.abs() / 2.0).tan();
    let (mut px, mut py) = (x + ux * t, y + uy * t);
    let mut pis = vec![Pi::new(px, py, 0.0, level).quantised()];
    for j in 1..n {
        let h = dir + step * j as f64;
        px += 2.0 * t * h.cos();
        py += 2.0 * t * h.sin();
        // a level change ramps on the middle leg (2t), not the short last one
        pis.push(Pi::new(px, py, 0.0, if j < n / 2 { level } else { level_to }).quantised());
    }
    (Ok(pis), circle)
}

/// A design speed as the drawing tool takes it, km/h (`set_design_speed`).
pub(super) fn design_kmh(kmh: f64) -> f64 {
    if kmh.is_finite() { kmh.clamp(DESIGN_MIN_KMH, DESIGN_GUARD_KMH) } else { DESIGN_SPEEDS[0] }
}

/// T-4210: the track tool's ghost of a tangent segment (`route_op_as` with tangent drawing, no corners clicked, a free
/// end): from (x, y) at `level`, leaving on plane heading `dir` (rad), to (tx, ty) at the same level, laid as that
/// route is (`tangent_arc`, `design_radii`, the fit) for the design speed `kmh`, track kind (`kind` as
/// `set_route_kind`, `hsr` as `set_route_hsr`), track count `tracks` and spacing `pitch`, and drawn as its preview is.
/// The page reuses the worker's start ramps until another answer arrives, keeping its drawing when off line.
/// Returns [end heading (plane rad), the curve's circle (x, y, ground radius; NaN for a straight), member, speeds count n, n
/// speeds (km/h per drawn step, -1 between tracks), then `preview_route`'s layout with ok 1 and no cost (NaN)]; empty
/// where the route is refused (behind the heading).
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn ghost_tangent(x: f64, y: f64, dir: f64, tx: f64, ty: f64, level: f64, scaled: bool, kmh: f64, kind: u8, hsr: bool, tracks: u8, pitch: f64, start_rows: &[f64]) -> Vec<f64> {
    let level = Lv::of_levels(level);
    let kind = TrackKind::from_u8(kind).filter(|k| k.spec().family != 0).unwrap_or_else(|| TrackKind::from_hsr(hsr));
    use super::draw::{laid_tracks, per_track, route_min_radius, start_offset, start_per_track, START_ROW};
    // Without an explicit rail pick the worker can carry on more tracks than the tool requests.
    let eased = !start_rows.is_empty();
    let tracks = if eased { (start_rows.len() / START_ROW) as u8 } else { tracks };
    let cap = kind.lay_radius(design_radius(design_kmh(kmh))).max(route_min_radius(kind, tracks, pitch));
    // a free end is placed on the millimetre grid (`resolve`)
    let to = Pi::new(tx, ty, 0.0, level).quantised();
    let (pis, circle) = tangent_arc(x, y, level, level, dir, (to.x, to.y), scaled, cap);
    let Ok(pis) = pis else { return vec![] };
    let mut verts = vec![Pi::new(x, y, 0.0, level)];
    verts.extend(pis);
    verts.push(to);
    let made: Vec<usize> = (1..verts.len() - 1).collect();
    design_radii(&mut verts, &made, cap, scaled);
    let f = geom::fit_in(&verts, scaled);
    let cap_v = kind.v_cap_on(&f.vert);
    let old = geom::ramps().old;
    let member = if eased {
        start_per_track(tracks, start_rows)
    } else {
        per_track(tracks, kind.is_busway(), false, |slot| [LineOff::left(slot as f64 * pitch); 3])
    };
    let laid = (member && !eased).then(|| laid_tracks(tracks, pitch, &[], None));
    let plain = spaced(0.0, f.len, render_chainages(&f.pieces, &f.vert));
    let lims = geom::limits(&f.pieces, &f.vert, old, cap_v);
    let count = if member { tracks as usize } else { 1 };
    let mut speeds = Vec::with_capacity(count * plain.len());
    let mut pts = Vec::with_capacity(count * plain.len() * 3);
    for slot in 0..count {
        if slot > 0 {
            speeds.push(-1.0f32);
        }
        let row = (eased && member).then(|| &start_rows[slot * START_ROW..]);
        let own = laid.as_ref().map_or(LineOff::ZERO, |t| t.slot_off_m(slot));
        let off = |s| row.map_or(own, |r| start_offset(r, s));
        let grid;
        let ss = if row.is_some_and(|r| r[1] != 0.0) {
            grid = offset_chainages(0.0, f.len, plain.clone(), off);
            &grid
        } else {
            &plain
        };
        if !eased && slot > 0 {
            speeds.extend_from_within(..ss.len() - 1);
        } else {
            speeds.extend(ss.windows(2).map(|pair| {
                let mid = (pair[0] + pair[1]) * 0.5;
                let i = lims.partition_point(|l| l.s0 <= mid).saturating_sub(1);
                (lims[i].v * 3.6) as f32
            }));
        }
        for &s in ss {
            let (px, py, th) = geom::pos_at(&f.pieces, s);
            let (ox, oy) = left_of(px, py, th, off(s).own_line_m(), scaled);
            pts.extend([ox, oy, geom::height_at(&f.vert, s)]);
        }
    }
    let end = f.pieces.last().map_or(dir, |p| p.th0 + p.k * p.plen);
    let c = circle.unwrap_or([f64::NAN; 3]);
    let mut out = vec![end, c[0], c[1], c[2], member as u8 as f64, speeds.len() as f64];
    out.extend(speeds.iter().map(|&v| v as f64));
    out.extend([1.0, f64::NAN, f.len, verts.len() as f64, f64::NAN]);
    vertex_rows(&f,&verts, &mut out, cap_v, old);
    out.extend(pts);
    out
}

/// A lead-in PI leaving (x, y) on heading `dir` towards `toward` (`lead_in`), or None when the
/// way to `toward` is already within the node's tolerance of the heading.
pub(super) fn lead_in_along(x: f64, y: f64, level: Lv, dir: f64, toward: (f64, f64), scaled: bool) -> Option<Pi> {
    lead_in_capped(x, y, level, dir, toward, scaled, R_CAP)
}

/// `lead_in_along` for a curve of up to `cap` (ground m; the drawing tool's design radius, T-817).
pub(super) fn lead_in_capped(x: f64, y: f64, level: Lv, dir: f64, toward: (f64, f64), scaled: bool, cap: f64) -> Option<Pi> {
    let (dx, dy) = (toward.0 - x, toward.1 - y);
    let dist = dx.hypot(dy);
    if dist < 1.0 {
        return None;
    }
    let delta = geom::wrap(dy.atan2(dx) - dir).abs();
    if delta < 0.002 {
        return None;
    }
    // The arc at the lead-in uses the whole first leg (auto radius, notes/T-008.md 1.2) as long
    // as its radius stays under the cap; 0.3 of the way keeps normal junctions unchanged, and when
    // that would force a tight curve (< HSR_MIN_RADIUS) it opens up to `lead_half_room` (L1 = L2 / 2; T-3353).
    let k = kk(scaled, y);
    let cap_d = cap * k * (delta / 2.0).tan();
    let d0 = cap_d.min(0.3 * dist).max(MIN_LEAD);
    let turn = (dist * delta.sin()).atan2(dist * delta.cos() - d0);
    let r0 = d0 / (turn / 2.0).tan();
    let d = if d0 < cap_d - 0.01 && r0 < 1.05 * HSR_MIN_RADIUS * k {
        cap_d.min(lead_half_room(dist, delta)).max(d0)
    } else {
        d0
    };
    Some(Pi::new(x + dir.cos() * d, y + dir.sin() * d, 0.0, level).quantised())
}

/// The speed limit of each segment `render_samples` draws, km/h: curves and (T-3027) ramps, as
/// `geom::limits` with `old` for track from before T-3027.
pub(super) fn render_speeds(pieces: &[geom::Piece], vert: &[[f64; 2]], cap: f64, old: bool) -> Vec<f32> {
    if pieces.is_empty() { return vec![]; }
    let lims = geom::limits(pieces, vert, old, cap);
    render_chainages(pieces, vert).windows(2).map(|pair| {
        let mid = (pair[0] + pair[1]) * 0.5;
        let i = lims.partition_point(|l| l.s0 <= mid).saturating_sub(1);
        (lims[i].v * 3.6) as f32
    }).collect()
}

/// The crossings a trial edit added or removed (an accepted edit), or the ones a refusal names,
/// as `preview_marks` rows (x, y, 0, tram tracks). The refusal's are the bad ones, with no trams.
pub(super) fn trial_crossings(r: &Result<EditResult, Vec<Issue>>) -> Vec<f64> {
    let mut out = vec![];
    match r {
        Ok(r) => r.dirty.crossings.iter().for_each(|c| out.extend([c[0], c[1], 0.0, c[2]])),
        Err(is) => is.iter().for_each(|i| {
            if let Issue::Crossing { x, y, overlap: false, .. } = i {
                out.extend([*x, *y, 0.0, 0.0]);
            }
        }),
    }
    out
}

/// Move `(x, y)` `off_m` ground metres left of heading `th` (scaled by `kk`).
pub(super) fn left_of(x: f64, y: f64, th: f64, off_m: f64, scaled: bool) -> (f64, f64) {
    if off_m == 0.0 {
        (x, y)
    } else {
        let k = off_m * kk(scaled, y);
        (x - th.sin() * k, y + th.cos() * k)
    }
}

pub(super) fn render_samples(pieces: &[geom::Piece], vert: &[[f64; 2]], out: &mut Vec<f64>) {
    for s in render_chainages(pieces, vert) {
        let (x, y, _) = geom::pos_at(pieces, s);
        out.extend([x, y, geom::height_at(vert, s)]);
    }
}

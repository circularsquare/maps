//! R6: a drawn stroke fitted as one line from the middle of the rails it leaves to the middle of those it meets.
//!
//! It takes `RailEnd`s and no `Network`, so no node's position can get into the fit.

use super::stroke::{end_leads, lead_in_capped, tangent_arc, tighten_leads};
use super::*;

/// How a stroke is laid between its ends.
pub(super) struct StrokeHow {
    pub scaled: bool,
    /// The widest curve its corners are laid out for, ground m.
    pub cap: f64,
    /// Beside track (T-1685): its corners already leave a node along the track, so only an end off its node gets a lead-in.
    pub beside: bool,
    /// One arc through the end (T-418).
    pub through: bool,
    /// T-2997: a street route's smallest curve, with which it turns onto the street, dropping corners inside the curve.
    pub street: Option<f64>,
}

pub(super) struct Stroke {
    /// Its points, as the pieces laid from it will have them.
    pub verts: Vec<Pi>,
    pub shift: [EndShift; 2],
    /// The clicked corners kept, and where in `verts` the first is.
    pub clicks: usize,
    pub first_click: usize,
    /// The circle of its arc (`tangent_arc`), if any.
    pub arc: Vec<f64>,
}

pub(super) fn fit_stroke(a: &RailEnd, b: &RailEnd, pis: Vec<Pi>, how: &StrokeHow) -> Result<Stroke, Issue> {
    let &StrokeHow { scaled, cap, .. } = how;
    let (pis, lead_a, lead_b) = match how.street.filter(|_| !pis.is_empty()) {
        Some(r_min) => tram_ends(a, b, pis, scaled, r_min, cap),
        None => {
            let plain = |r: &RailEnd, toward| lead_in(r, toward, scaled, cap).filter(|_| !how.beside || r.is_aside());
            let (la, lb) = end_leads(|t| plain(a, t), |t| plain(b, t), (a.x, a.y), (b.x, b.y), &pis);
            (pis, la, lb)
        }
    };
    let next = pis.first().map_or((b.x, b.y), |p| (p.x, p.y));
    let (mut corners, mut arc, mut has_lead_a) = (vec![], vec![], false);
    if let (true, Some(dir)) = (how.through, a.nearer_dir(next)) {
        let (got, circle) = tangent_arc(a.x, a.y, a.level, b.level, dir, next, scaled, cap);
        arc.extend(circle.into_iter().flatten());
        corners = got.map_err(|()| Issue::Geom { edge: u32::MAX, issue: GeomIssue::Reversal(1) })?;
    } else if let Some(p) = lead_a {
        corners.push(p);
        has_lead_a = true;
    }
    let first_click = corners.len() + 1;
    corners.extend_from_slice(&pis);
    corners.extend(lead_b);
    let line = |corners: &[Pi]| RailEnd::line(a, b, corners, scaled);
    let (_, mut verts) = line(&corners);
    tighten_leads(&mut verts, has_lead_a, lead_b.is_some(), cap, scaled);
    let made: Vec<usize> = (1..verts.len() - 1).collect();
    design_radii(&mut verts, &made, cap, scaled);
    let (shift, verts) = line(&verts[1..verts.len() - 1]);
    Ok(Stroke { verts, shift, clicks: pis.len(), first_click, arc })
}

/// A PI along a node's heading, so a new edge leaves the node the way its track runs (like a
/// turnout) and its first arc starts right at the node: on the main line's heading, a straight
/// would run on top of the main line (an overlap). `toward` is the next vertex of the route; of
/// the directions the node allows, the one nearer to it. None where the node has no track yet
/// or the route already leaves along the heading.
fn lead_in(r: &RailEnd, toward: (f64, f64), scaled: bool, cap: f64) -> Option<Pi> {
    lead_in_capped(r.x, r.y, r.level, r.nearer_dir(toward)?, toward, scaled, cap)
}

/// Street corners `tram_ends` may drop at each end of a route.
const TRAM_DROP: usize = 3;

/// T-2997: a street tram route's ends at track with a heading (`lead_in`): each lead-in at least long
/// enough for a curve of `r_min` from the heading onto the street, and the street corners next to an
/// end dropped where that curve has no room before them (the track then leaves the street there and
/// is priced as off it, `street_pieces`). The fewest corners dropped whose alignment fits; if none
/// does, the plain lead-ins, refused as before.
fn tram_ends(ra: &RailEnd, rb: &RailEnd, pis: Vec<Pi>, scaled: bool, r_min: f64, cap: f64) -> (Vec<Pi>, Option<Pi>, Option<Pi>) {
    let lead = |r: &RailEnd, toward: (f64, f64)| {
        let dir = r.nearer_dir(toward)?;
        let p = lead_in_capped(r.x, r.y, r.level, dir, toward, scaled, cap)?;
        // the shortest lead that leaves room for the smallest curve, a hair over: the curve at the
        // lead's end turns by more than the way to `toward` does from the node, so a few rounds
        let (r_k, d0) = (1.02 * r_min * kk(scaled, r.y), (p.x - r.x).hypot(p.y - r.y));
        let mut need = 0.0;
        for _ in 0..6 {
            let (lx, ly) = (r.x + dir.cos() * need, r.y + dir.sin() * need);
            let turn = geom::wrap((toward.1 - ly).atan2(toward.0 - lx) - dir).abs();
            need = r_k * (turn / 2.0).tan();
            if !need.is_finite() || need > (toward.0 - r.x).hypot(toward.1 - r.y) {
                return Some(p);
            }
        }
        Some(if need > d0 { Pi::new(r.x + dir.cos() * need, r.y + dir.sin() * need, 0.0, r.level).quantised() } else { p })
    };
    let n = pis.len();
    let (ha, hb) = (!ra.dirs.is_empty(), !rb.dirs.is_empty());
    for total in 0..=2 * TRAM_DROP {
        for da in 0..=total.min(TRAM_DROP) {
            let db = total - da;
            if db > TRAM_DROP || da + db > n || (da > 0 && !ha) || (db > 0 && !hb) {
                continue;
            }
            let rest = &pis[da..n - db];
            let (la, lb) = end_leads(|t| lead(ra, t), |t| lead(rb, t), (ra.x, ra.y), (rb.x, rb.y), rest);
            let corners: Vec<Pi> = la.into_iter().chain(rest.iter().copied()).chain(lb).collect();
            if geom::fit_min(&RailEnd::line(ra, rb, &corners, scaled).1, scaled, R_CAP, r_min).issues.is_empty() {
                return (rest.to_vec(), la, lb);
            }
        }
    }
    let (la, lb) = end_leads(|t| lead_in(ra, t, scaled, cap), |t| lead_in(rb, t, scaled, cap), (ra.x, ra.y), (rb.x, rb.y), &pis);
    (pis, la, lb)
}

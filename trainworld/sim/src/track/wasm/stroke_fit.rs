//! R6: a drawn stroke fitted as one line from the middle of the rails it leaves to the middle of those it meets.
//!
//! It takes `RailEnd`s and no `Network`, so no node's position can get into the fit.

use super::stroke::{end_leads, tangent_arc, tighten_leads, Lead, LeadHow};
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
    let (pis, [lead_a, lead_b]) = match how.street.filter(|_| !pis.is_empty()) {
        Some(r_min) => tram_ends(a, b, pis, scaled, r_min, cap),
        None => {
            let leads = rail_leads(a, b, &pis, |r| !how.beside || r.is_aside(), &LeadHow { scaled, cap, full: true, street: None, between: cap });
            (pis, leads)
        }
    };
    let next = pis.first().map_or((b.x, b.y), |p| (p.x, p.y));
    let (mut corners, mut arc, mut loose_a) = (vec![], vec![], false);
    if let (true, Some(dir)) = (how.through, a.nearer_dir(next)) {
        let (got, circle) = tangent_arc(a.x, a.y, a.level, b.level, dir, next, scaled, cap);
        arc.extend(circle.into_iter().flatten());
        corners = got.map_err(|()| Issue::Geom { edge: u32::MAX, issue: GeomIssue::Reversal(1) })?;
    } else if let Some(l) = lead_a {
        corners.push(l.p);
        loose_a = !l.full;
    }
    let first_click = corners.len() + 1;
    corners.extend_from_slice(&pis);
    corners.extend(lead_b.map(|l| l.p));
    let line = |corners: &[Pi]| RailEnd::line(a, b, corners, scaled);
    let (_, mut verts) = line(&corners);
    tighten_leads(&mut verts, loose_a, lead_b.is_some_and(|l| !l.full), cap, scaled);
    let made: Vec<usize> = (1..verts.len() - 1).collect();
    design_radii(&mut verts, &made, cap, scaled);
    let (shift, verts) = line(&verts[1..verts.len() - 1]);
    Ok(Stroke { verts, shift, clicks: pis.len(), first_click, arc })
}

/// The lead-ins of a stroke from `a` to `b` through `pis` (`end_leads`): a PI along a node's heading, so a new edge leaves
/// the node the way its track runs (like a turnout) and its first arc starts right at the node: on the main line's
/// heading, a straight would run on top of the main line (an overlap). Of the directions the node allows, the one nearer
/// to the next vertex of the route. None where the node has no track yet, where `gets` says so, or where the route
/// already leaves along the heading.
fn rail_leads(a: &RailEnd, b: &RailEnd, pis: &[Pi], gets: impl Fn(&RailEnd) -> bool, how: &LeadHow) -> [Option<Lead>; 2] {
    let dir = |r: &RailEnd, toward| r.nearer_dir(toward).filter(|_| gets(r));
    end_leads([&|t| dir(a, t), &|t| dir(b, t)], [a, b].map(|r| Pi::new(r.x, r.y, 0.0, r.level)), pis, how)
}

/// Street corners `tram_ends` may drop at each end of a route.
const TRAM_DROP: usize = 3;

/// T-2997: a street tram route's ends at track with a heading (`rail_leads`): each lead-in at least long
/// enough for a curve of `r_min` from the heading onto the street, and the street corners next to an
/// end dropped where that curve has no room before them (the track then leaves the street there and
/// is priced as off it, `street_pieces`). The fewest corners dropped whose alignment fits; if none
/// does, the plain lead-ins, refused as before.
fn tram_ends(ra: &RailEnd, rb: &RailEnd, pis: Vec<Pi>, scaled: bool, r_min: f64, cap: f64) -> (Vec<Pi>, [Option<Lead>; 2]) {
    let leads = |pis: &[Pi], street, full| rail_leads(ra, rb, pis, |_| true, &LeadHow { scaled, cap, full, street, between: cap });
    let n = pis.len();
    let (ha, hb) = (!ra.dirs.is_empty(), !rb.dirs.is_empty());
    for total in 0..=2 * TRAM_DROP {
        for da in 0..=total.min(TRAM_DROP) {
            let db = total - da;
            if db > TRAM_DROP || da + db > n || (da > 0 && !ha) || (db > 0 && !hb) {
                continue;
            }
            let rest = &pis[da..n - db];
            let [la, lb] = leads(rest, Some(r_min), false);
            let corners: Vec<Pi> = la.map(|l| l.p).into_iter().chain(rest.iter().copied()).chain(lb.map(|l| l.p)).collect();
            if geom::fit_min(&RailEnd::line(ra, rb, &corners, scaled).1, scaled, R_CAP, r_min).issues.is_empty() {
                // (a full curve doesn't decide which corners stay: with it, a tight one dropped otherwise could)
                return (rest.to_vec(), leads(rest, Some(r_min), true));
            }
        }
    }
    let plain = leads(&pis, None, true);
    (pis, plain)
}

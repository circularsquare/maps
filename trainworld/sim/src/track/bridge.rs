//! A segment drawn at ground level across water becomes a bridge by itself (T-656).
//!
//! The drawing keeps its corners; `over` gives it ramps. Each stretch over water is raised to level 1, by ramps that end
//! on land before the water and start on land after it. The preview and the edit both go through `over`, so they cannot
//! disagree.

use super::cost::{water_spans, WaterMask};
use super::geom::{self, Fit, Lv, Pi};
use super::heights::{self, LaidRamp, Line};
use super::params::*;

/// Level track kept between a ramp and the water's edge (or the track crossed), m: the mask is read every `WATER_STEP`.
pub const SHORE: f64 = WATER_STEP + 2.0;

/// There is no room on land for the ramps.
#[derive(Debug, PartialEq, Eq)]
pub struct NoRoom;

/// Which ends of `verts` are at level `top` already (T-1269: drawn on from an end a bridge left up), the vertices next to
/// them that the drawing tool gave their level included; the rest must be at `base`. None for any other levels, or none at
/// `base`.
fn ends_up(verts: &[Pi], [base, top]: [Lv; 2]) -> Option<[bool; 2]> {
    let a = verts.iter().take_while(|p| p.level == top).count();
    let b = verts.iter().rev().take_while(|p| p.level == top).count();
    (a + b < verts.len() && verts[a..verts.len() - b].iter().all(|p| p.level == base)).then_some([a > 0, b > 0])
}

/// The water along an alignment, as spans. `fine`: read four times as finely, for a route that is cut into many pieces
/// later, each checked with its own samples, which can catch a sliver of shore the whole route's samples stepped over
/// (the Hudson line, T-1187).
pub fn water(mask: &dyn WaterMask, f: &Fit, fine: bool) -> Vec<[f64; 2]> {
    if mask.is_empty() {
        return vec![];
    }
    if fine {
        return fine_spans(f, mask);
    }
    let mut wet = vec![];
    water_spans(f.len, |s| { let (x, y, _) = geom::pos_at(&f.pieces, s); (x, y) }, mask, &mut wet);
    wet
}

fn fine_spans(f: &Fit, mask: &dyn WaterMask) -> Vec<[f64; 2]> {
    let mut wet = vec![];
    let step = WATER_STEP / 4.0;
    let n = (f.len / step).ceil().max(1.0) as usize;
    let mut open: Option<f64> = None;
    for j in 0..=n {
        let s = (j as f64 * f.len / n as f64).min(f.len);
        let (x, y, _) = geom::pos_at(&f.pieces, s);
        match (mask.is_water(x, y), open) {
            (true, None) => open = Some((s - step).max(0.0)),
            (false, Some(s0)) => {
                wet.push([s0, s]);
                open = None;
            }
            _ => {}
        }
    }
    if let Some(s0) = open {
        wet.push([s0, f.len]);
    }
    wet
}

/// The drawing `verts` (fitted: `f`), at level `base`, an end perhaps at level `top` next to it, taken to `top` over each
/// of the chainage spans `wet` (in order): a bridge over water, or a ramp over or under track (T-1615). Each ramp is as
/// long as the track being laid wants (`geom::ramps`), or as long as there is room for at the first or last crossing, down
/// to `least`. Ok(None) where nothing needs doing: no span, any other level, or
/// an alignment that is invalid anyway. An end at `top` already stays there up to the first span, or leaves it at once
/// where there is room to come back before it. `lift`: an end that is a new node, not track already there, may stay at
/// `top` with no ramp on its side: in a span (T-1269), or where its full ramp has no room (T-2414, T-7912).
pub fn over(f: &Fit, verts: &[Pi], wet: &[[f64; 2]], [base, top]: [Lv; 2], lift: [bool; 2], least: f64) -> Result<Option<Line>, NoRoom> {
    if wet.is_empty() || !f.issues.is_empty() || f.pieces.is_empty() {
        return Ok(None);
    }
    let Some(fixed) = ends_up(verts, [base, top]) else { return Ok(None) };
    let ramp = geom::ramps().per_level;
    let least = least.min(ramp);
    // The stretch each bridge must cover. Two close together share one, since there is not room for the ramp down and the
    // ramp up between them. An end up already is a stretch of its own (no shore).
    let mut zones: Vec<[f64; 2]> = vec![];
    if fixed[0] {
        zones.push([0.0, 0.0]);
    }
    for w in wet {
        let z = [w[0] - SHORE, w[1] + SHORE];
        match zones.last_mut() {
            Some(last) if last[1] > 0.0 && z[0] - last[1] < 2.0 * ramp + 2.0 * SHORE => last[1] = last[1].max(z[1]),
            _ => zones.push(z),
        }
    }
    if fixed[1] {
        zones.push([f.len, f.len]);
    }
    let ends = [fixed[0] || lift[0] && wet[0][0] <= 1e-6, fixed[1] || lift[1] && wet[wet.len() - 1][1] >= f.len - 1e-6];
    let (from, ramps) = lay(&zones, f.len, ramp, least, [base, top], ends, lift).ok_or(NoRoom)?;
    let line = Line { v: geom::corners(verts), from, ramps };
    high_over(&line, f.len, wet, [base, top]).then_some(Some(line)).ok_or(NoRoom)
}

/// The ramps for `zones` (the stretches that must be up, in order) and the level they start from:
/// each right beside its stretch (T-2414), `ramp` m long where it fits. `ends`: which ends are up. Where the full ramp
/// has no room: between two stretches, the bridge carries on over the land to the second; at an end that is a new node
/// (`lift`), that end stays up; else at the first or last stretch, as long as there is room for, down to `least`.
fn lay(zones: &[[f64; 2]], len: f64, ramp: f64, least: f64, [base, top]: [Lv; 2], ends: [bool; 2], lift: [bool; 2]) -> Option<(Lv, Vec<LaidRamp>)> {
    let mut from = if ends[0] { top } else { base };
    let mut ramps: Vec<LaidRamp> = vec![];
    for (i, z) in zones.iter().enumerate() {
        if heights::end_level(from, &ramps) == base {
            // (a ramp down before this stretch left room for this one)
            if z[0] - ramp >= -1e-9 {
                ramps.push(LaidRamp::new(z[0] - ramp, z[0], top));
            } else if lift[0] {
                from = top;
            } else if z[0] >= least - 1e-9 {
                ramps.push(LaidRamp::new(0.0, z[0], top));
            } else {
                return None;
            }
        }
        let down = LaidRamp::new(z[1], z[1] + ramp, base);
        match zones.get(i + 1) {
            Some(next) if z[1] + ramp <= next[0] - ramp => ramps.push(down),
            Some(_) => {}
            None if ends[1] => {}
            None if z[1] + ramp <= len + 1e-9 => ramps.push(down),
            None if lift[1] => {}
            None if len - z[1] >= least - 1e-9 => ramps.push(LaidRamp::new(z[1], len, base)),
            None => return None,
        }
    }
    Some((from, ramps))
}

/// The track is at `top` over all of `wet`.
fn high_over(line: &Line, len: f64, wet: &[[f64; 2]], [base, top]: [Lv; 2]) -> bool {
    let vert = heights::vert(line.from, &line.ramps, len);
    let least = (top.m() - base.m()).abs() - 0.01;
    let high = |s: f64| (geom::height_at(&vert, s) - base.m()).abs() >= least;
    wet.iter().all(|w| {
        let mut s = w[0];
        while s <= w[1] {
            if !high(s) {
                return false;
            }
            s += WATER_STEP / 2.0;
        }
        high(w[1])
    })
}

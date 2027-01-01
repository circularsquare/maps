//! Alignment geometry (SPEC 6.1, notes/T-008.md 1-2): points of intersection (PIs) with a circular
//! arc fitted at each, straights between. A drawing's PIs have levels, its ramps centred between two of different
//! levels; laid track has `Corner`s, which have none, and stores its ramps (heights.rs).
//!
//! Coordinates are the game frame's plane metres, x east and y north (frame.rs). Headings are
//! radians counter-clockwise from east. Curvature `k` is signed: positive turns left.
//!
//! **Plane and ground (T-306).** In the legacy and conic frames a plane metre is taken as a ground
//! metre. In the Mercator frame it is not (`k = cosh(y / R)` plane metres per ground metre), so
//! each piece keeps both: `plen`, `x0`, `y0`, `k` are plane geometry, and `s0`, `len` are ground
//! metres. Chainage `s` everywhere outside this file and cross.rs is ground metres; `at` takes a
//! ground offset and maps it to the plane. A straight is a rhumb line, whose ground length is
//! exact in closed form (`rhumb_plane`, `rhumb_ground`); an arc's ground length is Simpson's rule
//! on `1 / k` over its ends and middle (centimetres on a 10 km curve), mapped linearly. In the
//! unscaled frames `g` is exactly 1 and every result is bit-identical to before.

use super::frame::{merc_k, near_x};
pub use super::lv::Lv;
use super::params::*;
use std::f64::consts::PI;

/// Plane distance along a rhumb line (a Mercator straight) starting at latitude `lat0` (radians)
/// with plane heading sine `u`, for a ground distance `s`. Stable for any `u`, including 0.
pub fn rhumb_plane(lat0: f64, u: f64, s: f64) -> f64 {
    let a = s * u / (2.0 * EARTH_R);
    let q = if a.abs() < 1e-12 { s / (2.0 * EARTH_R) } else { a.sin() / u };
    let lat1 = lat0 + s * u / EARTH_R;
    let c = 2.0 * ((lat0 + lat1) / 2.0).cos() * q / (1.0 - lat0.sin() * lat1.sin());
    let z = c * u;
    let h = if z.abs() < 1e-8 { 1.0 + z * z / 3.0 } else { z.atanh() / z };
    EARTH_R * c * h
}

/// Ground distance along a rhumb line starting at plane `y0` with plane heading sine `u`, for a
/// plane distance `d`. The inverse of `rhumb_plane`.
pub fn rhumb_ground(y0: f64, u: f64, d: f64) -> f64 {
    let y1 = y0 + d * u;
    let a = d * u / (2.0 * EARTH_R);
    let p = if a.abs() < 1e-12 { d / (2.0 * EARTH_R) } else { a.sinh() / u };
    let (sa, sb) = ((y0 / EARTH_R).sinh(), (y1 / EARTH_R).sinh());
    let e = 2.0 * ((y0 + y1) / (2.0 * EARTH_R)).cosh() * p / (1.0 + sa * sb);
    let w = e * u;
    let h = if w.abs() < 1e-8 { 1.0 - w * w / 3.0 } else { w.atan() / w };
    EARTH_R * e * h
}

/// A vertex of a drawing: an end node or a PI. `radius` 0 = auto; ignored at the ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pi {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
    pub level: Lv,
}

impl Pi {
    pub fn new(x: f64, y: f64, radius: f64, level: Lv) -> Pi {
        Pi { x, y, radius, level }
    }
    /// The same PI on the placement grid.
    pub fn quantised(self) -> Pi {
        Pi { x: quant(self.x), y: quant(self.y), radius: if self.radius > 0.0 { quant(self.radius) } else { 0.0 }, level: self.level }
    }
}

/// A vertex of laid track: a `Pi` without a level, since its heights are stored beside it (`heights::LaidRamp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corner {
    pub x: f64,
    pub y: f64,
    pub radius: f64,
}

impl Corner {
    pub fn new(x: f64, y: f64, radius: f64) -> Corner {
        Corner { x, y, radius }
    }
    pub fn at(self, level: Lv) -> Pi {
        Pi::new(self.x, self.y, self.radius, level)
    }
}

/// What the shape of an alignment is fitted from.
pub trait Vertex: Copy {
    fn corner(self) -> Corner;
    fn with_radius(self, radius: f64) -> Self;
}

impl Vertex for Corner {
    fn corner(self) -> Corner {
        self
    }
    fn with_radius(self, radius: f64) -> Self {
        Corner { radius, ..self }
    }
}

impl Vertex for Pi {
    fn corner(self) -> Corner {
        Corner::new(self.x, self.y, self.radius)
    }
    fn with_radius(self, radius: f64) -> Self {
        Pi { radius, ..self }
    }
}

/// The corners of a drawing.
pub fn corners(v: &[Pi]) -> Vec<Corner> {
    v.iter().map(|p| p.corner()).collect()
}

/// One straight (`k` = 0) or circular arc, `s0` = chainage of its start along the edge (ground
/// metres), `len` its ground length, `plen` its plane length (equal in the unscaled frames).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Piece {
    pub s0: f64,
    pub len: f64,
    pub x0: f64,
    pub y0: f64,
    pub th0: f64,
    /// Plane curvature, per plane metre.
    pub k: f64,
    pub plen: f64,
    /// Plane metres per ground metre over the piece (`plen / len`); exactly 1 when unscaled.
    pub g: f64,
    /// A Mercator straight: plane and ground distances are related by the rhumb line from
    /// latitude `lat0` (radians), not by `g`.
    pub rhumb: bool,
    pub lat0: f64,
}

#[cfg(test)]
thread_local! {
    pub(super) static POSITIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Piece {
    /// Plane distance for a ground offset `ds` into the piece.
    #[inline]
    pub fn plane_d(&self, ds: f64) -> f64 {
        if self.rhumb {
            rhumb_plane(self.lat0, self.th0.sin(), ds)
        } else if self.g == 1.0 {
            ds
        } else {
            ds * self.g
        }
    }
    /// Ground offset for a plane distance `d` into the piece.
    #[inline]
    pub fn ground_s(&self, d: f64) -> f64 {
        if self.rhumb {
            rhumb_ground(self.y0, self.th0.sin(), d)
        } else if self.g == 1.0 {
            d
        } else {
            d / self.g
        }
    }
    /// Position and heading `ds` ground metres into the piece.
    #[inline]
    pub fn at(&self, ds: f64) -> (f64, f64, f64) {
        #[cfg(test)]
        POSITIONS.set(POSITIONS.get() + 1);
        self.at_plane(self.plane_d(ds))
    }
    /// Position and heading `d` plane metres into the piece.
    #[inline]
    pub fn at_plane(&self, d: f64) -> (f64, f64, f64) {
        let th = self.th0 + self.k * d;
        if self.k == 0.0 {
            (self.x0 + d * self.th0.cos(), self.y0 + d * self.th0.sin(), th)
        } else {
            (self.x0 + (th.sin() - self.th0.sin()) / self.k, self.y0 - (th.cos() - self.th0.cos()) / self.k, th)
        }
    }
    pub fn end(&self) -> (f64, f64, f64) {
        self.at_plane(self.plen)
    }
    /// Radius in the plane (geometry).
    pub fn radius(&self) -> f64 {
        if self.k == 0.0 {
            f64::INFINITY
        } else {
            1.0 / self.k.abs()
        }
    }
    /// Mean ground radius for speed and display.
    pub fn ground_radius(&self) -> f64 {
        if self.g == 1.0 {
            self.radius()
        } else {
            self.radius() / self.g
        }
    }
    /// A stored radius must use the scale at the cut arc's middle, where fit_capped reads it.
    pub fn scale_mid(&self, ds0: f64, ds1: f64, scaled: bool) -> f64 {
        if scaled { merc_k(self.at((ds0 + ds1) / 2.0).1) } else { 1.0 }
    }
    /// How far an arc turns the track, rad (0 on a straight).
    pub fn turn(&self) -> f64 {
        (self.k * self.plen).abs()
    }
    /// The curve's own speed limit, uncapped (infinite on a straight); trains take the lowest of
    /// it, the track's cap and their top speed (T-817). T-3883: an arc turning less than
    /// `MIN_TURN` is a straight's vertex off the millimetre grid, and holds no train.
    pub fn v_curve(&self) -> f64 {
        if self.k == 0.0 || self.turn() < MIN_TURN {
            f64::INFINITY
        } else {
            (A_LAT * self.ground_radius()).sqrt()
        }
    }
    /// Curve speed limit, capped at an ordinary train's top speed (SPEC 6.1).
    pub fn v_limit(&self) -> f64 {
        if self.k == 0.0 {
            V_TOP
        } else {
            curve_speed(self.ground_radius())
        }
    }
    /// Centre of an arc.
    pub fn center(&self) -> (f64, f64) {
        (self.x0 - self.th0.sin() / self.k, self.y0 + self.th0.cos() / self.k)
    }
    /// Bounding box `[xmin, ymin, xmax, ymax]` of the part `[d0, d1]` (plane metres) of the
    /// piece, exact.
    pub fn bbox_part(&self, d0: f64, d1: f64) -> [f64; 4] {
        let (xa, ya, tha) = self.at_plane(d0);
        let (xb, yb, thb) = self.at_plane(d1);
        let mut b = [xa.min(xb), ya.min(yb), xa.max(xb), ya.max(yb)];
        if self.k != 0.0 {
            // Extremes of a circle are where the heading is a multiple of pi/2.
            let (lo, hi) = if tha < thb { (tha, thb) } else { (thb, tha) };
            let mut j = (lo / (PI / 2.0)).ceil() as i64;
            while (j as f64) * (PI / 2.0) <= hi {
                let (x, y, _) = self.at_plane(((j as f64) * (PI / 2.0) - self.th0) / self.k);
                b[0] = b[0].min(x);
                b[1] = b[1].min(y);
                b[2] = b[2].max(x);
                b[3] = b[3].max(y);
                j += 1;
            }
        }
        b
    }
    pub fn bbox(&self) -> [f64; 4] {
        self.bbox_part(0.0, self.plen)
    }
}

/// `v = sqrt(a_lat R)`, capped at the top speed.
pub fn curve_speed(radius: f64) -> f64 {
    (A_LAT * radius).sqrt().min(V_TOP)
}

/// T-3974, T-3976: the radius of an S of two equal curves moving a track `d` m sideways over `l` m: (l^2 + d^2) / 4d.
pub fn s_radius(l: f64, d: f64) -> f64 {
    (l * l + d * d) / (4.0 * d)
}

/// T-3976: the length of the S `s_radius` describes that moving a track `d` m sideways allows `v` m/s.
pub fn s_len(d: f64, v: f64) -> f64 {
    let r = v * v / A_LAT;
    (4.0 * d * r - d * d).max(0.0).sqrt()
}

/// T-4940: the speed an S `l` m long moving a track `d` m sideways allows, m/s: `s_len` the other way round (not capped
/// at the top speed, as `curve_speed` is).
pub fn s_speed(l: f64, d: f64) -> f64 {
    (A_LAT * s_radius(l, d)).sqrt()
}

/// Wrap an angle to (-pi, pi].
pub fn wrap(a: f64) -> f64 {
    let mut a = a % (2.0 * PI);
    if a <= -PI {
        a += 2.0 * PI;
    } else if a > PI {
        a -= 2.0 * PI;
    }
    a
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomIssue {
    /// Two consecutive vertices at the same place (index of the leg).
    ZeroLeg(usize),
    /// The alignment turns back on itself at this vertex.
    Reversal(usize),
    /// The arc at this vertex is under the minimum radius.
    RadiusTooSmall(usize),
    /// The ramp on this leg is longer than the leg (leg index, shortest ramp per level in m).
    RampTooShort(usize, u16),
    /// A vertex level outside the levels its kind may use.
    LevelRange(usize),
}

impl GeomIssue {
    /// The same thing wrong, wherever on the line.
    pub fn same_kind(self, other: Self) -> bool {
        match (self, other) {
            (Self::RampTooShort(_, a), Self::RampTooShort(_, b)) => a == b,
            _ => std::mem::discriminant(&self) == std::mem::discriminant(&other),
        }
    }
}

/// A fitted alignment.
#[derive(Clone, Debug, Default)]
pub struct Fit {
    pub pieces: Vec<Piece>,
    /// Chainage of each vertex: 0 and `len` at the ends, the arc midpoint at a PI.
    pub vert_s: Vec<f64>,
    /// Radius actually used at each vertex (0 where there is no arc).
    pub radius: Vec<f64>,
    /// Tangent length at each vertex.
    pub tangent: Vec<f64>,
    pub len: f64,
    /// Per piece: the leg it lies on (a straight, leg i joins vertex i and i+1) or the vertex
    /// whose arc it is.
    pub piece_at_vertex: Vec<u32>,
    /// Height breakpoints `(s, z)`, piecewise linear.
    pub vert: Vec<[f64; 2]>,
    pub issues: Vec<GeomIssue>,
    /// Vertices whose set radius had no room in its legs and was narrowed to fit (T-1895).
    pub clamped: Vec<usize>,
}

/// Fit arcs at the interior vertices of `v` (`v[0]` and the last are the end nodes) and lay the
/// ramps. Never fails: problems are listed in `issues`, and the geometry is still produced (with a
/// clamped straight where an arc does not fit) so the drawing tool can show it red.
pub fn fit(v: &[Pi]) -> Fit {
    fit_in(v, false)
}

/// `fit` in a frame whose plane metres are not ground metres (`scaled`, the Mercator frame): a
/// vertex's radius is in ground metres and becomes `radius * k` in the plane, the radius cap,
/// the minimum radius and the fit tolerance likewise, and every piece gets its ground length.
/// `Fit::radius` is the ground radius. Unscaled, this is the original fit, bit for bit.
pub fn fit_in(v: &[Pi], scaled: bool) -> Fit {
    fit_capped(v, scaled, R_CAP)
}

/// `fit_in` with the auto radius capped at `cap` (ground m) rather than `R_CAP`: what the drawing
/// tool's corners would take at a design speed above 160 (T-817).
pub fn fit_capped(v: &[Pi], scaled: bool, cap: f64) -> Fit {
    let mut f = fit_shape(v, scaled, cap);
    if v.len() >= 2 {
        f.issues.extend(v.iter().enumerate().filter(|(_, p)| p.level < Lv::MIN || p.level > Lv::MAX).map(|(i, _)| GeomIssue::LevelRange(i)));
        f.vert = vertical(v, &f.vert_s, &mut f.issues);
    }
    f
}

/// The shape alone, with no heights (`Fit::vert` empty): laid track's come from its ramps (`heights::Line`).
pub fn fit_shape<V: Vertex>(v: &[V], scaled: bool, cap: f64) -> Fit {
    let v: Vec<Corner> = v.iter().map(|p| p.corner()).collect();
    let v = &v[..];
    let n = v.len();
    let kv = |i: usize| if scaled { merc_k(v[i].y) } else { 1.0 };
    let mut f = Fit { vert_s: vec![0.0; n], radius: vec![0.0; n], tangent: vec![0.0; n], ..Default::default() };
    if n < 2 {
        return f;
    }
    let mut leg_len = vec![0.0; n - 1];
    let mut leg_th = vec![0.0; n - 1];
    let mut zero = false;
    for i in 0..n - 1 {
        let (dx, dy) = (v[i + 1].x - v[i].x, v[i + 1].y - v[i].y);
        leg_len[i] = dx.hypot(dy);
        leg_th[i] = dy.atan2(dx);
        if leg_len[i] < 1e-6 {
            f.issues.push(GeomIssue::ZeroLeg(i));
            zero = true;
        }
    }
    let mut delta = vec![0.0; n];
    // Plane radius at each vertex (f.radius holds the ground one).
    let mut rp = vec![0.0; n];
    // The arc midpoint lies inside the corner along the bisector, even when a leg limits the radius.
    let mid_dy = |i: usize, d: f64| {
        let (bx, by) = (leg_th[i].cos() - leg_th[i - 1].cos(), leg_th[i].sin() - leg_th[i - 1].sin());
        let ey = by / bx.hypot(by);
        (1.0 / (d.abs() / 2.0).cos() - 1.0) * ey
    };
    // the scale each vertex's radius was taken at
    let mut ks = vec![1.0; n];
    if !zero {
        for i in 1..n - 1 {
            let d = wrap(leg_th[i] - leg_th[i - 1]);
            if d.abs() < 1e-9 {
                continue;
            }
            if d.abs() > PI - 1e-6 {
                f.issues.push(GeomIssue::Reversal(i));
                continue;
            }
            let t = (d.abs() / 2.0).tan();
            let avail_in = if i == 1 { leg_len[0] } else { leg_len[i - 1] / 2.0 };
            let avail_out = if i == n - 2 { leg_len[i] } else { leg_len[i] / 2.0 };
            let pick = |k: f64| if v[i].radius > 0.0 { v[i].radius * k } else { (avail_in.min(avail_out) / t).min(cap * k) };
            let mut k = kv(i);
            if scaled {
                // The scale where the arc is, not at the PI: its middle lies `r (sec(d/2) - 1)`
                // inside the corner, a kilometre or more on a wide turn (0.02% of k per km at
                // London). Two rounds settle it.
                let dy = mid_dy(i, d);
                for _ in 0..2 {
                    k = merc_k(v[i].y + pick(k) * dy);
                }
            }
            let r = pick(k);
            delta[i] = d;
            rp[i] = r;
            ks[i] = k;
            f.radius[i] = if scaled { r / k } else { r };
            f.tangent[i] = r * t;
        }
        // T-1895: a set radius is the widest the corner may take. Where its legs have no room for
        // it, it takes what they have: all of a leg it shares with an end, what an auto corner
        // leaves, or a share in proportion between two set corners.
        let set = |j: usize| v[j].radius > 0.0 && j > 0 && j < n - 1;
        let t0 = f.tangent.clone();
        for i in 0..n - 1 {
            let tol = if scaled { FIT_TOL * kv(i) } else { FIT_TOL };
            if t0[i] + t0[i + 1] <= leg_len[i] + tol {
                continue;
            }
            for (j, o) in [(i, i + 1), (i + 1, i)] {
                if set(j) {
                    let cap = if set(o) { leg_len[i] * t0[j] / (t0[j] + t0[o]) } else { leg_len[i] - t0[o] };
                    f.tangent[j] = f.tangent[j].min(cap.max(0.0));
                }
            }
        }
        for j in 1..n - 1 {
            if f.tangent[j] < t0[j] {
                rp[j] = f.tangent[j] / (delta[j].abs() / 2.0).tan();
                if scaled {
                    ks[j] = merc_k(v[j].y + rp[j] * mid_dy(j, delta[j]));
                }
                f.radius[j] = rp[j] / ks[j];
                f.clamped.push(j);
            }
            if delta[j] != 0.0 && rp[j] < (MIN_RADIUS - 1e-6) * ks[j] {
                f.issues.push(GeomIssue::RadiusTooSmall(j));
            }
        }
    }
    let mut s = 0.0;
    for i in 0..n - 1 {
        let (c, sn) = (leg_th[i].cos(), leg_th[i].sin());
        let (t0, t1) = (f.tangent[i], f.tangent[i + 1]);
        let straight = (leg_len[i] - t0 - t1).max(0.0);
        if straight > 1e-9 {
            let (x0, y0) = (v[i].x + t0 * c, v[i].y + t0 * sn);
            let mut p = Piece { s0: s, len: straight, x0, y0, th0: leg_th[i], k: 0.0, plen: straight, g: 1.0, rhumb: false, lat0: 0.0 };
            if scaled {
                p.rhumb = true;
                p.lat0 = (y0 / EARTH_R).sinh().atan();
                p.len = rhumb_ground(y0, sn, straight);
                p.g = straight / p.len;
            }
            f.pieces.push(p);
            f.piece_at_vertex.push(i as u32);
            s += p.len;
        }
        if i + 1 < n - 1 {
            if f.radius[i + 1] > 0.0 {
                let r = rp[i + 1];
                let alen = r * delta[i + 1].abs();
                let mut p = Piece {
                    s0: s,
                    len: alen,
                    x0: v[i + 1].x - t1 * c,
                    y0: v[i + 1].y - t1 * sn,
                    th0: leg_th[i],
                    k: delta[i + 1].signum() / r,
                    plen: alen,
                    g: 1.0,
                    rhumb: false,
                    lat0: 0.0,
                };
                if scaled {
                    // Simpson's rule on 1 / k over the arc's ends and middle.
                    let inv = |d: f64| 1.0 / merc_k(p.at_plane(d).1);
                    p.len = alen / 6.0 * (inv(0.0) + 4.0 * inv(alen / 2.0) + inv(alen));
                    p.g = alen / p.len;
                }
                f.pieces.push(p);
                f.piece_at_vertex.push(i as u32 + 1);
                f.vert_s[i + 1] = s + p.len / 2.0;
                s += p.len;
            } else {
                f.vert_s[i + 1] = s;
            }
        }
    }
    f.vert_s[n - 1] = s;
    f.len = s;
    f
}

/// `fit_capped` for track whose smallest radius is `r_min` (T-2927: a tram kind's 15 m; T-3082:
/// high-speed track's 50 m): a curve of `r_min` up to `MIN_RADIUS` is no `RadiusTooSmall`, and a
/// curve under `r_min` above `MIN_RADIUS` is one.
pub fn fit_min(v: &[Pi], scaled: bool, cap: f64, r_min: f64) -> Fit {
    at_least(fit_capped(v, scaled, cap), r_min)
}

/// `f` judged by the smallest radius `r_min`, as `fit_min` says.
pub fn at_least(mut f: Fit, r_min: f64) -> Fit {
    if r_min < MIN_RADIUS {
        let radius = &f.radius;
        f.issues.retain(|g| !matches!(*g, GeomIssue::RadiusTooSmall(j) if radius[j] >= r_min - 1e-6));
    } else if r_min > MIN_RADIUS {
        for j in 1..f.radius.len().saturating_sub(1) {
            if f.radius[j] > 0.0 && f.radius[j] < r_min - 1e-6 && !f.issues.contains(&GeomIssue::RadiusTooSmall(j)) {
                f.issues.push(GeomIssue::RadiusTooSmall(j));
            }
        }
    }
    f
}

/// T-817: the auto corners of `verts` named in `made`, laid out for the design radius `cap`, get their radius set, since
/// every later fit takes an auto corner up to `R_CAP`. One with room for the cap's own curve gets the cap; at a cap
/// above `R_CAP`, one with less gets what it has room for, if that is above `R_CAP` too, floored to the millimetre and
/// eased where the scale at the arc's middle leaves it a hair too long for its legs.
pub fn design_radii<V: Vertex>(verts: &mut [V], made: &[usize], cap: f64, scaled: bool) {
    if cap == R_CAP || made.is_empty() {
        return;
    }
    let f = fit_shape(verts, scaled, cap);
    let mut set = vec![];
    for &i in made {
        let (c, r) = (verts[i].corner(), f.radius[i]);
        if c.radius != 0.0 || r == 0.0 {
            continue;
        }
        // T-8144: a leg rounded to the grid, or moved onto the rails it leaves, is a hair short for the curve it was
        // laid for. Half the overrun the fit allows a set radius, as two corners can share a leg.
        let lacks = f.tangent[i] * (cap / r - 1.0);
        let room = lacks <= FIT_TOL / 2.0 * if scaled { merc_k(c.y) } else { 1.0 };
        if room || r > R_CAP {
            verts[i] = verts[i].with_radius(floor_mm(if room { cap } else { r }));
            set.push(i);
        }
    }
    for _ in 0..4 {
        let over: Vec<usize> = fit_shape(verts, scaled, R_CAP).clamped.into_iter().filter(|j| set.contains(j)).collect();
        if over.is_empty() {
            break;
        }
        for j in over {
            verts[j] = verts[j].with_radius(quant(verts[j].corner().radius * (1.0 - 1e-4)));
        }
    }
}

/// T-3027: how long the ramps of the alignment being fitted are. A piece of track keeps the length
/// it was drawn with (`EdgeData::ramp`); the drawing tool's follows its target speed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramps {
    /// The ramp per level aimed for, m.
    pub per_level: f64,
    /// The shortest per level it may take where its legs have no room for that, m.
    pub floor: f64,
    /// Track from before T-3027, whose 200 m ramps have no speed limit (so no line got slower).
    pub old: bool,
}

impl Ramps {
    /// Any fit that names no track: 200 m a level, no shorter, as before T-3027.
    pub const PLAIN: Ramps = Ramps { per_level: RAMP_PER_LEVEL, floor: RAMP_PER_LEVEL, old: true };

    /// A piece's ramps from its stored length per level (0: before T-3027) and its kind.
    pub fn of(ramp: u16, kind: TrackKind) -> Ramps {
        let floor = kind.spec().ramp_floor;
        if ramp == 0 {
            Ramps { per_level: RAMP_PER_LEVEL, floor: floor.min(RAMP_PER_LEVEL), old: true }
        } else {
            Ramps { per_level: ramp as f64, floor: floor.min(ramp as f64), old: false }
        }
    }

    /// Exactly `per_level` m a level, as a planner that places its ramps by that length wants.
    pub fn exact(per_level: f64) -> Ramps {
        Ramps { per_level, floor: per_level, old: false }
    }
}

thread_local! {
    static RAMPS: std::cell::Cell<Ramps> = const { std::cell::Cell::new(Ramps::PLAIN) };
}

/// `f` with every fit inside it laying ramps as `r` says (`ramps`).
pub fn with_ramps<T>(r: Ramps, f: impl FnOnce() -> T) -> T {
    let was = RAMPS.with(|c| c.replace(r));
    let out = f();
    RAMPS.with(|c| c.set(was));
    out
}

/// `with_ramps` until the value this returns is dropped.
#[must_use]
pub struct RampsScope(Ramps);

pub fn ramps_scope(r: Ramps) -> RampsScope {
    RampsScope(RAMPS.with(|c| c.replace(r)))
}

impl Drop for RampsScope {
    fn drop(&mut self) {
        RAMPS.with(|c| c.set(self.0));
    }
}

/// The ramps fits lay now (`with_ramps`); `Ramps::PLAIN` outside any.
pub fn ramps() -> Ramps {
    RAMPS.with(|c| c.get())
}

/// T-3027: the speed limit of a ramp `per_level` m long per level, m/s; none on old track's ramps
/// of the 200 m they were built with.
pub fn ramp_speed(per_level: f64, old: bool) -> f64 {
    if old && per_level >= RAMP_PER_LEVEL - 1e-3 {
        f64::INFINITY
    } else {
        RAMP_KMH_PER_M * per_level / 3.6
    }
}

/// One stretch of an alignment at one speed limit, m/s: a piece's curve speed capped, or lower
/// where a ramp is (`ramp`). `piece` is the piece it lies on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limit {
    pub s0: f64,
    pub s1: f64,
    pub v: f64,
    pub ramp: bool,
    pub piece: usize,
}

/// The ramps of height breakpoints `vert`: start, end and length per level.
pub fn ramp_spans(vert: &[[f64; 2]]) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
    vert.windows(2).filter(|w| w[0][1] != w[1][1] && w[1][0] - w[0][0] > 1e-6).map(|w| (w[0][0], w[1][0], (w[1][0] - w[0][0]) * LEVEL_H / (w[1][1] - w[0][1]).abs()))
}

/// The ramps of `vert` that have a speed limit: start, end and limit, m/s (`ramp_speed`).
pub fn ramp_limits(vert: &[[f64; 2]], old: bool) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
    ramp_spans(vert).map(move |(a, b, l)| (a, b, ramp_speed(l, old))).filter(|r| r.2.is_finite())
}

/// A stretch at a ramp's limit shorter than this (m) is none a train could reach: a hair of straight
/// between the arcs of a curve split into corners (`ramp_stretches`).
pub const RAMP_STRETCH_MIN_M: f64 = 10.0;

/// The stretches of `lims` where a ramp is the lowest limit, a run of them at one speed as one, at
/// least `RAMP_STRETCH_MIN_M` long: start, end, m/s. A ramp under a slower curve has none there.
pub fn ramp_stretches(lims: &[Limit]) -> Vec<(f64, f64, f64)> {
    let mut out: Vec<(f64, f64, f64)> = vec![];
    let mut joined = false;
    for l in lims {
        if !l.ramp {
            joined = false;
            continue;
        }
        match out.last_mut() {
            Some(r) if joined && r.2 == l.v => r.1 = l.s1,
            _ => out.push((l.s0, l.s1, l.v)),
        }
        joined = true;
    }
    out.retain(|r| r.1 - r.0 >= RAMP_STRETCH_MIN_M);
    out
}

/// The speed limits along an alignment, in order from its start and covering it: each piece's
/// curve speed capped at `cap`, and a ramp's (`ramp_speed`) where that is lower (T-3027).
pub fn limits(pieces: &[Piece], vert: &[[f64; 2]], old: bool, cap: f64) -> Vec<Limit> {
    let ramps: Vec<(f64, f64, f64)> = ramp_limits(vert, old).filter(|r| r.2 < cap).collect();
    let mut out = Vec::with_capacity(pieces.len() + 2 * ramps.len());
    for (j, p) in pieces.iter().enumerate() {
        let v = p.v_curve().min(cap);
        let (s0, s1) = (p.s0, p.s0 + p.len);
        let mut s = s0;
        for &(a, b, vr) in ramps.iter().filter(|r| r.1 > s0 + 1e-9 && r.0 < s1 - 1e-9) {
            if vr >= v {
                continue;
            }
            let (a, b) = (a.max(s), b.min(s1));
            if a > s + 1e-9 {
                out.push(Limit { s0: s, s1: a, v, ramp: false, piece: j });
            }
            if b > a {
                out.push(Limit { s0: a, s1: b, v: vr, ramp: true, piece: j });
                s = b;
            }
        }
        if s1 > s + 1e-9 || s == s0 {
            out.push(Limit { s0: s, s1, v, ramp: false, piece: j });
        }
    }
    out
}

/// T-4940: `lims` held to the speed of each stretch `(from, to, m/s)` of `slow` where it is lower: the limits of one
/// track of a piece whose station's S run on it (`Network::track_limits`). A limit no stretch lowers is kept as it is.
pub fn cap_limits(lims: &[Limit], slow: &[(f64, f64, f64)]) -> Vec<Limit> {
    let mut out = Vec::with_capacity(lims.len() + 2 * slow.len());
    for l in lims {
        let mut cuts = vec![l.s0, l.s1];
        for &(a, b, v) in slow {
            if v < l.v && b > l.s0 && a < l.s1 {
                cuts.extend([a.max(l.s0), b.min(l.s1)]);
            }
        }
        if cuts.len() == 2 {
            out.push(*l);
            continue;
        }
        cuts.sort_by(f64::total_cmp);
        let first = out.len();
        for w in cuts.windows(2).filter(|w| w[1] - w[0] > 1e-9) {
            let m = (w[0] + w[1]) / 2.0;
            let v = slow.iter().filter(|x| x.0 <= m && m < x.1).map(|x| x.2).fold(l.v, f64::min);
            let ramp = l.ramp && v >= l.v;
            if out.len() > first && out.last().is_some_and(|p| p.v == v && p.ramp == ramp) {
                out.last_mut().unwrap().s1 = w[1];
            } else {
                out.push(Limit { s0: w[0], s1: w[1], v, ramp, piece: l.piece });
            }
        }
    }
    out
}

/// The time to run an alignment at its limits (`limits`), s: piece by piece as before T-3027,
/// plus what its slower ramps add, so track with none is timed to the bit as it was.
pub fn run_time(pieces: &[Piece], vert: &[[f64; 2]], old: bool, cap: f64) -> f64 {
    let mut t: f64 = pieces.iter().map(|p| p.len / p.v_curve().min(cap)).sum();
    if ramp_spans(vert).next().is_some() {
        for l in limits(pieces, vert, old, cap).iter().filter(|l| l.ramp) {
            let p = &pieces[l.piece];
            t += (l.s1 - l.s0) * (1.0 / l.v - 1.0 / p.v_curve().min(cap));
        }
    }
    t
}

/// Height breakpoints: level at every vertex, a ramp (`ramps`: 200 m per level unless the track
/// says otherwise, T-3027) centred between two vertices of different levels (so the result does
/// not depend on the drawing direction). A ramp longer than its leg spreads into the legs either
/// side that are at its two levels, as near its centre as they allow (T-1895: it starts sooner),
/// so a vertex inside it is part way up; where those runs of legs are too short it takes all they
/// have, down to the floor (T-3027: steeper and slower); shorter still is `RampTooShort`.
fn vertical(v: &[Pi], vs: &[f64], issues: &mut Vec<GeomIssue>) -> Vec<[f64; 2]> {
    let n = v.len();
    let z = |i: usize| v[i].level.m();
    let mut pts = vec![[0.0, z(0)]];
    let mut prev_end = vs[0];
    let rs = ramps();
    for k in 0..n - 1 {
        if v[k].level == v[k + 1].level {
            continue;
        }
        let dl = v[k + 1].level.diff(v[k].level);
        let r = rs.per_level * dl;
        let c = (vs[k] + vs[k + 1]) / 2.0;
        let (mut a, mut b) = (c - r / 2.0, c + r / 2.0);
        if a < vs[k] - 1e-6 || b > vs[k + 1] + 1e-6 {
            let lo = (0..=k).rev().take_while(|&j| v[j].level == v[k].level).last().unwrap_or(k);
            let hi = (k + 1..n).take_while(|&j| v[j].level == v[k + 1].level).last().unwrap_or(k + 1);
            let (w0, w1) = (vs[lo].max(prev_end), vs[hi]);
            (a, b) = ramp_within(c, r, rs.floor * dl, w0, w1).unwrap_or_else(|| {
                issues.push(GeomIssue::RampTooShort(k, rs.floor.round() as u16));
                let a = a.max(vs[k]);
                (a, b.min(vs[k + 1]).max(a))
            });
        }
        pts.push([a, z(k)]);
        pts.push([b, z(k + 1)]);
        prev_end = b;
    }
    pts.push([vs[n - 1], z(n - 1)]);
    pts
}

/// A ramp `r` m long about `c`, moved over to lie inside `w0`-`w1`, or as long as that where it is shorter but `least` m or
/// more. None where even that has no room.
pub(crate) fn ramp_within(c: f64, r: f64, least: f64, w0: f64, w1: f64) -> Option<(f64, f64)> {
    if w1 - w0 >= r - 1e-6 {
        let a = (c - r / 2.0).clamp(w0, (w1 - r).max(w0));
        Some((a, a + r))
    } else {
        (w1 - w0 >= least - 1e-6).then_some((w0, w1))
    }
}

/// Height at chainage `s` from breakpoints.
pub fn height_at(vert: &[[f64; 2]], s: f64) -> f64 {
    let i = vert.partition_point(|p| p[0] <= s);
    if i == 0 {
        return vert[0][1];
    }
    if i >= vert.len() {
        return vert[vert.len() - 1][1];
    }
    let (a, b) = (vert[i - 1], vert[i]);
    if b[0] - a[0] < 1e-9 {
        return b[1];
    }
    a[1] + (b[1] - a[1]) * (s - a[0]) / (b[0] - a[0])
}

/// T-4754: track too near the ground over water at chainage `s`: under half a level anywhere (a ramp's lower half),
/// under a whole level where flat, so a flat 0.4 or 0.6 is refused as level 0 always was.
pub fn low_over_water(vert: &[[f64; 2]], s: f64) -> bool {
    let h = height_at(vert, s).abs();
    h < LEVEL_H / 2.0 || h < LEVEL_H - 0.01 && !on_ramp(vert, s, s)
}

/// First chainage in `wet` where `vert` is too near the ground over water, in steps of `WATER_STEP / 2.0`.
pub fn low_wet(vert: &[[f64; 2]], wet: &[[f64; 2]]) -> Option<f64> {
    for w in wet {
        let mut s = w[0];
        while s <= w[1] {
            if low_over_water(vert, s) {
                return Some(s);
            }
            s += WATER_STEP / 2.0;
        }
    }
    None
}

/// True if any part of `[s0, s1]` is on a ramp.
pub fn on_ramp(vert: &[[f64; 2]], s0: f64, s1: f64) -> bool {
    vert.windows(2).any(|w| w[0][1] != w[1][1] && w[1][0] > s0 + 1e-6 && w[0][0] < s1 - 1e-6)
}

/// Index of the piece holding chainage `s`.
pub fn piece_at(pieces: &[Piece], s: f64) -> usize {
    pieces.partition_point(|p| p.s0 <= s).saturating_sub(1).min(pieces.len().saturating_sub(1))
}

/// Points along an alignment for drawing: x, y, height triples; arcs within 5 cm, straights
/// every 100 m (so ramps show), ramp ends included. Under 10 m of radius, as only a cable's corners are, a track is drawn
/// about as far off the line as the curve is wide, so its points lie closer.
pub(super) fn render_chainages(pieces: &[Piece], vert: &[[f64; 2]]) -> Vec<f64> {
    let (mut ss, mut apart): (Vec<f64>, f64) = (vec![], 0.5);
    for p in pieces {
        let mut step = if p.k == 0.0 { 100.0 } else { 50.0f64.min((8.0 * p.radius() * 0.05).sqrt()) };
        if p.k != 0.0 && p.ground_radius() < 10.0 {
            step = step.min(0.08 * p.ground_radius());
            apart = 0.1;
        }
        let n = (p.len / step).ceil().max(1.0) as usize;
        for j in 0..n {
            ss.push(p.s0 + p.len * j as f64 / n as f64);
        }
    }
    if let Some(p) = pieces.last() {
        ss.push(p.s0 + p.len);
    }
    for v in vert {
        ss.push(v[0]);
    }
    ss.sort_by(|a, b| a.total_cmp(b));
    ss.dedup_by(|a, b| (*a - *b).abs() < apart);
    ss
}

/// Position and heading at chainage `s` (clamped to the alignment).
pub fn pos_at(pieces: &[Piece], s: f64) -> (f64, f64, f64) {
    if pieces.is_empty() {
        // A degenerate alignment (two vertices in one place): refused by validation, but the
        // checks still ask where it is.
        return (0.0, 0.0, 0.0);
    }
    let p = &pieces[piece_at(pieces, s)];
    p.at((s - p.s0).clamp(0.0, p.len))
}

/// The point of an alignment nearest to (x, y): chainage and distance (plane units).
pub fn project(pieces: &[Piece], x: f64, y: f64) -> (f64, f64) {
    let mut best = (0.0, f64::INFINITY);
    for p in pieces {
        // Plane offsets into the piece; the chainage returned is ground metres.
        let cands: [f64; 2] = if p.k == 0.0 {
            let d = ((x - p.x0) * p.th0.cos() + (y - p.y0) * p.th0.sin()).clamp(0.0, p.plen);
            [d, d]
        } else {
            // Angle of the point around the centre, as a distance along the arc from its
            // start; the wrap can land either side of the start, so try both turns.
            let (cx, cy) = p.center();
            let a0 = (p.y0 - cy).atan2(p.x0 - cx);
            let a = (y - cy).atan2(x - cx);
            let t = wrap((a - a0) * p.k.signum());
            [(t / p.k.abs()).clamp(0.0, p.plen), ((t + 2.0 * PI) / p.k.abs()).clamp(0.0, p.plen)]
        };
        for d in cands {
            let (px, py, _) = p.at_plane(d);
            let dist = (px - x).hypot(py - y);
            if dist < best.1 {
                best = (p.s0 + p.ground_s(d), dist);
            }
        }
    }
    best
}

/// `project` for a point that may be given a world's width away: its copy nearest the alignment's start (T-4248).
pub fn nearest(pieces: &[Piece], x: f64, y: f64) -> (f64, f64) {
    project(pieces, pieces.first().map_or(x, |p| near_x(x, p.x0)), y)
}

/// Points along the alignment for drawing: piece ends, and arcs split so no step is longer than
/// `max_step` or strays more than `chord_tol` from the arc. `lateral` offsets the line to the left
/// (positive) or right, e.g. +-2 m for the two tracks of a double-track route; arcs stay arcs.
pub fn sample(pieces: &[Piece], max_step: f64, chord_tol: f64, lateral: f64, out: &mut Vec<[f64; 2]>) {
    let push = |out: &mut Vec<[f64; 2]>, (x, y, th): (f64, f64, f64)| out.push([x - lateral * th.sin(), y + lateral * th.cos()]);
    for p in pieces {
        let step = if p.k == 0.0 { max_step } else { max_step.min((8.0 * p.radius() * chord_tol).sqrt()) };
        let n = if p.k == 0.0 { 1 } else { (p.len / step).ceil().max(1.0) as usize };
        for j in 0..n {
            push(out, p.at(p.len * j as f64 / n as f64));
        }
    }
    if let Some(p) = pieces.last() {
        push(out, p.end());
    }
}

/// How far the corner between legs of unit directions `u` and `v` moves when both go `d` to the left.
pub(crate) fn corner_aside(u: (f64, f64), v: (f64, f64), d: f64) -> (f64, f64) {
    let k = d / (1.0 + u.0 * v.0 + u.1 * v.1);
    (-k * (u.1 + v.1), k * (u.0 + v.0))
}

/// How far off the straight between its neighbours a joint may be and still be dropped when two pieces are joined
/// under a platform, m (`unjoin_near`, and the old-save converter's `station_merge`).
pub const JOINT_KINK_M: f64 = 1.0;

/// Whether `j` lies between `p` and `q` within `JOINT_KINK_M` of the straight from one to the other.
pub fn near_straight(p: Corner, j: Corner, q: Corner) -> bool {
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let l = dx.hypot(dy);
    if l < 1.0 {
        return false;
    }
    let (jx, jy) = (j.x - p.x, j.y - p.y);
    let t = (jx * dx + jy * dy) / (l * l);
    t > 0.0 && t < 1.0 && (jx * dy - jy * dx).abs() / l < JOINT_KINK_M
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pi(x: f64, y: f64) -> Pi {
        Pi::new(x, y, 0.0, Lv::of(0))
    }

    #[test]
    fn auto_radius_uses_half_legs_and_caps() {
        // Right angle, legs of 1000 m, both ends are nodes: the whole leg is available, so the
        // radius would be 1000 / tan(45) = 1000 m.
        let f = fit(&[pi(0.0, 0.0), pi(1000.0, 0.0), pi(1000.0, 1000.0)]);
        assert!(f.issues.is_empty(), "{:?}", f.issues);
        assert!((f.radius[1] - 1000.0).abs() < 1e-9);
        // Arc length R * pi/2, total = 2 straights of 0 + arc.
        assert!((f.len - 1000.0 * PI / 2.0).abs() < 1e-6);
        let end = f.pieces.last().unwrap().end();
        assert!((end.0 - 1000.0).abs() < 1e-6 && (end.1 - 1000.0).abs() < 1e-6);
        // Two interior PIs: each may use half of the middle leg.
        let f = fit(&[pi(0.0, 0.0), pi(2000.0, 0.0), pi(2000.0, 600.0), pi(5000.0, 600.0)]);
        assert!((f.tangent[1] - 300.0).abs() < 1e-9 && (f.tangent[2] - 300.0).abs() < 1e-9);
        // A gentle bend with long legs is capped at the 160 km/h radius.
        let f = fit(&[pi(0.0, 0.0), pi(5000.0, 0.0), pi(10000.0, 500.0)]);
        assert_eq!(f.radius[1], R_CAP);
        assert!(curve_speed(R_CAP) >= V_TOP);
        assert!(curve_speed(R_CAP - 1.0) < V_TOP);
    }

    /// T-3082: rail's 25 m curve is slow but valid; high-speed track keeps 50 m.
    #[test]
    fn minimum_radius_by_kind() {
        let mut v = [pi(0.0, 0.0), pi(1000.0, 0.0), pi(1000.0, 1000.0)];
        v[1].radius = 40.0;
        assert!(fit_min(&v, false, R_CAP, MIN_RADIUS).issues.is_empty());
        assert_eq!(fit_min(&v, false, R_CAP, HSR_MIN_RADIUS).issues, vec![GeomIssue::RadiusTooSmall(1)]);
        v[1].radius = 20.0;
        assert_eq!(fit_min(&v, false, R_CAP, HSR_MIN_RADIUS).issues, vec![GeomIssue::RadiusTooSmall(1)]);
        v[1].radius = HSR_MIN_RADIUS;
        assert!(fit_min(&v, false, R_CAP, HSR_MIN_RADIUS).issues.is_empty());
        let kmh = curve_speed(MIN_RADIUS) * 3.6;
        assert!((18.0..20.0).contains(&kmh), "{kmh}");
    }

    #[test]
    fn manual_radius_too_small_or_too_big() {
        let mut v = [pi(0.0, 0.0), pi(1000.0, 0.0), pi(1000.0, 1000.0)];
        v[1].radius = 20.0;
        assert!(fit(&v).issues.contains(&GeomIssue::RadiusTooSmall(1)));
        v[1].radius = MIN_RADIUS;
        assert!(fit(&v).issues.is_empty());
        // tangent 1500 > 1000 m leg: the curve takes the whole leg instead (T-1895)
        v[1].radius = 1500.0;
        let f = fit(&v);
        assert!(f.issues.is_empty() && f.clamped == [1], "{:?}", f.issues);
        assert!((f.radius[1] - 1000.0).abs() < 1e-9);
        // two set corners sharing a 600 m leg too short for both share it by their tangents
        let mut w = [pi(0.0, 0.0), pi(1000.0, 0.0), pi(1000.0, 600.0), pi(2000.0, 600.0)];
        (w[1].radius, w[2].radius) = (900.0, 300.0);
        let f = fit(&w);
        assert!(f.issues.is_empty() && f.clamped == [1, 2]);
        assert!((f.tangent[1] - 450.0).abs() < 1e-9 && (f.tangent[2] - 150.0).abs() < 1e-9);
        // beside an auto corner, what the auto curve leaves
        w[2].radius = 0.0;
        let f = fit(&w);
        assert!(f.clamped == [1] && (f.tangent[1] + f.tangent[2] - 600.0).abs() < 1e-9);
        // narrowed under the minimum is still too tight
        let mut t = [pi(0.0, 0.0), pi(20.0, 0.0), pi(20.0, 20.0)];
        t[1].radius = 300.0;
        assert!(fit(&t).issues.contains(&GeomIssue::RadiusTooSmall(1)));
        v[1].radius = 400.0;
        let f = fit(&v);
        assert!(f.issues.is_empty());
        // 600 m straight, quarter circle, 600 m straight.
        assert!((f.len - (1200.0 + 400.0 * PI / 2.0)).abs() < 1e-6);
        assert!((f.pieces[1].v_limit() - (1.1f64 * 400.0).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn pieces_are_continuous_and_tangent() {
        let v = [pi(0.0, 0.0), pi(800.0, 300.0), pi(1500.0, -200.0), pi(2600.0, 100.0), pi(3000.0, 900.0)];
        let f = fit(&v);
        assert!(f.issues.is_empty(), "{:?}", f.issues);
        for w in f.pieces.windows(2) {
            let (x, y, th) = w[0].end();
            assert!((x - w[1].x0).abs() < 1e-6 && (y - w[1].y0).abs() < 1e-6);
            assert!(wrap(th - w[1].th0).abs() < 1e-9);
            assert!((w[0].s0 + w[0].len - w[1].s0).abs() < 1e-9);
        }
        let (x, y, _) = f.pieces.last().unwrap().end();
        assert!((x - 3000.0).abs() < 1e-6 && (y - 900.0).abs() < 1e-6);
        // Heading at the start is the first leg's.
        assert!((pos_at(&f.pieces, 0.0).2 - (300.0f64).atan2(800.0)).abs() < 1e-12);
    }

    #[test]
    fn speeds_match_the_spec_table() {
        let kmh = |r: f64| curve_speed(r) * 3.6;
        assert_eq!(kmh(100.0).round(), 38.0);
        assert_eq!(kmh(300.0).round(), 65.0);
        assert_eq!(kmh(1000.0).round(), 119.0);
        assert_eq!(kmh(1800.0).round(), 160.0);
        assert_eq!(kmh(5000.0), 160.0);
    }

    #[test]
    fn ramps_are_centred_and_must_fit() {
        // 0 -> -2 over a 1000 m leg: a 400 m ramp from 300 to 700.
        let v = [Pi::new(0.0, 0.0, 0.0, Lv::of(0)), Pi::new(1000.0, 0.0, 0.0, Lv::of(-2))];
        let f = fit(&v);
        assert!(f.issues.is_empty());
        assert_eq!(height_at(&f.vert, 299.0), 0.0);
        assert!((height_at(&f.vert, 500.0) + 8.0).abs() < 1e-9);
        assert_eq!(height_at(&f.vert, 701.0), -16.0);
        assert!(on_ramp(&f.vert, 250.0, 320.0) && !on_ramp(&f.vert, 0.0, 300.0));
        // Drawn the other way: the same ramp.
        let r = fit(&[v[1], v[0]]);
        assert!((height_at(&r.vert, 1000.0 - 500.0) + 8.0).abs() < 1e-9);
        // 0 -> +3 needs 600 m.
        let f = fit(&[Pi::new(0.0, 0.0, 0.0, Lv::of(0)), Pi::new(500.0, 0.0, 0.0, Lv::of(3))]);
        assert!(f.issues.contains(&GeomIssue::RampTooShort(0, RAMP_PER_LEVEL as u16)));
        // T-1895: a 100 m leg from 0 to +1 between legs at those levels: the ramp spreads into them
        // about the leg's middle (450 to 650 m)
        let p = |x: f64, l: i8| Pi::new(x, 0.0, 0.0, Lv::of(l));
        let f = fit(&[p(0.0, 0), p(500.0, 0), p(600.0, 1), p(1200.0, 1)]);
        assert!(f.issues.is_empty(), "{:?}", f.issues);
        assert_eq!((height_at(&f.vert, 449.0), height_at(&f.vert, 651.0)), (0.0, 8.0));
        assert!((height_at(&f.vert, 550.0) - 4.0).abs() < 1e-9);
        // with only 40 m before it at level 0, it starts at the end and runs on
        let f = fit(&[p(0.0, 0), p(40.0, 0), p(140.0, 1), p(1200.0, 1)]);
        assert!(f.issues.is_empty());
        assert_eq!((height_at(&f.vert, 0.0), height_at(&f.vert, 200.0)), (0.0, 8.0));
        // runs too short either side together are still too short
        let f = fit(&[p(0.0, 0), p(40.0, 0), p(140.0, 1), p(180.0, 1)]);
        assert!(f.issues.contains(&GeomIssue::RampTooShort(1, RAMP_PER_LEVEL as u16)));
    }

    /// T-3027: a ramp's length per level sets its speed (200 m 160 km/h, 400 m 320); where its legs
    /// have no room it takes what they have down to the floor, slower; old track's 200 m ramps have
    /// no limit.
    #[test]
    fn ramps_take_the_room_they_have_and_set_their_speed() {
        let p = |x: f64, l: i8| Pi::new(x, 0.0, 0.0, Lv::of(l));
        let kmh = |f: &Fit, old: bool, cap: f64| limits(&f.pieces, &f.vert, old, cap / 3.6).iter().map(|l| l.v * 3.6).fold(f64::INFINITY, f64::min);
        let hsr = Ramps::of(400, TrackKind::HighSpeed);
        // room for 400 m: 300 to 700, 320 km/h
        let f = with_ramps(hsr, || fit(&[p(0.0, 0), p(1000.0, 1)]));
        assert!(f.issues.is_empty());
        assert_eq!((height_at(&f.vert, 299.0), height_at(&f.vert, 701.0)), (0.0, 8.0));
        assert!((kmh(&f, false, 320.0) - 320.0).abs() < 1e-9);
        // 250 m of room: the whole leg, 200 km/h
        let f = with_ramps(hsr, || fit(&[p(0.0, 0), p(250.0, 1)]));
        assert!(f.issues.is_empty());
        assert!((kmh(&f, false, 320.0) - 200.0).abs() < 1e-9);
        let lims = limits(&f.pieces, &f.vert, false, 320.0 / 3.6);
        assert!(lims.len() == 1 && lims[0].ramp);
        // 119 m is under rail's 120 m floor; 120 m fits at 96 km/h; tram track's 75 m floor takes 75 m at 60 km/h and refuses 74 m
        let f = with_ramps(hsr, || fit(&[p(0.0, 0), p(RAMP_FLOOR - 1.0, 1)]));
        assert!(f.issues.contains(&GeomIssue::RampTooShort(0, RAMP_FLOOR as u16)));
        let f = with_ramps(hsr, || fit(&[p(0.0, 0), p(RAMP_FLOOR, 1)]));
        assert!(f.issues.is_empty());
        assert!((kmh(&f, false, 320.0) - RAMP_FLOOR * RAMP_KMH_PER_M).abs() < 1e-9);
        let f = with_ramps(Ramps::of(TRAM_RAMP_FLOOR as u16, TrackKind::Tram), || fit(&[p(0.0, 0), p(TRAM_RAMP_FLOOR, 1)]));
        assert!(f.issues.is_empty());
        assert!((kmh(&f, false, 75.0) - TRAM_RAMP_FLOOR * RAMP_KMH_PER_M).abs() < 1e-9);
        let f = with_ramps(Ramps::of(TRAM_RAMP_FLOOR as u16, TrackKind::Tram), || fit(&[p(0.0, 0), p(TRAM_RAMP_FLOOR - 1.0, 1)]));
        assert!(f.issues.contains(&GeomIssue::RampTooShort(0, TRAM_RAMP_FLOOR as u16)));
        // a 200 m ramp holds trains at 160 on new track and not at all on old
        let f = fit(&[p(0.0, 0), p(1000.0, 1)]);
        assert!((kmh(&f, false, 320.0) - 160.0).abs() < 1e-9);
        assert!((kmh(&f, true, 320.0) - 320.0).abs() < 1e-9);
        // old track shortened to 180 m follows the rule: 144
        let f = with_ramps(Ramps::of(0, TrackKind::HighSpeed), || fit(&[p(0.0, 0), p(180.0, 1)]));
        assert!(f.issues.is_empty());
        assert!((kmh(&f, true, 320.0) - 144.0).abs() < 1e-9);
        // a ramp over two levels: 800 m at 400 a level
        let f = with_ramps(hsr, || fit(&[p(0.0, 0), p(2000.0, 2)]));
        assert_eq!((height_at(&f.vert, 599.0), height_at(&f.vert, 1401.0)), (0.0, 16.0));
        assert!((kmh(&f, false, 320.0) - 320.0).abs() < 1e-9);
        // the limits cover the alignment in order; the time adds the ramp's slow stretch
        let f = with_ramps(Ramps::of(200, TrackKind::HighSpeed), || fit(&[p(0.0, 0), p(1000.0, 1)]));
        let lims = limits(&f.pieces, &f.vert, false, 320.0 / 3.6);
        assert_eq!(lims.iter().map(|l| (l.s0, l.s1, l.ramp)).collect::<Vec<_>>(), vec![(0.0, 400.0, false), (400.0, 600.0, true), (600.0, 1000.0, false)]);
        let t = run_time(&f.pieces, &f.vert, false, 320.0 / 3.6);
        assert!((t - (800.0 / (320.0 / 3.6) + 200.0 / (160.0 / 3.6))).abs() < 1e-9);
        assert_eq!(ramp_for(320.0, RAMP_AIM_FLOOR), 400);
        assert_eq!(ramp_for(160.0, RAMP_AIM_FLOOR), 200);
        assert_eq!(ramp_for(120.0, RAMP_AIM_FLOOR), RAMP_AIM_FLOOR as u16);
        assert_eq!(ramp_for(75.0, TRAM_RAMP_AIM_FLOOR), TRAM_RAMP_AIM_FLOOR as u16);
    }

    /// T-4349: a ramp is the limit only where it is the lowest. Under a tighter curve it holds no
    /// stretch, nor on a hair of straight between two corners' arcs; past the curve's end it holds the
    /// rest; on a gentler curve it holds all of itself, as one stretch across the curve's end.
    #[test]
    fn a_ramp_holds_only_where_it_is_the_lowest_limit() {
        let p = |x: f64, y: f64, r: f64, l: i8| Pi::new(x, y, r, Lv::of(l));
        let stretches = |f: &Fit| ramp_stretches(&limits(&f.pieces, &f.vert, false, 320.0 / 3.6));
        // 200 m (160 km/h) centred on a 1000 m leg, 400 to 600 m along it
        let corner = |r: f64| with_ramps(Ramps::exact(200.0), || fit(&[p(0.0, 0.0, 0.0, 0), p(1000.0, 0.0, r, 0), p(1000.0, 1000.0, 0.0, 1)]));
        // a 700 m curve (100 km/h) reaches 700 m along it: the ramp limits nothing
        let f = corner(700.0);
        assert!(f.issues.is_empty());
        assert!(stretches(&f).is_empty(), "{:?}", stretches(&f));
        // a 560 m curve (89 km/h) ends partway along the ramp: the ramp holds the rest, from there
        let f = corner(560.0);
        let arc = f.pieces.iter().find(|p| p.k != 0.0).unwrap();
        let ramp = ramp_spans(&f.vert).next().unwrap();
        let s = stretches(&f);
        assert!(ramp.0 < arc.s0 + arc.len && arc.s0 + arc.len < ramp.1, "{ramp:?}");
        assert!(s.len() == 1 && (s[0].0 - arc.s0 - arc.len).abs() < 1e-6 && (s[0].1 - ramp.1).abs() < 1e-6 && (s[0].2 * 3.6 - 160.0).abs() < 1e-9, "{s:?}");
        // a 150 m ramp (120 km/h) across the end of a 1707 m curve (156 km/h): all of it, as one
        let f = with_ramps(Ramps::exact(150.0), || fit(&[p(0.0, 0.0, 0.0, 0), p(1000.0, 0.0, 1707.0, 0), p(2000.0, 1000.0, 0.0, 1)]));
        let lims = limits(&f.pieces, &f.vert, false, 320.0 / 3.6);
        assert_eq!(lims.iter().filter(|l| l.ramp).count(), 2, "{lims:?}");
        let s = ramp_stretches(&lims);
        assert!(s.len() == 1 && (s[0].1 - s[0].0 - 150.0).abs() < 1e-6 && (s[0].2 * 3.6 - 120.0).abs() < 1e-9, "{s:?}");
        // a curve split into two 45 degree corners of 447 m with 2 mm of straight between their arcs, the
        // 200 m ramp across the join: the straight is at the ramp's limit, but too short to hold a train
        let (r, h) = (447.0, std::f64::consts::FRAC_1_SQRT_2);
        let leg = 2.0 * r * (std::f64::consts::PI / 8.0).tan() + 0.002;
        let f = with_ramps(Ramps::exact(200.0), || fit(&[p(-1000.0, 0.0, 0.0, 0), p(0.0, 0.0, r, 0), p(leg * h, leg * h, r, 1), p(leg * h, leg * h + 1000.0, 0.0, 1)]));
        let lims = limits(&f.pieces, &f.vert, false, 320.0 / 3.6);
        assert!(f.issues.is_empty() && lims.iter().any(|l| l.ramp && l.s1 - l.s0 < 0.01), "{lims:?}");
        assert!(ramp_stretches(&lims).is_empty());
    }

    #[test]
    fn bbox_covers_arc() {
        let f = fit(&[pi(0.0, 0.0), pi(1000.0, 0.0), pi(1000.0, 1000.0)]);
        let arc = f.pieces.iter().find(|p| p.k != 0.0).unwrap();
        let b = arc.bbox();
        for j in 0..=100 {
            let (x, y, _) = arc.at(arc.len * j as f64 / 100.0);
            assert!(x >= b[0] - 1e-9 && x <= b[2] + 1e-9 && y >= b[1] - 1e-9 && y <= b[3] + 1e-9);
        }
        let mut pts = vec![];
        sample(&f.pieces, 50.0, 0.05, 2.0, &mut pts);
        assert!(pts.len() > 10);
    }
}

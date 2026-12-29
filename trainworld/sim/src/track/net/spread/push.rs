//! One track moved aside at a station: the stretch it is moved along, and how far at each point of it.

use crate::track::params::SPREAD_CLEAR_M;
use crate::track::tracks::LineOff;

/// T-3976: a track a station's platforms push sideways.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Push {
    pub piece: u32,
    pub key: u8,
    /// The platforms' span on `piece`, chainage m; the track is moved all along it. T-4940: on a piece an S runs on into
    /// past a plain joint, the span lies beyond its end, in its chainage.
    pub s: [f64; 2],
    /// How far it moves, ground m, to the left of `piece` looking a to b (right negative).
    pub d: LineOff,
    /// Each S's length along the track, m: the one before `s[0]` and the one after `s[1]`.
    pub l: [f64; 2],
    /// T-4940: the speed each S is laid for, m/s: the track's over the platforms, lower where the S was shortened to fit.
    pub v: [f64; 2],
}

/// A stored end is a sum and a piece's length is worked out again at each fit, so the two drift apart by millimetres
/// (6.4 mm at worst on the held saves).
const PUSH_END_M: f64 = 0.05;

impl Push {
    /// Whether the push holds to end `w` (0 a, 1 b) of its piece, `len` m long: no S closes it there, and it stops
    /// within `PUSH_END_M` of the end or runs past it. Without an S and further in, it stops where another push starts.
    pub(crate) fn reaches_end(&self, w: usize, len: f64) -> bool {
        self.l[w] <= 0.0 && if w == 0 { self.s[0] <= PUSH_END_M } else { self.s[1] >= len - PUSH_END_M }
    }

    /// `s` on a piece `len` m long, out to each end the push reaches.
    pub(crate) fn held(&self, len: f64) -> [f64; 2] {
        [
            if self.reaches_end(0, len) { self.s[0].min(0.0) } else { self.s[0] },
            if self.reaches_end(1, len) { self.s[1].max(len) } else { self.s[1] },
        ]
    }

    pub(crate) fn throat(&self) -> (f64, f64) {
        (self.s[0] - self.l[0] - SPREAD_CLEAR_M, self.s[1] + self.l[1] + SPREAD_CLEAR_M)
    }

    /// Whether a platform from `lo` to `hi` on its track lies over it.
    pub(crate) fn is_under(&self, lo: f64, hi: f64) -> bool {
        let (a, b) = self.throat();
        hi > a + 1e-6 && lo < b - 1e-6
    }
}

/// T-5088, T-5089: how far `p` pushes its track aside (ground m, left looking a to b) at chainage `s` on a piece
/// `len` m long. Half-open on a zero-length right S inside the piece (`l[1] == 0`, short of `reaches_end`)
/// so two adjacent stations sharing a spread across a gap meet without double-counting at their seam.
pub fn push_at(p: &Push, s: f64, len: f64) -> LineOff {
    let ([a, b], d) = (p.held(len), p.d.own_line_m());
    let lo_ok = if p.l[0] <= 0.0 { s >= a - if p.reaches_end(0, len) { 1e-6 } else { 1e-9 } } else { s >= a };
    let hi_ok = if p.l[1] <= 0.0 { if p.reaches_end(1, len) { s <= b + 1e-6 } else { s < b - 1e-9 } } else { s <= b };
    if lo_ok && hi_ok {
        return p.d;
    }
    let l = if s < a { p.l[0] } else { p.l[1] };
    if l <= 0.0 {
        return LineOff::ZERO;
    }
    let x = if s < a { s - (a - l) } else { b + l - s };
    if x <= 0.0 {
        return LineOff::ZERO;
    }
    if x >= l {
        return p.d;
    }
    let m = d.abs();
    let r = (l * l + m * m) / (4.0 * m);
    let half = |u: f64| r - (r * r - u * u).max(0.0).sqrt();
    LineOff::left(d.signum() * if x <= l / 2.0 { half(x) } else { m - half(l - x) })
}

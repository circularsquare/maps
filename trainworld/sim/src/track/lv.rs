//! T-4754: a track height in fifths of a level.

use super::params::{LEVEL_H, MAX_LEVEL, MIN_LEVEL};
use std::ops::{Add, Mul, Neg, Sub};

/// A height in fifths of a level (`Lv::STEP` a level), the unit of every node's and vertex's level. Rules by level read
/// `whole` (rounded), heights `m`; whole level `l` is `Lv::of(l)`, and its metres are `l * LEVEL_H` to the bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lv(i16);

impl Lv {
    /// Fifths in a level.
    pub const STEP: i16 = 5;
    pub const GROUND: Lv = Lv(0);
    pub const MIN: Lv = Lv::of(MIN_LEVEL);
    pub const MAX: Lv = Lv::of(MAX_LEVEL);

    pub const fn of(level: i8) -> Lv {
        Lv(level as i16 * Lv::STEP)
    }
    pub const fn of_fifths(fifths: i16) -> Lv {
        Lv(fifths)
    }
    /// Levels as the app sends them (a whole number or fifths), to the nearest fifth.
    pub fn of_levels(levels: f64) -> Lv {
        Lv((levels * Lv::STEP as f64).round().clamp(i16::MIN as f64, i16::MAX as f64) as i16)
    }
    pub fn fifths(self) -> i16 {
        self.0
    }
    /// The nearest whole level (a fifth is never halfway), for rules by level.
    pub fn whole(self) -> i8 {
        (self.0 as f64 / Lv::STEP as f64).round().clamp(i8::MIN as f64, i8::MAX as f64) as i8
    }
    /// The whole level at or below and the share of the next one up: 0 at a whole level, 0.4 at 1.4 and at -0.6.
    pub fn split(self) -> (i8, f64) {
        ((self.0.div_euclid(Lv::STEP)) as i8, self.0.rem_euclid(Lv::STEP) as f64 / Lv::STEP as f64)
    }
    /// In levels, as the app shows them.
    pub fn levels(self) -> f64 {
        self.0 as f64 / Lv::STEP as f64
    }
    /// Height in metres.
    pub fn m(self) -> f64 {
        self.0 as f64 * LEVEL_H / Lv::STEP as f64
    }
    pub fn is_ground(self) -> bool {
        self.0 == 0
    }
    /// Less than a whole level from the ground, either side: what a flat structure over water may not be.
    pub fn is_near_ground(self) -> bool {
        self.0.abs() < Lv::STEP
    }
    /// `by` whole levels up (down when negative).
    pub fn up(self, by: i8) -> Lv {
        Lv(self.0 + by as i16 * Lv::STEP)
    }
    /// Distance between two heights in levels.
    pub fn diff(self, other: Lv) -> f64 {
        (self.0 - other.0).abs() as f64 / Lv::STEP as f64
    }
    /// A game tool's step from `from` to here goes past ±30, or past `reach` (the app's choice, T-3691) and further out
    /// than `from`: refused. Toward the ground is always allowed.
    pub fn out_of_reach(self, from: Lv, reach: i8) -> bool {
        !(Lv::MIN..=Lv::MAX).contains(&self) || (self.0.abs() > reach as i16 * Lv::STEP && self.0.abs() > from.0.abs())
    }
    /// A figure by whole level (a price, an upkeep) at this height: the two whole levels either side blended by
    /// height (0.4 is 0.6 of level 0's and 0.4 of level 1's), exactly `by`'s own at a whole level.
    pub fn blend(self, by: impl Fn(i8) -> f64) -> f64 {
        let (lo, t) = self.split();
        if t == 0.0 { by(lo) } else { by(lo) * (1.0 - t) + by(lo + 1) * t }
    }
}

/// At whole level `level` exactly (0.2 is not level 0).
impl PartialEq<i8> for Lv {
    fn eq(&self, level: &i8) -> bool {
        self.0 == *level as i16 * Lv::STEP
    }
}

impl PartialOrd<i8> for Lv {
    fn partial_cmp(&self, level: &i8) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(&(*level as i16 * Lv::STEP))
    }
}

/// A whole level.
impl From<i8> for Lv {
    fn from(level: i8) -> Lv {
        Lv::of(level)
    }
}

impl Add for Lv {
    type Output = Lv;
    fn add(self, o: Lv) -> Lv {
        Lv(self.0 + o.0)
    }
}

impl Sub for Lv {
    type Output = Lv;
    fn sub(self, o: Lv) -> Lv {
        Lv(self.0 - o.0)
    }
}

impl Neg for Lv {
    type Output = Lv;
    fn neg(self) -> Lv {
        Lv(-self.0)
    }
}

/// By a sign (a way up or down, 1 or -1).
impl Mul<i8> for Lv {
    type Output = Lv;
    fn mul(self, k: i8) -> Lv {
        Lv(self.0 * k as i16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_levels_are_exact() {
        for l in -30..=30i8 {
            let v = Lv::of(l);
            assert_eq!((v.whole(), v.split(), v.m(), v.levels()), ((l, (l, 0.0), l as f64 * LEVEL_H, l as f64)));
        }
        assert_eq!(Lv::of_levels(1.4).split(), (1, 0.4));
        assert_eq!(Lv::of_levels(-0.6).split(), (-1, 0.4));
        assert_eq!((Lv::of_levels(0.4).whole(), Lv::of_levels(0.6).whole(), Lv::of_levels(-0.6).whole()), (0, 1, -1));
        assert_eq!(Lv::of_levels(0.2 + 0.2 + 0.2), Lv::of_fifths(3));
    }
}

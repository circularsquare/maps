//! World frames (T-125): how the network's planar metres relate to longitude and latitude.
//!
//! Two frames exist and a network records which one it lives in.
//!
//! - **Equirect** is the original frame (SPEC 11): `x = R dlon cos(lat0)`, `y = R dlat` from an
//!   origin. Every save made before T-125 is in it and keeps it for life, so its geometry, costs
//!   and money are unchanged. Its east-west scale is `cos(lat0) / cos(lat)` of the truth: 1.2% off
//!   at Philadelphia, 2.7% at Boston or Washington, growing without bound.
//! - **Lcc** is the world frame of new games: a spherical Lambert conformal conic tangent at the
//!   origin's latitude. Conformal (circles stay circles, so arc radii and curve speeds are right)
//!   and its scale depends on latitude alone: `k = 1 + dlat^2 / 2` to second order, where `dlat` is
//!   the latitude distance from the origin in radians. That is 0.06% at 220 km north or south of
//!   the origin, 0.24% at 450 km and 0.4% at 555 km, at any longitude. Ground length is plane
//!   length divided by `k`.
//!
//! Near the origin the two frames agree to the first order, which is why Lcc keeps the origin and
//! the metre units of the legacy frame; they are different charts of the same ground.
//!
//! - **Merc** is the frame of new games since T-306 (docs/world.md): spherical Mercator over the
//!   whole Earth, `x = R lon`, `y = R atanh(sin lat)`, no origin. Conformal like Lcc, with scale
//!   `k = 1 / cos(lat) = cosh(y / R)` (1.32 at New York, 1.61 at London). Unlike the other two the
//!   track model does not treat its plane metres as ground metres: every piece of track carries
//!   its ground length (geom.rs), and metre figures are scaled by `k` where they enter the plane.
//!   So lengths, radii and costs are true anywhere between 85 S and 85 N.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub const EARTH_R: f64 = 6371008.8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    Equirect = 0,
    Lcc = 1,
    Merc = 2,
}

impl FrameKind {
    pub fn from_u8(v: u8) -> Option<FrameKind> {
        match v {
            0 => Some(FrameKind::Equirect),
            1 => Some(FrameKind::Lcc),
            2 => Some(FrameKind::Merc),
            _ => None,
        }
    }
}

/// Track is refused nearer the poles than this, degrees (docs/world.md).
pub const MERC_MAX_LAT: f64 = 85.0;

/// Mercator scale at plane `y`: plane metres per ground metre, `cosh(y / R)`.
#[inline]
pub fn merc_k(y: f64) -> f64 {
    (y / EARTH_R).cosh()
}

/// True if a Mercator plane `y` is within 85 degrees of the equator.
pub fn merc_inside(y: f64) -> bool {
    y.abs() <= EARTH_R * MERC_MAX_LAT.to_radians().sin().atanh()
}

/// The Mercator plane's width, one turn of the Earth (`2 pi R`), rounded to the save's millimetre
/// so a node moved by it stays on the grid saves store.
pub const WORLD_W: f64 = 40_030_228.884;

/// T-4248: the plane is a cylinder cut open along the seam, `Network::seam`: a network's points lie in
/// `[seam, seam + WORLD_W)`, and no track, bus route or building of it crosses the cut, so a plain difference
/// between two of them is right; the seam moves out of the way of one that would (`wasm/seam.rs`). A ferry's points run on from its first instead, and a port's berth from
/// its landing, across it if they must, wherever it is. Saves, and everything that asks about the world, get x in -180 to 180 (`fold`). In the game the seam stays at 180,
/// where `SEAM_180` is, until track may cross 180; tests put it anywhere, and a developer's address `?seam=<longitude>`
/// (`put_first_seam`) at one longitude.
#[inline]
pub fn seam_open() -> bool {
    #[cfg(test)]
    let test = !SHUT.get();
    #[cfg(not(test))]
    let test = false;
    test || !dev_seam().is_nan()
}
#[cfg(test)]
thread_local! {
    /// A test of the game as players have it.
    pub static SHUT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
static DEV_SEAM: AtomicU64 = AtomicU64::new(u64::MAX); // the bits of a NaN
#[inline]
fn dev_seam() -> f64 {
    f64::from_bits(DEV_SEAM.load(Relaxed))
}
/// Where a network is cut while nothing of it is in the way.
pub fn first_seam() -> f64 {
    let at = dev_seam();
    if at.is_nan() { SEAM_180 } else { at }
}
/// Cut every network made or loaded from now on at longitude `lon`, where it can be, and let the seam move.
pub fn put_first_seam(lon: f64) {
    if lon.is_finite() {
        DEV_SEAM.store(fold((EARTH_R * lon.to_radians() * 1000.0).round() * 0.001).to_bits(), Relaxed);
    }
}
pub const SEAM_180: f64 = -WORLD_W / 2.0;

/// The copy of a stored `x` in `[seam, seam + WORLD_W)`: `x` itself (bit for bit) when that is it, else on the
/// millimetre grid, so that there and back is `x` again.
#[inline]
pub fn home(x: f64, seam: f64) -> f64 {
    if x >= seam && x < seam + WORLD_W {
        return x;
    }
    ((x - ((x - seam) / WORLD_W).floor() * WORLD_W) * 1000.0).round() * 0.001
}

/// The copy of a stored `x` in -180 to 180 (`home`).
#[inline]
pub fn fold(x: f64) -> f64 {
    home(x, SEAM_180)
}

/// How far west and east xs reach, each the short way from the one before: from the first in -180 to 180, so past 180
/// where they cross it. None for none.
pub fn span(xs: impl IntoIterator<Item = f64>) -> Option<[f64; 2]> {
    let mut xs = xs.into_iter().map(fold);
    let mut at = xs.next()?;
    let mut b = [at; 2];
    for x in xs {
        at = near_x(x, at);
        b = [b[0].min(at), b[1].max(at)];
    }
    Some(b)
}

/// An east-west plane difference the short way round. Unchanged (bit for bit) under half a world.
#[inline]
pub fn wrap_dx(d: f64) -> f64 {
    if d.abs() <= WORLD_W / 2.0 {
        d
    } else {
        d - (d / WORLD_W).round() * WORLD_W
    }
}

/// The copy of `x` nearest `near`; `x` itself (bit for bit) when that is it.
#[inline]
pub fn near_x(x: f64, near: f64) -> f64 {
    let d = x - near;
    if d.abs() <= WORLD_W / 2.0 {
        x
    } else {
        x - (d / WORLD_W).round() * WORLD_W
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub kind: FrameKind,
    pub lon0: f64,
    pub lat0: f64,
    // Lcc constants: cone constant, R F, and the radius of the origin parallel.
    n: f64,
    rf: f64,
    rho0: f64,
    cos_lat0: f64,
}

impl Frame {
    pub fn new(kind: FrameKind, lon0: f64, lat0: f64) -> Frame {
        if kind == FrameKind::Merc {
            // No origin: the plane is the whole Earth's.
            return Frame { kind, lon0: 0.0, lat0: 0.0, n: 0.0, rf: 0.0, rho0: 0.0, cos_lat0: 1.0 };
        }
        let phi0 = lat0.to_radians();
        let n = phi0.sin();
        let t0 = (PI / 4.0 + phi0 / 2.0).tan();
        let rf = EARTH_R * phi0.cos() * t0.powf(n) / n;
        Frame { kind, lon0, lat0, n, rf, rho0: EARTH_R * phi0.cos() / n, cos_lat0: phi0.cos() }
    }
    pub fn equirect(lon0: f64, lat0: f64) -> Frame {
        Frame::new(FrameKind::Equirect, lon0, lat0)
    }
    pub fn lcc(lon0: f64, lat0: f64) -> Frame {
        Frame::new(FrameKind::Lcc, lon0, lat0)
    }
    pub fn merc() -> Frame {
        Frame::new(FrameKind::Merc, 0.0, 0.0)
    }
    /// The same origin in another frame.
    pub fn with_kind(&self, kind: FrameKind) -> Frame {
        Frame::new(kind, self.lon0, self.lat0)
    }

    /// Plane metres to longitude and latitude, degrees; any copy of a Mercator x, always to -180 to 180.
    pub fn to_lonlat(&self, x: f64, y: f64) -> (f64, f64) {
        match self.kind {
            FrameKind::Equirect => {
                let lat0 = self.lat0.to_radians();
                (self.lon0 + (x / (EARTH_R * lat0.cos())).to_degrees(), self.lat0 + (y / EARTH_R).to_degrees())
            }
            FrameKind::Lcc => {
                let dy = self.rho0 - y;
                let rho = x.hypot(dy);
                let theta = x.atan2(dy);
                let lat = 2.0 * (self.rf / rho).powf(1.0 / self.n).atan() - PI / 2.0;
                (self.lon0 + (theta / self.n).to_degrees(), lat.to_degrees())
            }
            FrameKind::Merc => ((near_x(x, 0.0) / EARTH_R).to_degrees(), (y / EARTH_R).sinh().atan().to_degrees()),
        }
    }

    /// Longitude and latitude, degrees, to plane metres. An equirectangular plane is cut at 180, wherever its origin is:
    /// the market's holds the whole world, so its cut must not lie where people live.
    pub fn from_lonlat(&self, lon: f64, lat: f64) -> (f64, f64) {
        match self.kind {
            FrameKind::Equirect => (
                EARTH_R * (lon - self.lon0).to_radians() * self.cos_lat0,
                EARTH_R * (lat - self.lat0).to_radians(),
            ),
            FrameKind::Lcc => {
                let rho = self.rf / (PI / 4.0 + lat.to_radians() / 2.0).tan().powf(self.n);
                let theta = self.n * wrap_lon(lon - self.lon0).to_radians();
                (rho * theta.sin(), self.rho0 - rho * theta.cos())
            }
            FrameKind::Merc => (EARTH_R * wrap_lon(lon).to_radians(), EARTH_R * lat.to_radians().sin().atanh()),
        }
    }

    /// `from_lonlat` for what lies round the origin, a pack's own cells and what is near them: also over 180 from it. A place
    /// farther off stays where `from_lonlat` has it.
    pub fn from_lonlat_near(&self, lon: f64, lat: f64) -> (f64, f64) {
        let d = lon - self.lon0;
        self.from_lonlat(if d.abs() > 360.0 - NEAR_LON { lon - 360.0 * d.signum() } else { lon }, lat)
    }

    /// The plane's width once round the world, metres, where it is as wide everywhere; infinite for a cone.
    pub fn round_m(&self) -> f64 {
        if self.kind == FrameKind::Lcc { f64::INFINITY } else { EARTH_R * 2.0 * PI * self.cos_lat0 }
    }

    /// How much longer a metre on the ground is drawn in the plane, east-west and north-south,
    /// at a latitude (degrees). Ground length = plane length / scale. Lcc is the same both ways.
    pub fn scale_at(&self, lat: f64) -> (f64, f64) {
        match self.kind {
            FrameKind::Equirect => (self.cos_lat0 / lat.to_radians().cos(), 1.0),
            FrameKind::Lcc => {
                let phi = lat.to_radians();
                let rho = self.rf / (PI / 4.0 + phi / 2.0).tan().powf(self.n);
                let k = self.n * rho / (EARTH_R * phi.cos());
                (k, k)
            }
            FrameKind::Merc => {
                let k = 1.0 / lat.to_radians().cos();
                (k, k)
            }
        }
    }

    /// True for the frame whose plane metres are not ground metres (Merc): its pieces of track
    /// carry ground lengths and its metre figures are scaled by `k` (geom.rs).
    pub fn scaled(&self) -> bool {
        self.kind == FrameKind::Merc
    }
}

/// How far round from its origin `from_lonlat_near` looks over 180, degrees: more than any pack reaches.
const NEAR_LON: f64 = 45.0;

/// A difference of longitudes the short way round, degrees.
pub fn wrap_lon(d: f64) -> f64 {
    let mut d = d % 360.0;
    if d > 180.0 {
        d -= 360.0;
    } else if d < -180.0 {
        d += 360.0;
    }
    d
}

/// Great-circle distance in metres on the sphere the frames use.
pub fn great_circle(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let (p1, p2) = (lat1.to_radians(), lat2.to_radians());
    let dl = (lon2 - lon1).to_radians();
    let a = ((p2 - p1) / 2.0).sin().powi(2) + p1.cos() * p2.cos() * (dl / 2.0).sin().powi(2);
    2.0 * EARTH_R * a.sqrt().asin()
}

#[cfg(test)]
mod tests {
    use super::*;

    const NYC: (f64, f64) = (-73.985, 40.758);

    /// docs/world.md "Track model (sim/src/track)"
    #[test]
    fn a_stored_x_homed_anywhere_folds_back_to_itself() {
        for k in [-20_015_114_442i64, -20_015_114_441, -8_235_972_317, -1, 0, 1, 7, 3_333_333_333, 20_015_114_441] {
            let x = k as f64 * 0.001;
            for lon in [-179.0f64, -30.0, 0.0, 45.5, 179.0] {
                let seam = EARTH_R * lon.to_radians();
                let at = home(x, seam);
                assert!((seam..seam + WORLD_W).contains(&at), "{x} from {seam}: {at}");
                assert_eq!(fold(at).to_bits(), x.to_bits(), "{x} from {seam}");
            }
        }
    }

    #[test]
    fn origin_maps_to_zero_in_both_frames() {
        for f in [Frame::equirect(NYC.0, NYC.1), Frame::lcc(NYC.0, NYC.1)] {
            let (x, y) = f.from_lonlat(NYC.0, NYC.1);
            assert!(x.abs() < 1e-6 && y.abs() < 1e-6, "{f:?} {x} {y}");
            let (lon, lat) = f.to_lonlat(0.0, 0.0);
            assert!((lon - NYC.0).abs() < 1e-12 && (lat - NYC.1).abs() < 1e-12);
        }
    }

    #[test]
    fn round_trips_to_a_micrometre_across_the_extent() {
        for f in [Frame::equirect(NYC.0, NYC.1), Frame::lcc(NYC.0, NYC.1)] {
            for lat in [35.8, 38.9, 39.9526, 40.758, 42.36, 44.0, 45.8] {
                for lon in [-90.0, -80.0, -75.1636, -73.985, -71.06, -65.0] {
                    let (x, y) = f.from_lonlat(lon, lat);
                    let (lo, la) = f.to_lonlat(x, y);
                    let (x2, y2) = f.from_lonlat(lo, la);
                    assert!((x - x2).hypot(y - y2) < 1e-6, "{f:?} {lon} {lat}: {x} {y} -> {x2} {y2}");
                    assert!((lo - lon).abs() < 1e-9 && (la - lat).abs() < 1e-9, "{f:?} {lon} {lat}: {lo} {la}");
                }
            }
        }
    }

    #[test]
    fn equirect_is_the_legacy_formula() {
        // The formula every save before T-125 assumes (app/src/game/coords.ts).
        let f = Frame::equirect(NYC.0, NYC.1);
        let (x, y) = f.from_lonlat(-75.1636, 39.9526);
        let rad = std::f64::consts::PI / 180.0;
        assert_eq!(x, 6371008.8 * (-75.1636 + 73.985) * rad * (40.758 * rad).cos());
        assert_eq!(y, 6371008.8 * (39.9526 - 40.758) * rad);
        // the market's plane goes on over the far side of its origin (106 E for New York), and is cut at 180
        let x = |lon: f64| f.from_lonlat(lon, 0.0).0;
        assert!((x(106.1) - x(105.9) - (x(0.2) - x(0.0))).abs() < 1e-6 && x(-179.9) < x(179.9));
        // a pack near 180 takes what lies near it on both sides, and leaves the rest where the plane has it
        let p = Frame::equirect(178.0, -17.0);
        let near = |lon: f64| p.from_lonlat_near(lon, -17.0).0;
        assert!((near(-179.0) - 3.0 * near(179.0)).abs() < 1e-6);
        for lon in [-130.0, 0.0, 100.0, 179.0] {
            assert_eq!(p.from_lonlat_near(lon, 5.0), p.from_lonlat(lon, 5.0));
        }
    }

    /// Values from PROJ 9 (pyproj 3.6.1, `+proj=lcc +lat_1=40.758 +lat_0=40.758 +lon_0=-73.985
    /// +R=6371008.8`), see notes/T-125.md for the script.
    #[test]
    fn lcc_matches_proj() {
        let f = Frame::lcc(NYC.0, NYC.1);
        for (lon, lat, x, y) in LCC_PROJ {
            let (px, py) = f.from_lonlat(*lon, *lat);
            assert!((px - x).abs() < 0.01 && (py - y).abs() < 0.01, "({lon},{lat}) {px} {py} vs {x} {y}");
        }
    }

    #[test]
    fn lcc_scale_is_one_plus_half_dlat_squared() {
        let f = Frame::lcc(NYC.0, NYC.1);
        assert!((f.scale_at(NYC.1).0 - 1.0).abs() < 1e-12);
        for dlat in [1.0f64, 2.0, 4.0, 5.0] {
            let k = f.scale_at(NYC.1 + dlat).0;
            let want = 1.0 + dlat.to_radians().powi(2) / 2.0;
            assert!((k - want).abs() < 1.2e-6 * dlat.powi(3), "dlat {dlat}: {k} vs {want}");
            let k = f.scale_at(NYC.1 - dlat).0;
            assert!((k - want).abs() < 1.2e-6 * dlat.powi(3), "dlat -{dlat}: {k} vs {want}");
        }
        // Measured on the ground: a 1 km step in the plane near Philadelphia, any direction.
        let (lon, lat) = (-75.1636, 39.9526);
        let (x, y) = f.from_lonlat(lon, lat);
        for th in [0.0f64, 0.7, 1.9, 3.0] {
            let (lo, la) = f.to_lonlat(x + 1000.0 * th.cos(), y + 1000.0 * th.sin());
            let ground = great_circle(lon, lat, lo, la);
            let k = f.scale_at(lat).0;
            assert!((1000.0 / ground - k).abs() < 2e-5, "{th}: {}", 1000.0 / ground);
        }
    }

    #[test]
    fn legacy_frame_is_off_by_the_cosine_ratio() {
        let f = Frame::equirect(NYC.0, NYC.1);
        let (kx, ky) = f.scale_at(39.9526);
        assert!((kx - 0.98813).abs() < 1e-4 && ky == 1.0, "{kx}");
    }

    /// (lon, lat, x, y) from PROJ.
    const LCC_PROJ: &[(f64, f64, f64, f64)] = &[
        (-73.985, 40.758, 0.0, 0.0),
        (-75.1636, 39.9526, -100470.111, -88884.804),
        (-74.7429, 40.2171, -64354.543, -59868.426),
        (-71.0589, 42.3601, 240472.637, 182178.277),
        (-77.0369, 38.9072, -264158.239, -201241.85),
        (-79.9959, 40.4406, -508301.948, -17879.352),
        (-87.6298, 41.8781, -1125352.859, 212217.906),
        (-73.5673, 45.5017, 32668.173, 528168.785),
        (-80.8431, 35.2271, -625136.579, -591508.916),
        (-65.0, 44.0, 718598.228, 397506.944),
    ];
}

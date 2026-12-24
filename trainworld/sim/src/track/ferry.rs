//! Ferry lines (T-2193, notes/T-2177.md 3): a line on water between ports. The app searches the route
//! (T-2192, notes/T-2177.md "F1 -> F2 route format") and hands over its points, each with a kind
//! (`K_*`) and the most the boat may do there; the sim takes them as they come and never sees the water.
//!
//! A port is a station of its own kind (`Network::is_port`): a node with no track, its landing on the
//! shore (the node, where riders walk to) and its berth in the water (`StationData::berth`), where
//! routes start and end. A ferry line's stops are its ports, in order; each is a `K_PORT` point of the
//! route at that port's berth.
//!
//! Between two points the boat runs at most the lower of their speeds; it accelerates and brakes at
//! `BOAT_A`, stops at each port and stands the line's dwell at those between its ends (`profile`).

use super::bus::{BusStop, Plan, KIND_STATION};
use super::net::{Issue, Network};
use super::profile::{Phase, Profile};

/// A point of the searched route.
pub const K_ROUTE: u8 = 0;
/// A port's berth: the boat stops.
pub const K_PORT: u8 = 1;
/// A waypoint: the route passes through it at its speed and does not stop.
pub const K_WAYPOINT: u8 = 2;

/// A boat's top speed, m/s: 45 km/h, 200 m or more from land (notes/T-2177.md 3.4, T-2450, T-3435).
pub const BOAT_TOP: f64 = 45.0 / 3.6;
/// The slowest speed a route point may ask for, m/s.
pub const BOAT_MIN: f64 = 0.25;
/// A boat's acceleration and braking, m/s²: 83 s and 521 m to reach 45 km/h.
pub const BOAT_A: f64 = 0.15;
/// The app's speed in narrow water (10 km/h, at 20 m from land or less) and the open-water speed an
/// `LFR1` save's routes were searched at (25 km/h), m/s.
const V_CHANNEL: f64 = 10.0 / 3.6;
const LFR1_TOP: f64 = 25.0 / 3.6;
/// The open-water speed an `LFR2` save's routes were searched at (32 km/h), m/s.
const LFR2_TOP: f64 = 32.0 / 3.6;

/// A route point's speed from an `LFR1` save, m/s, on today's curve: the same share of the way from
/// the channel speed to the top (T-2450). Exact for speeds set by room; a bend's limit is raised with
/// them, a little over √(0.3 r).
pub fn v_from_lfr1(v: f64) -> f64 {
    rescale(v, LFR1_TOP)
}
/// The same for an `LFR2` save, searched at 32 km/h (T-3435).
pub fn v_from_lfr2(v: f64) -> f64 {
    rescale(v, LFR2_TOP)
}
fn rescale(v: f64, old_top: f64) -> f64 {
    rescale_to(v, old_top, BOAT_TOP)
}
fn rescale_to(v: f64, old_top: f64, top: f64) -> f64 {
    if v <= V_CHANNEL { v } else { V_CHANNEL + (v - V_CHANNEL) * (top - V_CHANNEL) / (old_top - V_CHANNEL) }
}
/// A Small boat's top speed, m/s (T-3892): its route's speeds over `V_CHANNEL` are raised the same
/// share of the way to it (`Boat::v`).
pub const SMALL_TOP: f64 = 65.0 / 3.6;

/// A ferry line's boat (T-3892, notes/T-3892.md 2): its riders, speed, price, running cost and time
/// in port. A save writes `code` (`LFB1`); a line without one is Medium.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Boat {
    Small,
    #[default]
    Medium,
    Large,
}

impl Boat {
    pub const ALL: [Boat; 3] = [Boat::Small, Boat::Medium, Boat::Large];
    pub fn code(self) -> u8 {
        self as u8
    }
    pub fn from_code(c: u64) -> Option<Boat> {
        Boat::ALL.get(c as usize).copied()
    }
    /// Its riders as train cars' (`boarding::CRUSH_PER_CAR`): 160, 320 and 1,280 at the rated load.
    pub fn cars(self) -> u32 {
        match self { Boat::Small => 1, Boat::Medium => 2, Boat::Large => 8 }
    }
    /// The fleet its boats come from (`wasm::FLEETS`): Medium's is the one older saves' boats are in.
    pub fn fleet(self) -> usize {
        match self { Boat::Small => 5, Boat::Medium => 3, Boat::Large => 6 }
    }
    /// Price of one, US$M.
    pub fn price(self) -> f64 {
        use super::params::*;
        match self { Boat::Small => SMALL_BOAT_PRICE, Boat::Medium => BOAT_PRICE, Boat::Large => LARGE_BOAT_PRICE }
    }
    /// Running cost per boat-km, real US$.
    pub fn run_km(self) -> f64 {
        use super::params::*;
        match self { Boat::Small => SMALL_RUN_COST_BOAT_KM, Boat::Medium => RUN_COST_BOAT_KM, Boat::Large => LARGE_RUN_COST_BOAT_KM }
    }
    /// A new line's dwell at the ports between its ends and its turnaround, s: what choosing it sets.
    pub fn dwell_turn(self) -> (f32, f32) {
        match self { Boat::Large => (300.0, 1200.0), _ => (60.0, 300.0) }
    }
    /// Length, m (drawn only).
    pub fn len_m(self) -> f64 {
        match self { Boat::Small => 25.0, Boat::Medium => BOAT_LEN_M, Boat::Large => 90.0 }
    }
    /// The most this boat does where its route allows `v` (m/s, searched for a 45 km/h boat).
    pub fn v(self, v: f64) -> f64 {
        if self == Boat::Small { rescale_to(v, BOAT_TOP, SMALL_TOP) } else { v }
    }
}

/// A boat's length, m (drawn only): Medium's.
pub const BOAT_LEN_M: f64 = 35.0;
/// A port's platform length (`Network::platform_len`, which marks every station): a port has none,
/// and no rule reads it.
pub const PORT_PLATFORM: u16 = 1;
/// The farthest a berth may be from its landing, ground m: the app looks within 300 m.
pub const BERTH_MAX_M: f64 = 320.0;
/// The farthest a route's `K_PORT` point may be from its port's berth, ground m.
pub const BERTH_TOL_M: f64 = 50.0;
/// The shortest route a player may draw, ground m.
pub const MIN_ROUTE_M: f64 = 100.0;
/// The most points a route may have.
pub const MAX_ROUTE_POINTS: usize = 8000;
/// A ferry line's route: plane points in the network's frame, each with its `K_*` kind and the most
/// the boat may do there (m/s, on a mm/s grid so a save keeps it to the bit), and whether it is
/// constructed (it runs). Its ports are the line's stops.
#[derive(Clone, Debug, PartialEq)]
pub struct FerryRoute {
    pub points: Vec<[f64; 2]>,
    pub kinds: Vec<u8>,
    pub v: Vec<f32>,
    pub built: bool,
    /// T-3892: the line's boat.
    pub boat: Boat,
}

/// A speed as a route keeps it: m/s within `BOAT_MIN..=BOAT_TOP` on a mm/s grid; anything not a
/// positive number is the top speed.
pub fn quant_v(mps: f64) -> f32 {
    let v = if mps > 0.0 && mps.is_finite() { mps.clamp(BOAT_MIN, BOAT_TOP) } else { BOAT_TOP };
    ((v * 1000.0).round() / 1000.0) as f32
}

/// A kept speed in whole mm/s, as a save writes it.
pub fn v_mm(v: f32) -> u64 {
    (v as f64 * 1000.0).round().max(0.0) as u64
}

impl FerryRoute {
    /// A route with `kinds` and `v` cut or padded (route points at the top speed) to its points.
    pub fn new(points: Vec<[f64; 2]>, mut kinds: Vec<u8>, v: Vec<f64>, built: bool) -> FerryRoute {
        kinds.resize(points.len(), K_ROUTE);
        let mut v: Vec<f32> = v.into_iter().map(quant_v).collect();
        v.resize(points.len(), quant_v(BOAT_TOP));
        FerryRoute { points, kinds, v, built, boat: Boat::Medium }
    }
    /// Indices of the `K_PORT` points.
    pub fn port_points(&self) -> Vec<usize> {
        (0..self.points.len()).filter(|&i| self.kinds[i] == K_PORT).collect()
    }
}

/// Ground metres from the route's start at each point.
pub fn ground_cum(net: &Network, pts: &[[f64; 2]]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(pts.len());
    let mut g = 0.0;
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            let q = pts[i - 1];
            g += (p[0] - q[0]).hypot(p[1] - q[1]) / net.k_at(0.5 * (p[1] + q[1]));
        }
        cum.push(g);
    }
    cum
}

/// Ground metres between two plane points.
fn ground_m(net: &Network, a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1]) / net.k_at(0.5 * (a[1] + b[1]))
}

/// Whether a port's berth fits its landing: finite, inside the world, within `BERTH_MAX_M`.
pub fn berth_ok(net: &Network, landing: [f64; 2], berth: [f64; 2]) -> bool {
    berth.iter().all(|v| v.is_finite()) && net.inside_world(berth[0], berth[1]) && ground_m(net, landing, berth) <= BERTH_MAX_M
}

/// A loop (T-2899): four stops or more, the last port the first. Nothing else stores it.
pub fn is_closed(ports: &[u32]) -> bool {
    ports.len() >= 4 && ports.first() == ports.last()
}

/// Whether a route the player draws makes a line: `check`, and two ports or more with `MIN_ROUTE_M` between
/// its ends. Removing ports may leave a line less than that, which keeps it but doesn't run it.
pub fn check_drawn(net: &Network, l: u32, ports: &[u32], r: &FerryRoute) -> Result<(), Issue> {
    check(net, l, ports, r)?;
    if ports.len() < 2 {
        return Err(Issue::LineStops { line: l });
    }
    if ground_cum(net, &r.points).last().copied().unwrap_or(0.0) < MIN_ROUTE_M {
        return Err(Issue::LinePath { line: l });
    }
    Ok(())
}

/// Whether a ferry line's stops (`ports`) and route fit each other: no port twice in a row, at most
/// `MAX_ROUTE_POINTS` points inside the world, one `K_PORT` point per stop within `BERTH_TOL_M` of that
/// port's berth, and the route starting and ending at one (no stops: no points).
pub fn check(net: &Network, l: u32, ports: &[u32], r: &FerryRoute) -> Result<(), Issue> {
    let pts = &r.points;
    if pts.len() > MAX_ROUTE_POINTS || !pts.iter().all(|p| p[0].is_finite() && p[1].is_finite() && net.inside_world(p[0], p[1])) {
        return Err(Issue::LinePath { line: l });
    }
    // T-4374: each problem with the ports is its own issue, as a rail line's (`Network::check_route_with`)
    if let Some(&p) = ports.iter().find(|&&p| !net.is_port(p) || net.station_berth(p).is_none()) {
        return Err(Issue::StopNotStation { line: l, node: p });
    }
    if let Some(w) = ports.windows(2).find(|w| w[0] == w[1]) {
        return Err(Issue::StopTwice { line: l, node: w[0] });
    }
    let off = Issue::StopsOffPath { line: l };
    let at = r.port_points();
    let ends = |k: Option<&u8>| k.map_or(true, |&k| k == K_PORT);
    if at.len() != ports.len() || !ends(r.kinds.first()) || !ends(r.kinds.last()) {
        return Err(off);
    }
    for (&i, &p) in at.iter().zip(ports) {
        let Some(b) = net.station_berth(p) else { return Err(off) };
        if ground_m(net, pts[i], b) > BERTH_TOL_M {
            return Err(off);
        }
    }
    Ok(())
}

/// A ferry line's `stops` and route once the ports in `gone` (sorted) are removed: their points become
/// plain route, so the boat keeps the way it sails, and what is left past the first or last stop goes. A
/// port left twice in a row is one stop, without the trip out and back between; a loop starts at its first
/// port left, and one of three ports is a line of two on its shorter side.
pub fn without_ports(net: &Network, stops: &[u32], r: &FerryRoute, gone: &[u32]) -> (Vec<u32>, FerryRoute) {
    let lost = |p: u32| gone.binary_search(&p).is_ok();
    let mut kinds = r.kinds.clone();
    // (index into `way`, port)
    let mut at: Vec<(usize, u32)> = vec![];
    for (i, &p) in r.port_points().into_iter().zip(stops) {
        if lost(p) { kinds[i] = K_ROUTE } else { at.push((i, p)) }
    }
    let n = r.points.len();
    let mut way: Vec<usize> = (0..n).collect();
    if let Some(&(f, first)) = at.first().filter(|_| is_closed(stops) && lost(stops[0])) {
        // the route's first point is its last again, so one of them goes
        way = (f..n).chain(1..=f).collect();
        for a in &mut at {
            a.0 -= f;
        }
        at.push((n - 1, first));
    }
    let mut keep: Vec<usize> = vec![];
    let mut left: Vec<(usize, u32)> = vec![];
    let mut from = at.first().map_or(0, |a| a.0);
    for (i, p) in at {
        if left.last().map_or(true, |l| l.1 != p) {
            keep.extend(&way[if left.is_empty() { i } else { from + 1 }..=i]);
            left.push((keep.len() - 1, p));
        }
        from = i;
    }
    if let [a, b, c] = left[..] {
        if a.1 == c.1 {
            let cum = ground_cum(net, &keep.iter().map(|&i| r.points[i]).collect::<Vec<_>>());
            if cum[b.0] <= cum[c.0] - cum[b.0] {
                keep.truncate(b.0 + 1);
                left.pop();
            } else {
                keep.drain(..b.0);
                left.remove(0);
            }
        }
    }
    let route = FerryRoute {
        points: keep.iter().map(|&i| r.points[i]).collect(),
        kinds: keep.iter().map(|&i| kinds[i]).collect(),
        v: keep.iter().map(|&i| r.v[i]).collect(),
        built: r.built,
        boat: r.boat,
    };
    (left.into_iter().map(|a| a.1).collect(), route)
}

/// The boat's speed limits along a route, run 0's way: `(from, to, m/s)` ground metres from the start,
/// covering `[0, len]`: each stretch between two points at the lower of their speeds, as the route's
/// boat does them (`Boat::v`).
pub fn limits(r: &FerryRoute, cum: &[f64]) -> Vec<(f64, f64, f64)> {
    let mut out: Vec<(f64, f64, f64)> = vec![];
    for i in 1..r.points.len().min(cum.len()) {
        let (a, b, v) = (cum[i - 1], cum[i], r.boat.v(r.v[i - 1].min(r.v[i]) as f64));
        match out.last_mut() {
            Some(l) if l.2 == v => l.1 = b,
            _ if b > a => out.push((a, b, v)),
            _ => {}
        }
    }
    out
}

/// The same limits for the run from the other end.
pub fn reversed(iv: &[(f64, f64, f64)], len: f64) -> Vec<(f64, f64, f64)> {
    iv.iter().rev().map(|&(a, b, v)| (len - b, len - a, v)).collect()
}

fn push(out: &mut Vec<Phase>, t: f64, s: f64, v: f64, a: f64) {
    if let Some(l) = out.last() {
        if l.a == a && (l.v + l.a * (t - l.t) - v).abs() < 1e-6 {
            return;
        }
    }
    out.push(Phase { t, s, v, a });
}

fn accel(out: &mut Vec<Phase>, t: f64, x0: f64, x1: f64, u2: f64) -> f64 {
    if x1 <= x0 + 1e-12 {
        return t;
    }
    let (v0, v1) = (u2.max(0.0).sqrt(), (u2 + 2.0 * BOAT_A * (x1 - x0)).sqrt());
    push(out, t, x0, v0, BOAT_A);
    t + (v1 - v0) / BOAT_A
}

fn brake(out: &mut Vec<Phase>, t: f64, x0: f64, x1: f64, w2: f64) -> f64 {
    if x1 <= x0 + 1e-12 {
        return t;
    }
    let (v0, v1) = ((w2 + 2.0 * BOAT_A * (x1 - x0)).sqrt(), w2.max(0.0).sqrt());
    push(out, t, x0, v0, -BOAT_A);
    t + (v0 - v1) / BOAT_A
}

/// From standstill to standstill through intervals `(x0, x1, v)`, accelerating and braking at
/// `BOAT_A`: `profile::segment` with one rate. Returns the end time.
fn segment(iv: &[(f64, f64, f64)], mut t: f64, out: &mut Vec<Phase>) -> f64 {
    let (m, a2) = (iv.len(), 2.0 * BOAT_A);
    if m == 0 {
        return t;
    }
    let mut fw = vec![0.0; m];
    let mut f = 0.0f64;
    for k in 0..m {
        let v2 = iv[k].2 * iv[k].2;
        fw[k] = f.min(v2);
        f = (fw[k] + a2 * (iv[k].1 - iv[k].0)).min(v2);
    }
    let mut bend = vec![0.0; m];
    let mut b = 0.0f64;
    for k in (0..m).rev() {
        let v2 = iv[k].2 * iv[k].2;
        bend[k] = b.min(v2);
        b = (bend[k] + a2 * (iv[k].1 - iv[k].0)).min(v2);
    }
    for k in 0..m {
        let (xa, xb, vl) = iv[k];
        let (v2, u2, w2, len) = (vl * vl, fw[k], bend[k], xb - xa);
        let s_fv = xa + (v2 - u2).max(0.0) / a2;
        let s_bv = xb - (v2 - w2).max(0.0) / a2;
        if s_fv <= s_bv {
            t = accel(out, t, xa, s_fv, u2);
            if s_bv > s_fv {
                push(out, t, s_fv, vl, 0.0);
                t += (s_bv - s_fv) / vl;
            }
            t = brake(out, t, s_bv, xb, w2);
        } else {
            let sx = if u2 >= w2 + a2 * len {
                xa
            } else if u2 + a2 * len <= w2 {
                xb
            } else {
                xa + ((w2 - u2 + a2 * len) / (2.0 * a2)).clamp(0.0, len)
            };
            t = accel(out, t, xa, sx, u2);
            t = brake(out, t, sx, xb, w2);
        }
    }
    t
}

/// The intervals of `iv` inside `[a, b]`.
fn clip(iv: &[(f64, f64, f64)], a: f64, b: f64) -> Vec<(f64, f64, f64)> {
    let lo = iv.partition_point(|x| x.1 <= a);
    iv[lo..].iter().take_while(|x| x.0 < b).map(|&(x0, x1, v)| (x0.max(a), x1.min(b), v)).filter(|x| x.1 > x.0).collect()
}

/// A boat's trip over stops at ground offsets `stop_s` (ascending) under limits `iv`, standing
/// `dwell[i]` at each stop between the ends.
pub fn profile(iv: &[(f64, f64, f64)], stop_s: &[f64], dwell: &[f64]) -> Profile {
    let n = stop_s.len();
    let mut p = Profile::default();
    if n < 2 {
        return p;
    }
    let mut t = 0.0;
    p.arr.push(0.0);
    p.dep.push(0.0);
    for i in 0..n - 1 {
        t = segment(&clip(iv, stop_s[i], stop_s[i + 1]), t, &mut p.phases);
        p.arr.push(t);
        let stand = if i + 1 < n - 1 { dwell.get(i + 1).copied().unwrap_or(0.0).max(0.0) } else { 0.0 };
        if stand > 0.0 {
            p.phases.push(Phase { t, s: stop_s[i + 1], v: 0.0, a: 0.0 });
            p.dwell += stand;
            t += stand;
        }
        p.dep.push(t);
    }
    p.phases.push(Phase { t, s: stop_s[n - 1], v: 0.0, a: 0.0 });
    p.duration = t;
    p
}

/// A ferry line's stops as the service keeps them (`Plan`, as a bus line's): each port at its landing,
/// `s` its berth's ground metres along the route; `cum` the ground metres at each point.
pub fn plan(net: &Network, ports: &[u32], r: &FerryRoute) -> Plan {
    let cum = ground_cum(net, &r.points);
    let stops = r
        .port_points()
        .iter()
        .zip(ports)
        .map(|(&i, &p)| BusStop { id: p, s: cum[i], x: net.node_x[p as usize], y: net.node_y[p as usize], kind: KIND_STATION, station: Some(p), cover: None, keep: None })
        .collect();
    Plan { stops, street: vec![], len: cum.last().copied().unwrap_or(0.0), cum, reach: vec![], first_off: false }
}

#[cfg(test)]
mod tests;

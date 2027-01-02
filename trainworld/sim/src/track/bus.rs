//! Bus lines (T-1464, T-1465, notes/T-1445.md): a line with no track, over a route the player
//! draws. Between two clicked points (its corners) the route follows the roads where the app found
//! a road path (`K_ROAD`: the road length is the drawn length) and runs straight elsewhere, where
//! the road length is the drawn length times `ROAD_FACTOR`. The road length sets the run time, the
//! price and the running cost. A hop between two stops takes the car's time over its road, by
//! demand's car model with the streets it crosses (`Pace`, `streets.rs`), at the bus's share of the
//! car's speed, plus `streets::BUS_STOP_S` for the stop (T-2904). Automatic stops count that cost
//! every `STREET_STOP_M` of road. The bus stands the line's dwell at the train stations it meets
//! and `STREET_DWELL_S` at each other stop (within the hop's time). A type of bus can stand longer
//! at every stop (`BusSpec::stop_extra_s`).
//!
//! The automatic stops (`plan`): the train stations a route passes within `STATION_REACH_M`, its
//! ends, a stop where it crosses another bus route, and street stops every `STREET_STOP_M` or so
//! between; demand sees every one (T-3924). Every point of the route belongs to its nearest stop that is
//! not a station (the stop's `cover`), so a home near the route walks to the route and rides from there.

pub mod busway;
pub mod keep;
pub mod lanes;

use super::net::Network;
use super::params::{ART_BUS_CRUSH, BUSWAY_STOP_EXTRA_S, BUS_CRUSH, DOUBLE_BUS_CRUSH, DOUBLE_BUS_STOP_EXTRA_S};
use super::profile::{Phase, Profile};
use std::f64::consts::PI;
use super::streets::{brt_in_town, bus_kmh_at, bus_trunk_kmh, busway_kmh, car_main_kmh, lane_kmh, BUS_LANE_KMH, BUS_STOP_LOCAL_M, BUS_STOP_S, CAR_END_M,CAR_LOCAL_M, CAR_OPEN_KMH, CAR_TOWN_KMH};

/// Road metres of a route that share one speed (`Pace`).
const PACE_STEP_M: f64 = 100.0;
/// Road metres per drawn metre on a straight stretch of route: a diagonal across a grid runs
/// 1.27-1.41, a stretch drawn along the streets 1.0. A stretch the app laid along the roads
/// (`K_ROAD`) counts at 1.0.
pub const ROAD_FACTOR: f64 = 1.2;
/// A route point the player clicked (the app keeps these to draw the route again).
pub const K_CORNER: u8 = 1;
/// The route up to this point follows roads: its road length is its drawn length.
pub const K_ROAD: u8 = 2;
/// The stretch up to this point is on a trunk road (T-2904). A save from before has none.
pub const K_TRUNK: u8 = 4;
/// Only stretches routed along a busway can require its construction. A nearby road never does.
pub const K_BUSWAY: u8 = 8;

#[derive(Default)]
pub struct BuswayUse {
    pub edges: Vec<u32>,
    pub built_m: f64,
    pub planned_m: f64,
}

pub fn route_busways(net: &Network, ways: &busway::Busways, pts: &[[f64; 2]], kinds: &[u8]) -> BuswayUse {
    let mut usage = BuswayUse::default();
    for (p, kind) in pts.windows(2).zip(kinds.iter().skip(1)) {
        if kind & K_BUSWAY == 0 {
            continue;
        }
        let (dx, dy) = (p[1][0] - p[0][0], p[1][1] - p[0][1]);
        let length = dx.hypot(dy) / net.k_at((p[0][1] + p[1][1]) * 0.5);
        let n = (length / busway::SAMPLE_M).ceil() as usize;
        if n == 0 { continue }
        let (mut built, mut planned) = (0usize, 0usize);
        for j in 0..n {
            let t = (j as f64 + 0.5) / n as f64;
            let (x, y) = (p[0][0] + t * dx, p[0][1] + t * dy);
            if let Some(e) = ways.nearest(x, y, dx, dy, net.k_at(y)) {
                if usage.edges.last() != Some(&e) {
                    usage.edges.push(e);
                }
                if net.edge_built[e as usize] {
                    built += 1;
                } else if !net.edge_off[e as usize] {
                    planned += 1;
                }
            }
        }
        let road = length * road_factor(*kind);
        usage.built_m += road * (built as f64 / n as f64);
        usage.planned_m += road * (planned as f64 / n as f64);
    }
    usage.edges.sort_unstable();
    usage.edges.dedup();
    usage
}

fn road_factor(kind: u8) -> f64 {
    if kind & K_ROAD != 0 { 1.0 } else { ROAD_FACTOR }
}

/// A train station this near the route (ground m) is a stop.
pub const STATION_REACH_M: f64 = 200.0;
pub const HAND_STATION_REACH_M: f64 = 120.0;
/// Street stops along the road, m.
pub const STREET_STOP_M: f64 = 400.0;
/// Seconds a bus stands at a street stop, taken out of the hop's running time (T-1798).
pub const STREET_DWELL_S: f64 = 20.0;
/// Two stations closer than this along the road: the bus stops at the one nearer the route.
const STATION_GAP_M: f64 = 100.0;
/// A stop of the line this near a crossing (ground m, from where riders change: a station's own place)
/// is its stop there (T-2952): half demand's `station_merge_m`, so two lines' stops at one crossing are
/// always within its merge of each other.
const CROSS_NEAR_M: f64 = 50.0;
/// A stop on a line with its own spacing (`BusRoute::spacing`) serves this far of the route each
/// way, m: what stops further apart than twice this leave between them has no bus (T-2885).
const SPACED_COVER_M: f64 = 400.0;
/// The closest and farthest apart a player may set a line's stops, m.
pub const SPACING_MIN_M: u32 = 400;
pub const SPACING_MAX_M: u32 = 100_000;
/// The most stops `plan` gives a line with its own spacing: stop ids hold 1,024 a line.
const SPACED_MAX_STOPS: f64 = 1000.0;
/// The most stops a player may place on a line (T-2891): stop ids hold 1,024 a line.
pub const HAND_MAX_STOPS: usize = 1000;
/// No two stops placed by hand come closer than this along the road, m.
pub const HAND_GAP_M: f64 = 50.0;
/// Straight-line distances (m) within which the page asks `bus_stop_try`: near an existing stop,
/// near a removed start (which may be merged into a station), or near a served station pass.
pub const HAND_TRY_STOP_M: f64 = HAND_GAP_M + NEAR_PASS_M;
pub const HAND_TRY_START_M: f64 = STATION_REACH_M + HAND_GAP_M;
pub const HAND_TRY_STATION_M: f64 = HAND_STATION_REACH_M + NEAR_PASS_M;
/// Road metres along a Manual route between two passes of the same station for each to be its own stop.
pub const REPASS_M: f64 = 1000.0;
/// Ground metres within which a street stop's stored boarding/disembarking restriction matches a plan stop (T-4333).
pub const ONLY_MATCH_M: f64 = HAND_GAP_M * 0.5;
/// A bus's length, m.
pub const BUS_LEN_M: f64 = 12.0;

/// The type of bus a line runs. What differs between types is in `spec`, which the app reads as `BUS_TYPES`
/// (`app_tables.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BusSize {
    #[default]
    Standard,
    Articulated,
    DoubleDecker,
}

/// One type of bus. Its price and running cost are its fleet's.
pub struct BusSpec {
    /// Riders it takes at crush.
    pub crush: f64,
    pub len_m: f64,
    /// Its fleet number (`wasm::FLEET_ROWS`). Spares are shared between the lines running the type.
    pub fleet: usize,
    /// Seconds it stands at each stop beyond a Standard bus.
    pub stop_extra_s: f64,
}

impl BusSize {
    pub const ALL: [BusSize; 3] = [BusSize::Standard, BusSize::Articulated, BusSize::DoubleDecker];
    pub fn code(self) -> u8 {
        self as u8
    }
    pub fn from_code(c: u64) -> Option<BusSize> {
        BusSize::ALL.get(c as usize).copied()
    }
    pub const fn spec(self) -> BusSpec {
        match self {
            BusSize::Standard => BusSpec { crush: BUS_CRUSH, len_m: BUS_LEN_M, fleet: 2, stop_extra_s: 0.0 },
            BusSize::Articulated => BusSpec { crush: ART_BUS_CRUSH, len_m: 18.0, fleet: 7, stop_extra_s: 0.0 },
            BusSize::DoubleDecker => BusSpec { crush: DOUBLE_BUS_CRUSH, len_m: 13.0, fleet: 12, stop_extra_s: DOUBLE_BUS_STOP_EXTRA_S },
        }
    }
}
/// The shortest route, ground m.
pub const MIN_ROUTE_M: f64 = 100.0;
/// The most points a route may have (a road-following route has many).
pub const MAX_ROUTE_POINTS: usize = 8000;
/// Ids of the stops that are no station: `STOP_ID_BASE | line << 10 | index`, never a node id.
pub const STOP_ID_BASE: u32 = 1 << 30;

pub fn stop_id(line: u32, k: usize) -> u32 {
    STOP_ID_BASE | (line << 10) | (k as u32 & 1023)
}
pub fn is_stop_id(id: u32) -> bool {
    id >= STOP_ID_BASE
}

/// A boarding-only or disembarking-only mark of a stop at no station: the stop's point on the route, both runs' kinds
/// (`pack_only`), and the one direction the stop served when it was marked (`Serves::way`), None for a stop both ways.
pub type StreetMark = ([f64; 2], u8, Option<f64>);

/// The stop of `plan` a street stop's `mark` is on (T-4333), by index, at every pass that serves what it serves: the nearest
/// within `ONLY_MATCH_M` ground metres that is no station's and serves the mark's direction; of two as near, the first.
pub fn marked(net: &Network, plan: &Plan, mark: &StreetMark) -> Vec<usize> {
    let &(pt, _, way) = mark;
    let k = net.k_at(pt[1]);
    let off = |s: &BusStop| crate::track::frame::wrap_dx(s.x - pt[0]).hypot(s.y - pt[1]) / k;
    let of = Serves { way, ..Serves::BOTH };
    let near: Vec<usize> = (0..plan.stops.len()).filter(|&i| {
        let s = &plan.stops[i];
        s.station.is_none() && off(s) <= ONLY_MATCH_M && s.serves.meets(&of)
    }).collect();
    let nearest = near.iter().copied().min_by(|&i, &j| off(&plan.stops[i]).total_cmp(&off(&plan.stops[j])));
    near.into_iter().filter(|&i| nearest.is_some_and(|n| plan.stops[n].serves.way == plan.stops[i].serves.way)).collect()
}

/// A mark's `kinds` once its stop is made by the runs `now` instead of `was`: where they are the other run (for a stop in both,
/// where `turned` says each pass changes run), its setting goes with it. With none on the runs it was made by, the other keeps its own.
pub(crate) fn moved_only(kinds: u8, was: u8, now: u8, turned: bool) -> u8 {
    if !(matches!((was, now), (1, 2) | (2, 1)) || (was, now) == (3, 3) && turned) {
        return kinds;
    }
    let (k0, k1) = crate::track::net::unpack_only(kinds);
    let moved = crate::track::net::pack_only(if was & 2 != 0 { k1 } else { 0 }, if was & 1 != 0 { k0 } else { 0 });
    if moved == 0 { kinds } else { moved }
}

/// The runs that make any of `plan`'s stops `ks`, as `Serves::runs`.
pub(crate) fn runs_at(plan: &Plan, ks: impl IntoIterator<Item = usize>) -> u8 {
    ks.into_iter().fold(0, |runs, k| runs | plan.stops[k].serves.runs)
}

/// The boarding-only and disembarking-only marks of a line, its stations' and its street stops', whose route `old` is drawn
/// again as `new`: where a stop's buses are now the other run's, its setting is too. `street` are the marks on `old` and on `new`.
pub(crate) fn redrawn_only(net: &Network, l: u32, [old, new]: [&BusRoute; 2], station: &mut [(u32, u8)], street: Vec<(StreetMark, StreetMark)>) -> Vec<StreetMark> {
    if station.is_empty() && street.is_empty() {
        return vec![];
    }
    let plans = [old, new].map(|r| plan_route(net, l, r, r.built));
    let gap = |a: Option<&[f64; 2]>, b: Option<&[f64; 2]>| a.zip(b).map_or(0.0, |(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]));
    let (a, b) = (&old.points, &new.points);
    let from_other_end = !is_closed(a) && !is_closed(b) && gap(a.first(), b.last()) + gap(a.last(), b.first()) < gap(a.first(), b.first()) + gap(a.last(), b.last());
    let after = |kinds: u8, was: u8, now: u8| moved_only(kinds, was, now, from_other_end);
    for (n, kinds) in station {
        let [was, now] = [0, 1].map(|i| runs_at(&plans[i], (0..plans[i].stops.len()).filter(|&k| plans[i].stops[k].station == Some(*n))));
        *kinds = after(*kinds, was, now);
    }
    let runs = |i: usize, m: &StreetMark| runs_at(&plans[i], marked(net, &plans[i], m));
    street.into_iter().map(|(was, now)| (now.0, after(now.1, runs(0, &was), runs(1, &now)), now.2)).collect()
}

/// T-4333: match a bus line's station restrictions (`station_only`, by node id) and street-stop restrictions
/// (`street_only`, by route point `[x, y]`) onto `plan`'s current stop ids, one `(stop_id, packed_kind)` per stop.
/// A street stop's mark is on all its passes, so circles and looping-back routes restrict all visits alike.
pub fn resolve_only(net: &Network, plan: &Plan, station_only: &[(u32, u8)], street_only: &[StreetMark]) -> Vec<(u32, u8)> {
    let mut out: Vec<(u32, u8)> = Vec::with_capacity(station_only.len() + street_only.len());
    for &(node, k) in station_only {
        if crate::track::net::only_valid(k) && !is_stop_id(node) && plan.stops.iter().any(|s| s.station == Some(node)) && !out.iter().any(|x| x.0 == node) {
            out.push((node, k));
        }
    }
    for mark in street_only.iter().filter(|m| crate::track::net::only_valid(m.1)) {
        for i in marked(net, plan, mark) {
            let id = plan.stops[i].id;
            // (two one way stops' marks, where the two are joined: each run keeps its own)
            match out.iter_mut().find(|x| x.0 == id) {
                Some(x) => x.1 = [3, 12].into_iter().fold(x.1, |k, run| if k & run == 0 { k | (mark.1 & run) } else { k }),
                None => out.push((id, mark.1)),
            }
        }
    }
    out
}

/// A stop the player placed on a Manual line: its point on the route, and what it is at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandStop {
    pub mark: u32,
    pub p: [f64; 2],
    pub at: HandAt,
    /// The one direction on the road it serves, as the plane heading a bus drives there (radians); None: both ways.
    pub way: Option<f64>,
}

/// Which buses stop at a stop, whatever chose it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Serves {
    /// A bit per run of the line: 1 out, 2 back.
    pub runs: u8,
    /// The direction the player chose, where a bus drives that way; None: every way a bus comes.
    pub way: Option<f64>,
}

impl Serves {
    pub const BOTH: Serves = Serves { runs: 3, way: None };
    /// Whether one bus can stop at both going the same way, so that they are too close within `HAND_GAP_M`.
    fn meets(&self, o: &Serves) -> bool {
        self.runs & o.runs != 0 && !matches!((self.way, o.way), (Some(a), Some(b)) if along(a, b + PI))
    }
}

/// Whether two headings run the same way along a road, within 90 degrees.
pub fn along(a: f64, b: f64) -> bool {
    (a - b).cos() > 1e-9
}

/// The direction of the road at road metre `s` of a route with road metres `cum`, radians in the plane: the stretch before
/// the point and the one after it together, so a bus coming back over a corner drives exactly the opposite way. None
/// where the route turns round (sharper than 150 degrees).
pub fn heading_at(pts: &[[f64; 2]], cum: &[f64], s: f64) -> Option<f64> {
    /// Road metres each side of the point.
    const SIDE_M: f64 = 0.5;
    let n = pts.len().min(cum.len());
    if n < 2 {
        return None;
    }
    let (len, closed) = (cum[n - 1], is_closed(pts));
    let unit = |s: f64| {
        let s = if closed { s.rem_euclid(len) } else { Some(s).filter(|s| (0.0..=len).contains(s))? };
        let i = cum[..n].partition_point(|&c| c <= s).clamp(1, n - 1);
        let (dx, dy) = (pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
        let d = dx.hypot(dy);
        (d > 0.0).then(|| (dx / d, dy / d))
    };
    let sides = [unit(s - SIDE_M), unit(s + SIDE_M)];
    let (x, y) = sides.iter().flatten().fold((0.0, 0.0), |a, u| (a.0 + u.0, a.1 + u.1));
    (x.hypot(y) > 0.5).then(|| y.atan2(x))
}

/// What a placed stop, or a route's end, is at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HandAt {
    /// The street: a station near it takes it, one built later too.
    Near,
    /// This very point (Ctrl+click): never a station's.
    Exact,
    /// This station (its stop node), wherever the route can serve it, whatever is built nearer; else as `Near`.
    Station(u32),
}

/// A bus line's route: plane points in the network's frame, each with its `K_*` bits (`kinds`, as
/// long as `points`), whether it is constructed (paid for; it runs), how far apart the player set
/// its stops, m (`spacing`, 0: they place themselves, T-2885), and the stops the player placed
/// between its ends (`hand`, T-2891: in the order placed; `spacing` is then 0).
#[derive(Clone, Debug, PartialEq)]
pub struct BusRoute {
    pub marks: [u32; 3],
    pub points: Vec<[f64; 2]>,
    pub kinds: Vec<u8>,
    pub built: bool,
    pub spacing: u32,
    pub hand: Option<Vec<HandStop>>,
    /// T-2939: the hand-placed stops of the last time this line was by hand, given back when it is chosen
    /// again. Not saved: it lasts as long as the session.
    pub hand_kept: Vec<HandStop>,
    /// T-7544: what the route's start and end were at when drawn there (`Near` or `Station`), under every stop rule; a
    /// loop has the first only. Saved, in its own block.
    pub ends: [HandAt; 2],
    /// T-4380: on a by-hand line the route's start is no stop (the player took it out); the line still runs from it and
    /// its first stop is the first of `hand`. Saved, in its own block; never for a loop.
    pub first_off: bool,
    /// T-3907: bus lanes along the whole route (BRT): its buses never run under `streets::lane_kmh(true)`, and
    /// the route costs `BRT_COST_PER_KM` more a road-km and its upkeep is `UPKEEP_BRT_KM` a road-km.
    pub brt: bool,
    /// T-3944: on a constructed route only, its BRT lanes are in the blueprint (`brt` stays false until
    /// Construct builds them): priced as blueprint (kind 16), drawn as blueprint, no speed or charge yet.
    pub brt_bp: bool,
    /// T-4333: per-direction boarding-only / disembarking-only marks on non-station stops, keyed by the
    /// stop's route point `[x, y]` so they survive stop-list shifts (station edits, BRT toggles, route redraws,
    /// line copies). Station stops live in `LineData::only` by node id.
    pub only: Vec<StreetMark>,
    /// The type of bus it runs. Saved, in its own block.
    pub size: BusSize,
}

impl BusRoute {
    /// A route with `kinds` cut or padded (with plain corners) to its points.
    pub fn new(points: Vec<[f64; 2]>, mut kinds: Vec<u8>, built: bool) -> BusRoute {
        kinds.resize(points.len(), K_CORNER);
        BusRoute { points, kinds, built, marks: [0; 3], spacing: 0, hand: None, hand_kept: vec![], ends: STREET_ENDS, first_off: false, brt: false, brt_bp: false, only: vec![], size: BusSize::Standard }
    }

    fn has_half_slot(&self) -> bool {
        self.hand.is_some() && is_closed(&self.points)
    }

    pub(crate) fn stop_marks(&self) -> impl Iterator<Item = u32> + '_ {
        let mut slots = self.marks;
        if !self.has_half_slot() {
            slots[2] = 0;
        }
        slots.into_iter().chain(self.hand.iter().flatten().map(|h| h.mark))
    }

    pub(crate) fn assign_marks(&mut self, names: &mut Vec<String>) {
        let n = if self.has_half_slot() { 3 } else { 2 };
        for mark in self.marks[..n].iter_mut().chain(self.hand.iter_mut().flatten().map(|h| &mut h.mark)) {
            if *mark == 0 {
                names.push(String::new());
                *mark = names.len() as u32;
            }
        }
    }
    /// The stops the player placed, kept ones included.
    pub fn placed_mut(&mut self) -> impl Iterator<Item = &mut HandStop> {
        self.hand.iter_mut().flatten().chain(&mut self.hand_kept)
    }
    /// What each placed stop and end is at: everywhere the route stores a station.
    pub fn stations_mut(&mut self) -> impl Iterator<Item = &mut HandAt> {
        self.hand.iter_mut().flatten().chain(&mut self.hand_kept).map(|h| &mut h.at).chain(&mut self.ends)
    }
    /// Whether a placed stop or an end is stored as `node`'s.
    pub fn placed_at(&self, node: u32) -> bool {
        self.hand.iter().flatten().chain(&self.hand_kept).map(|h| &h.at).chain(&self.ends).any(|&at| at == HandAt::Station(node))
    }
    /// T-3944: BRT asked for, built or in the blueprint: the lanes `Network::brt_order(false)` counts.
    pub fn brt_any(&self) -> bool {
        self.brt || self.brt_bp
    }
    /// T-3944: its BRT lanes are constructed: a constructed route on BRT.
    pub fn lanes_built(&self) -> bool {
        self.brt && self.built
    }
    pub fn rule(&self) -> StopRule<'_> {
        match &self.hand {
            Some(h) => StopRule::Hand(h, self.first_off),
            None if self.spacing > 0 => StopRule::Spaced(self.spacing),
            None => StopRule::Auto,
        }
    }
}

/// How a line's stops are placed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StopRule<'a> {
    Auto,
    /// About this many metres apart (T-2885).
    Spaced(u32),
    /// At these places between the route's ends (T-2891); the flag: the route's start is no stop (T-4380).
    Hand(&'a [HandStop], bool),
}

impl StopRule<'_> {
    /// `passes`'s `sep`.
    fn sep(&self) -> f64 {
        if matches!(self, StopRule::Hand(..)) { REPASS_M } else { f64::INFINITY }
    }
}

/// The ends of a route drawn to no station (`BusRoute::ends`).
pub const STREET_ENDS: [HandAt; 2] = [HandAt::Near; 2];

/// `m` as a line's stop spacing: the least spacing, `SPACING_MIN_M`, is the automatic rule and stored
/// as 0 (T-2947); anything wider stays inside the limits.
pub fn spacing_from(m: f64) -> u32 {
    if m > SPACING_MIN_M as f64 { (m.round() as u32).clamp(SPACING_MIN_M + 1, SPACING_MAX_M) } else { 0 }
}

pub const KIND_END: u8 = 0;
pub const KIND_STATION: u8 = 1;
pub const KIND_MIDDLE: u8 = 2;
pub const KIND_CROSSING: u8 = 3;
/// T-4080: while planning only, a stop held at a kept stop (`keep`); it comes out as `KIND_MIDDLE`.
const KIND_KEPT: u8 = 4;

/// One of the stops demand sees.
#[derive(Clone, Debug, PartialEq)]
pub struct BusStop {
    pub id: u32,
    /// Road metres from the route's start.
    pub s: f64,
    /// Where the bus stops: always a point on the route, at a station the route's point nearest it
    /// (T-2982). Riders at a station stop change from the station's node (`station`) as before.
    pub x: f64,
    pub y: f64,
    pub kind: u8,
    pub station: Option<u32>,
    /// The stretch of the route (road metres from its start) whose homes walk to the route and
    /// ride from this stop; None at a station, which riders reach on foot.
    pub cover: Option<[f64; 2]>,
    /// T-4080: the kept stop this stop is (`bus::keep`): the one it was held at, else the nearest within
    /// `keep::KEEP_M`; None at a station.
    pub keep: Option<u32>,
    pub serves: Serves,
}

/// One pass of a bus route within `STATION_REACH_M` of a station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Reach {
    pub node: u32,
    /// Road metres along the route at this pass's nearest point.
    pub s: f64,
    pub unbuilt: bool,
}

/// A route's stops: those demand sees, the street stops between (road m from the start), and the
/// road length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    pub stops: Vec<BusStop>,
    pub street: Vec<f64>,
    pub len: f64,
    /// Road metres from the start at each of the route's points.
    pub cum: Vec<f64>,
    /// The stations the route passes within `STATION_REACH_M`, in road order: those the line stops at by itself, or on
    /// a Manual line every one a stop can be placed at (a loop's anchor taken out), plus any skipped BRT stations.
    pub reach: Vec<Reach>,
    /// T-4380: whether the route's start stop was actually dropped (open by-hand route with a placed stop).
    pub first_off: bool,
}

/// A route's points with their ground and road metres from the start.
pub struct Poly<'a> {
    pub pts: &'a [[f64; 2]],
    /// ground metres
    pub cum: Vec<f64>,
    /// road metres: each stretch's ground length times 1.0 on road, `ROAD_FACTOR` otherwise
    pub road: Vec<f64>,
}

/// The point `s` road metres along a route whose points have road metres `cum`.
pub fn at_road(pts: &[[f64; 2]], cum: &[f64], s: f64) -> (f64, f64) {
    let n = pts.len().min(cum.len());
    if n == 0 {
        return (0.0, 0.0);
    }
    if n == 1 || s <= 0.0 {
        return (pts[0][0], pts[0][1]);
    }
    let i = cum[..n].partition_point(|&c| c <= s).clamp(1, n - 1);
    let (a, b) = (pts[i - 1], pts[i]);
    let seg = cum[i] - cum[i - 1];
    let t = if seg > 0.0 { ((s - cum[i - 1]) / seg).clamp(0.0, 1.0) } else { 0.0 };
    use super::frame::{canon_x, wrap_dx};
    (canon_x(a[0] + t * wrap_dx(b[0] - a[0])), a[1] + t * (b[1] - a[1]))
}

impl<'a> Poly<'a> {
    /// `kinds[i]` has `K_ROAD` when the stretch ending at point i follows roads; a missing entry is
    /// a straight stretch.
    pub fn new(net: &Network, pts: &'a [[f64; 2]], kinds: &[u8]) -> Poly<'a> {
        let mut cum = Vec::with_capacity(pts.len());
        let mut road = Vec::with_capacity(pts.len());
        let (mut g, mut r) = (0.0, 0.0);
        for (i, p) in pts.iter().enumerate() {
            if i > 0 {
                let q = pts[i - 1];
                let d = (p[0] - q[0]).hypot(p[1] - q[1]) / net.k_at(0.5 * (p[1] + q[1]));
                g += d;
                r += d * road_factor(kinds.get(i).copied().unwrap_or(0));
            }
            cum.push(g);
            road.push(r);
        }
        Poly { pts, cum, road }
    }
    /// Ground metres.
    pub fn len(&self) -> f64 {
        self.cum.last().copied().unwrap_or(0.0)
    }
    /// Road metres.
    pub fn road_len(&self) -> f64 {
        self.road.last().copied().unwrap_or(0.0)
    }
    /// The point `s` road metres from the start.
    pub fn at_road(&self, s: f64) -> (f64, f64) {
        at_road(self.pts, &self.road, s)
    }
    /// The route's nearest point to (x, y): road metres from the start and ground distance.
    pub fn project(&self, net: &Network, x: f64, y: f64) -> (f64, f64) {
        self.project_in(net, x, y, 1, self.pts.len())
    }
    /// T-3109: `project` on each pass of a route that loops back (`loop_back_at`): the way out, the loop and the way
    /// back, so a place on the way out and back is on both; on any other route the one nearest point.
    pub fn project_passes(&self, net: &Network, x: f64, y: f64) -> Vec<(f64, f64)> {
        let n = self.pts.len();
        match loop_back_at(self.pts) {
            Some(k) => [(1, k + 1), (k + 1, n - k), (n - k, n)].iter().map(|&(a, b)| self.project_in(net, x, y, a, b)).collect(),
            None => vec![self.project(net, x, y)],
        }
    }
    /// The nearest point `(s, d)` (road metres, ground distance) of each contiguous run of stretches
    /// within `within` ground metres of `(x, y)`, merging runs closer than `sep` road metres into the
    /// nearer one (around the loop on a closed route).
    pub fn passes_within(&self, net: &Network, x: f64, y: f64, within: f64, sep: f64) -> Vec<(f64, f64)> {
        let closed = is_closed(self.pts);
        let len = self.road_len();
        let mut out: Vec<(f64, f64)> = vec![];
        let mut run: Option<(f64, f64)> = None;
        let mut push = |r: (f64, f64)| {
            if let Some(prev) = out.last_mut() {
                if road_gap(r.0, prev.0, len, closed) < sep {
                    if r.1 < prev.1 {
                        *prev = r;
                    }
                    return;
                }
            }
            out.push(r);
        };
        for i in 1..self.pts.len() {
            let (s, d) = self.nearest_on(net, x, y, i);
            if d <= within {
                if run.map_or(true, |r| d < r.1) {
                    run = Some((s, d));
                }
            } else if let Some(r) = run.take() {
                push(r);
            }
        }
        if let Some(r) = run {
            push(r);
        }
        if closed && out.len() >= 2 && road_gap(out[0].0, out[out.len() - 1].0, len, true) < sep {
            if out[out.len() - 1].1 < out[0].1 {
                out.remove(0);
            } else {
                out.pop();
            }
        }
        out
    }
    /// T-3131: the nearest place on each separate run of stretches that comes within `NEAR_PASS_M` of the nearest
    /// one's distance: road metres, in route order.
    fn near_passes(&self, net: &Network, x: f64, y: f64) -> Vec<f64> {
        let best = self.project(net, x, y).1;
        if !best.is_finite() {
            return vec![];
        }
        self.passes_within(net, x, y, best + NEAR_PASS_M, 0.0).into_iter().map(|p| p.0).collect()
    }
    /// The point nearest (x, y) of the stretch ending at point `i`: road metres and ground distance.
    fn nearest_on(&self, net: &Network, x: f64, y: f64, i: usize) -> (f64, f64) {
        let (a, b) = (self.pts[i - 1], self.pts[i]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 0.0 { (((x - a[0]) * dx + (y - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let (px, py) = (a[0] + t * dx, a[1] + t * dy);
        (self.road[i - 1] + t * (self.road[i] - self.road[i - 1]), (x - px).hypot(y - py) / net.k_at(py))
    }
    /// The runs (as `Serves::runs`) that drive the way `way` heads at road metre `s`, 0 for none; `one_way`: a loop with a way
    /// out only. None where the route turns round.
    pub fn runs_driving(&self, s: f64, way: f64, one_way: bool) -> Option<u8> {
        let g = heading_at(self.pts, &self.road, s)?;
        Some(along(g, way) as u8 | (!one_way && along(g + PI, way)) as u8 * 2)
    }
    /// `project` onto the road the buses drive the way `way` heads, `one_way`: on the way out only. None where no road is.
    pub fn project_driven(&self, net: &Network, x: f64, y: f64, way: f64, one_way: bool) -> Option<(f64, f64)> {
        let driven = |s: &f64| self.runs_driving(*s, way, one_way).is_some_and(|runs| runs != 0);
        let mut best: Option<(f64, f64)> = None;
        for i in 1..self.pts.len() {
            let (s, d) = self.nearest_on(net, x, y, i);
            if best.is_some_and(|b| d >= b.1) {
                continue;
            }
            // (a corner heads between its two stretches, so where that is another way, the point a metre along)
            let (lo, hi) = (self.road[i - 1], self.road[i]);
            let inside = if hi - lo > 2.0 { s.clamp(lo + 1.0, hi - 1.0) } else { 0.5 * (lo + hi) };
            let Some(s) = [s, inside].into_iter().find(driven) else { continue };
            let (px, py) = self.at_road(s);
            let d = (x - px).hypot(y - py) / net.k_at(py);
            if best.map_or(true, |b| d < b.1) {
                best = Some((s, d));
            }
        }
        best
    }
    /// `project` over the stretches ending at points `lo..hi`.
    fn project_in(&self, net: &Network, x: f64, y: f64, lo: usize, hi: usize) -> (f64, f64) {
        let mut best = (0.0, f64::INFINITY);
        for i in lo.max(1)..hi.min(self.pts.len()) {
            let at = self.nearest_on(net, x, y, i);
            if at.1 < best.1 {
                best = at;
            }
        }
        best
    }
    /// Plane bounding box, `[xmin, ymin, xmax, ymax]`.
    pub fn bbox(&self) -> [f64; 4] {
        self.pts.iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
    }
}

/// Segments per box in `crossings`.
const CHUNK: usize = 16;

/// Boxes of runs of `CHUNK` segments: `[xmin, ymin, xmax, ymax]`.
fn chunk_boxes(pts: &[[f64; 2]]) -> Vec<[f64; 4]> {
    (1..pts.len())
        .step_by(CHUNK)
        .map(|i| {
            let hi = (i + CHUNK).min(pts.len());
            pts[i - 1..hi].iter().fold([f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY], |b, p| [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])])
        })
        .collect()
}

fn boxes_meet(a: &[f64; 4], b: &[f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Where two routes cross: road metres along `a` and along `b` of each crossing, in `a`'s order. Runs of
/// segments are compared by their boxes first, so two long road-following routes cost little.
fn crossings(a: &Poly, b: &Poly) -> Vec<(f64, f64)> {
    let mut out = vec![];
    let (ca, cb) = (chunk_boxes(a.pts), chunk_boxes(b.pts));
    for (ia, ba) in ca.iter().enumerate() {
        for (ib, bb) in cb.iter().enumerate() {
            if !boxes_meet(ba, bb) {
                continue;
            }
            for i in 1 + ia * CHUNK..(1 + (ia + 1) * CHUNK).min(a.pts.len()) {
                let (p, q) = (a.pts[i - 1], a.pts[i]);
                for j in 1 + ib * CHUNK..(1 + (ib + 1) * CHUNK).min(b.pts.len()) {
                    let (r, s) = (b.pts[j - 1], b.pts[j]);
                    let (d1x, d1y, d2x, d2y) = (q[0] - p[0], q[1] - p[1], s[0] - r[0], s[1] - r[1]);
                    let den = d1x * d2y - d1y * d2x;
                    if den.abs() < 1e-12 {
                        continue;
                    }
                    let t = ((r[0] - p[0]) * d2y - (r[1] - p[1]) * d2x) / den;
                    let u = ((r[0] - p[0]) * d1y - (r[1] - p[1]) * d1x) / den;
                    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
                        out.push((a.road[i - 1] + t * (a.road[i] - a.road[i - 1]), b.road[j - 1] + u * (b.road[j] - b.road[j - 1])));
                    }
                }
            }
        }
    }
    out.sort_by(|x, y| x.0.total_cmp(&y.0));
    out
}

/// T-4249: the bus lines whose stops or pace an edit can have moved, by what it touched (`Touch`): those a station
/// changed within `STATION_REACH_M` of (`passes`'s; constructed lines also need blueprint BRT stations for their skip notes), and every bus
/// line crossing one of those (where two cross, each reads the stations the other reaches, `plan_by`'s `theirs`);
/// those crossing a bus route set, as it was or is; those a kept stop changed within `KEEP_M` of (T-4080); every one
/// when a busway changed (T-3378).
pub fn lines_touched(net: &Network, t: &super::net::Touch) -> Vec<u32> {
    let lines = net.bus_lines();
    if t.busways || lines.is_empty() {
        return lines;
    }
    if t.station_places.is_empty() && t.bus_routes.is_empty() && t.keeps.is_empty() {
        return vec![];
    }
    let polys: Vec<Poly> = lines.iter().map(|&l| net.line_bus[l as usize].as_ref().map_or_else(|| Poly::new(net, &[], &[]), |r| Poly::new(net, &r.points, &r.kinds))).collect();
    let within = |poly: &Poly, places: &[[f64; 2]], m: f64| {
        let bb = poly.bbox();
        places.iter().any(|p| {
            let pad = m * net.k_at(p[1]) * 1.1 + 1.0;
            p[0] >= bb[0] - pad && p[0] <= bb[2] + pad && p[1] >= bb[1] - pad && p[1] <= bb[3] + pad && poly.project_passes(net, p[0], p[1]).iter().any(|c| c.1 <= m + 1e-6)
        })
    };
    let places: Vec<[f64; 2]> = t.station_places.iter().map(|s| s.0).collect();
    let built_places: Vec<[f64; 2]> = t.station_places.iter().filter(|s| s.1 || s.2).map(|s| s.0).collect();
    let built_only_touch = |i: usize| net.line_bus[lines[i] as usize].as_ref().is_some_and(|r| r.built);
    // (a metre past the reach, so a station on its edge is never missed)
    let reached: Vec<bool> = (0..lines.len()).map(|i| within(&polys[i], if built_only_touch(i) { &built_places } else { &places }, STATION_REACH_M + 1.0)).collect();
    let set: Vec<Poly> = t.bus_routes.iter().map(|pts| Poly::new(net, pts, &[])).collect();
    let meets = |a: &Poly, b: &Poly| a.pts.len() >= 2 && b.pts.len() >= 2 && !crossings(a, b).is_empty();
    (0..lines.len())
        .filter(|&i| {
            let p = &polys[i];
            reached[i]
                || within(p, &t.keeps, keep::KEEP_M)
                || set.iter().any(|s| meets(p, s))
                || (0..lines.len()).any(|j| j != i && reached[j] && meets(p, &polys[j]))
        })
        .map(|i| lines[i])
        .collect()
}

/// A route's pass of a station within `STATION_REACH_M`: road m along it, the station's node, ground m off it, unbuilt.
type Pass = (f64, u32, f64, bool);
/// A stop while planning: road m, `KIND_*`, station.
pub(crate) type Place = (f64, u8, Option<u32>);
/// A placed stop on one pass of the route.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HandPlace {
    pub(crate) at: Place,
    pub(crate) serves: Serves,
}

impl HandPlace {
    fn both(at: Place) -> HandPlace {
        HandPlace { at, serves: Serves::BOTH }
    }
}

/// Every pass of a route within `STATION_REACH_M` of a station, in road order.
/// `built_only`: constructed stations only for stopping (unbuilt BRT stations remain for skip notes). `sep`: minimum road metres between two passes of one station (`REPASS_M` for Manual, infinity
/// otherwise; a route that loops back has `project_passes`, and with a finite `sep` its other passes too).
fn passes(net: &Network, poly: &Poly, built_only: bool, sep: f64) -> Vec<Pass> {
    let bb = poly.bbox();
    let pad = STATION_REACH_M * net.k_at(0.5 * (bb[1] + bb[3])) * 1.1 + 1.0;
    let loops_back = loop_back_at(poly.pts).is_some();
    let mut st: Vec<Pass> = vec![];
    for n in 0..net.node_count() as u32 {
        let i = n as usize;
        if !net.is_station(n) {
            continue;
        }
        let unbuilt = built_only && !net.station_built(n);
        if unbuilt && !net.is_brt_station(n) {
            continue;
        }
        let (x, y) = (net.node_x[i], net.node_y[i]);
        if x < bb[0] - pad || x > bb[2] + pad || y < bb[1] - pad || y > bb[3] + pad {
            continue;
        }
        let mut passes = if loops_back { poly.project_passes(net, x, y) } else { poly.passes_within(net, x, y, STATION_REACH_M, sep) };
        if loops_back {
            passes.retain(|p| p.1 <= STATION_REACH_M);
            // T-8112: on a Manual line the loop can pass the station more than once too
            if sep.is_finite() {
                let mut more = poly.passes_within(net, x, y, STATION_REACH_M, sep);
                more.retain(|p| passes.iter().all(|k| road_gap(k.0, p.0, poly.road_len(), true) >= sep));
                passes.append(&mut more);
            }
        }
        for (g, d) in passes {
            st.push((g, n, d, unbuilt));
        }
    }
    st.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    st
}

/// `st` with one pass left of a station's own within `STATION_GAP_M` along the road, the one nearest the route, and with
/// `trains` one left of two train stations' too.
fn merged(net: &Network, st: &[Pass], trains: bool) -> Vec<Pass> {
    let mut kept: Vec<Pass> = vec![];
    for &c in st {
        if c.3 {
            kept.push(c);
            continue;
        }
        let c_brt = net.is_brt_station(c.1);
        // T-4382: a BRT station beside another station is its own stop; only train stations (and a station's own two passes) merge
        let merges = |k: &Pass| !k.3 && (c.1 == k.1 || (trains && !(c_brt || net.is_brt_station(k.1))));
        if let Some(pos) = kept.iter().enumerate().rev().take_while(|(_, k)| c.0 - k.0 < STATION_GAP_M).find(|(_, k)| merges(k)).map(|(i, _)| i) {
            if c.2 < kept[pos].2 {
                kept.remove(pos);
                kept.push(c);
            }
        } else {
            kept.push(c);
        }
    }
    kept
}

/// A line of points thinned to within `tol` (plane units) of the original.
pub fn simplify(pts: &[(f64, f64)], tol: f64) -> Vec<(f64, f64)> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0, n - 1)];
    while let Some((a, b)) = stack.pop() {
        let (ax, ay, bx, by) = (pts[a].0, pts[a].1, pts[b].0, pts[b].1);
        let (dx, dy) = (bx - ax, by - ay);
        let l2 = dx * dx + dy * dy;
        let (mut worst, mut at) = (0.0, 0);
        for (i, p) in pts.iter().enumerate().take(b).skip(a + 1) {
            let (px, py) = (p.0 - ax, p.1 - ay);
            let t = if l2 > 0.0 { ((px * dx + py * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
            let d = (px - t * dx).hypot(py - t * dy);
            if d > worst {
                (worst, at) = (d, i);
            }
        }
        if worst > tol {
            keep[at] = true;
            stack.push((a, at));
            stack.push((at, b));
        }
    }
    pts.iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| *p).collect()
}

/// A loop (T-2899): a route of four points or more that ends where it starts. Nothing else stores it.
pub fn is_closed(pts: &[[f64; 2]]) -> bool {
    pts.len() >= 4 && pts[0] == pts[pts.len() - 1]
}

/// Road-metre gap between two positions along a route, wrapping around a closed loop.
fn road_gap(a: f64, b: f64, len: f64, closed: bool) -> f64 {
    let d = (a - b).abs();
    if closed { d.min(len - d) } else { d }
}

/// T-3109: a loop that loops back: a route that runs out, round a loop at its far end and back the way it came,
/// stored as a loop whose last points are its first ones in reverse. The index of the point where the loop leaves
/// the way out and comes back to it; None for any other route.
pub fn loop_back_at(pts: &[[f64; 2]]) -> Option<usize> {
    if !is_closed(pts) {
        return None;
    }
    let n = pts.len();
    let mut k = 0;
    while 2 * (k + 1) < n - 1 && pts[k + 1] == pts[n - 2 - k] {
        k += 1;
    }
    // the loop past the way out has three stretches or more
    (k >= 1 && n - 1 - 2 * k >= 3).then_some(k)
}

/// A pass over a hand stop's place counts when it is within this many ground metres of the nearest one: a route drawn
/// out and back by hand runs its two passes along the same road without the points meeting (T-3131), a loop included
/// (T-3210).
pub const NEAR_PASS_M: f64 = 25.0;

/// T-3131, T-8112: where a point lies along a route, once per pass over it, whatever the route's shape: road metres, one
/// per run of its stretches within `NEAR_PASS_M` of the place's nearest one. Used by hand stops only: the automatic stops at stations still take the one nearest pass.
pub fn on_route_at(poly: &Poly, net: &Network, x: f64, y: f64) -> Vec<f64> {
    poly.near_passes(net, x, y)
}

/// Whether a route's points make a route at all: two or more, finite, inside the world, not too
/// many, and at least `MIN_ROUTE_M` long.
pub fn route_ok(net: &Network, pts: &[[f64; 2]], kinds: &[u8]) -> bool {
    pts.len() >= 2
        && pts.len() <= MAX_ROUTE_POINTS
        && pts.iter().all(|p| p[0].is_finite() && p[1].is_finite() && net.inside_world(p[0], p[1]))
        && Poly::new(net, pts, kinds).len() >= MIN_ROUTE_M
}

/// Stops `sp` road metres or so apart from the first of `fixed` to its last (T-2885): each lands on
/// the station nearest its place within half `sp`, else the crossing, else the place itself, and
/// no two come closer than half `sp`, so a line can pass a station without stopping.
fn spaced_stops(fixed: &[(f64, u8, Option<u32>)], sp: f64) -> Vec<(f64, u8, Option<u32>)> {
    let (Some(&first), Some(&last)) = (fixed.first(), fixed.last()) else { return vec![] };
    if fixed.len() < 2 {
        return fixed.to_vec();
    }
    let inner = &fixed[1..fixed.len() - 1];
    let mut out = vec![first];
    let mut cur = first.0;
    loop {
        let target = cur + sp;
        if target >= last.0 - 0.5 * sp {
            break;
        }
        let (lo, hi) = (cur + 0.5 * sp, (target + 0.5 * sp).min(last.0 - 0.5 * sp));
        let nearest = |kinds: &[u8]| inner.iter().filter(|c| kinds.contains(&c.1) && c.0 >= lo && c.0 <= hi).min_by(|a, b| (a.0 - target).abs().total_cmp(&(b.0 - target).abs())).copied();
        // T-4080: a kept stop's place as a station's
        let stop = nearest(&[KIND_STATION, KIND_KEPT]).or_else(|| nearest(&[KIND_CROSSING])).unwrap_or((target, KIND_MIDDLE, None));
        cur = stop.0;
        out.push(stop);
    }
    out.push(last);
    out
}

/// The distance off the route `line_passes` gives a stored end's pass: under any real one, so `merged` keeps it.
const HELD: f64 = -1.0;

/// Ground metres from a station to a loop's closing point.
fn off_closing(net: &Network, poly: &Poly, n: u32) -> f64 {
    let (x0, y0) = (poly.pts[0][0], poly.pts[0][1]);
    crate::track::frame::wrap_dx(net.node_x[n as usize] - x0).hypot(net.node_y[n as usize] - y0) / net.k_at(y0)
}

/// The station a loop's closing stop is at, of `line_passes`: its stored one, else the nearest.
fn anchor_of(net: &Network, poly: &Poly, kept: &[Pass]) -> Option<u32> {
    let nearest = || kept.iter().map(|k| (k.1, off_closing(net, poly, k.1))).filter(|c| c.1 <= STATION_REACH_M).min_by(|a, b| a.1.total_cmp(&b.1)).map(|c| c.0);
    kept.iter().find(|k| k.2 == HELD).map(|k| k.1).or_else(nearest)
}

/// Of a route's `passes` (`sep`: theirs), those its line stops at by itself (unbuilt ones stay, for the skip notes). An
/// end stored at a station (`ends`, `BusRoute::ends`) is there wherever the route can serve it, whatever is nearer.
fn line_passes(net: &Network, poly: &Poly, mut all: Vec<Pass>, sep: f64, ends: &[HandAt; 2]) -> Vec<Pass> {
    let at = |k: &Pass, end: HandAt| !k.3 && end == HandAt::Station(k.1);
    let len = poly.road_len();
    if is_closed(poly.pts) {
        // (a pass `sep` or more from the closing point is a stop of its own, not the loop's end)
        let closing = |k: &Pass| off_closing(net, poly, k.1) <= STATION_REACH_M && road_gap(k.0, 0.0, len, true) < sep;
        for k in all.iter_mut().filter(|k| at(k, ends[0]) && closing(k)) {
            k.2 = HELD;
        }
        return merged(net, &all, true);
    }
    let first = all.iter().copied().find(|k| at(k, ends[0]) && k.0 <= STATION_REACH_M);
    let last = all.iter().copied().rfind(|k| at(k, ends[1]) && k.0 >= len - STATION_REACH_M);
    if matches!((first, last), (Some(a), Some(b)) if a.0 >= b.0) {
        return merged(net, &all, true);
    }
    let (lo, hi) = (first.map_or(f64::NEG_INFINITY, |k| k.0), last.map_or(f64::INFINITY, |k| k.0));
    all.retain(|k| k.3 || ((lo..=hi).contains(&k.0) && Some(*k) != first && Some(*k) != last));
    // put back outside any station at the same place, since the line's first and last passes are its ends
    if let Some((s, n, ..)) = first {
        all.insert(all.partition_point(|k| k.0 < s), (s, n, HELD, false));
    }
    if let Some((s, n, ..)) = last {
        all.insert(all.partition_point(|k| k.0 <= s), (s, n, HELD, false));
    }
    merged(net, &all, true)
}

/// The stations a line can stop at, and the stops they and its route's ends fix.
pub(crate) struct ServedStations {
    /// Every pass a stop could be at: on a Manual line each station's own, else those the line stops at by itself.
    pub(crate) every: Vec<Pass>,
    /// `every` without a loop's anchor where it closes (`Plan::reach`).
    reach: Vec<Pass>,
    /// Those the line stops at by itself, without that anchor.
    pub(crate) kept: Vec<Pass>,
    /// The first and last stops, and `kept`'s between.
    pub(crate) fixed: Vec<Place>,
}

/// `sep`: `passes`'s; finite on a Manual line only. `ends`: as `line_passes`.
pub(crate) fn served_stations(net: &Network, poly: &Poly, built_only: bool, sep: f64, ends: &[HandAt; 2]) -> ServedStations {
    let len = poly.road_len();
    let all = passes(net, poly, built_only, sep);
    let any = sep.is_finite().then(|| merged(net, &all, false));
    let own = line_passes(net, poly, all, sep, ends);
    let mut kept: Vec<Pass> = own.iter().copied().filter(|k| !k.3).collect();
    let every = any.unwrap_or(own);
    let mut reach = every.clone();
    let mut fixed: Vec<Place> = vec![];
    if is_closed(poly.pts) {
        // T-2899: a loop starts and ends at one stop at its closing point: a station within reach of
        // it (`anchor_of`), else a plain stop
        let anchor = anchor_of(net, poly, &kept);
        let elsewhere = |k: &Pass| k.3 || Some(k.1) != anchor || road_gap(k.0, 0.0, len, true) >= sep;
        kept.retain(elsewhere);
        reach.retain(elsewhere);
        let kind = if anchor.is_some() { KIND_STATION } else { KIND_END };
        fixed.push((0.0, kind, anchor));
        fixed.extend(kept.iter().map(|k| (k.0, KIND_STATION, Some(k.1))));
        fixed.push((len, kind, anchor));
    } else {
        let start_merged = kept.first().filter(|k| k.0 <= STATION_REACH_M).map(|k| k.1);
        let end_merged = kept.last().filter(|k| k.0 >= len - STATION_REACH_M && (kept.len() > 1 || start_merged.is_none())).map(|k| k.1);
        if start_merged.is_none() {
            fixed.push((0.0, KIND_END, None));
        }
        fixed.extend(kept.iter().map(|k| (k.0, KIND_STATION, Some(k.1))));
        if end_merged.is_none() {
            fixed.push((len, KIND_END, None));
        }
    }
    ServedStations { every, reach, kept, fixed }
}

/// What a route's ends are at now (`BusRoute::ends`), among constructed stations only or blueprint ones too; a loop's
/// second is the street's.
pub fn end_stations(net: &Network, r: &BusRoute, built_only: bool) -> [HandAt; 2] {
    let poly = Poly::new(net, &r.points, &r.kinds);
    let fixed = served_stations(net, &poly, built_only, r.rule().sep(), &r.ends).fixed;
    let at = |p: Option<&Place>| p.and_then(|p| p.2).map_or(HandAt::Near, HandAt::Station);
    [at(fixed.first()), if is_closed(&r.points) { HandAt::Near } else { at(fixed.last()) }]
}

/// The ends of `old` redrawn over `pts`: each what the old route's end at that same point was at, either way around;
/// None for one drawn somewhere new.
pub fn redrawn_ends(old: &BusRoute, pts: &[[f64; 2]]) -> [Option<HandAt>; 2] {
    let was = |k: usize| if is_closed(&old.points) { old.ends[0] } else { old.ends[k] };
    let here = |p: Option<&[f64; 2]>, k: usize| {
        let ends = [old.points.first(), old.points.last()];
        [k, 1 - k].into_iter().find(|&j| p.is_some() && ends[j] == p).map(was)
    };
    [here(pts.first(), 0), if is_closed(pts) { Some(HandAt::Near) } else { here(pts.last(), 1) }]
}

pub(crate) fn redrawn_marks(net: &Network, old: &BusRoute, new: &mut BusRoute) {
    let gap = |a: [f64; 2], b: [f64; 2]| crate::track::frame::wrap_dx(a[0] - b[0]).hypot(a[1] - b[1]) / net.k_at((a[1] + b[1]) * 0.5);
    let ends = |r: &BusRoute| [r.points[0], r.points[r.points.len() - 1]];
    let active = |r: &BusRoute, i: usize| i != 0 || !r.first_off;
    let surviving: std::collections::HashSet<_> = new.hand.iter().flatten().chain(&new.hand_kept).map(|h| h.mark).collect();
    let hidden: std::collections::HashSet<_> = old.hand.iter().flatten().filter(|h| {
        ends(old).into_iter().enumerate().any(|(i, p)| active(old, i) && gap(p, h.p) < HAND_GAP_M)
    }).map(|h| h.mark).collect();
    for (i, p) in ends(new).into_iter().enumerate() {
        let available = |(mark, q): &(u32, [f64; 2])| !new.marks.contains(mark) && gap(p, *q) <= STATION_REACH_M;
        let nearest = |a: &(u32, [f64; 2]), b: &(u32, [f64; 2])| gap(p, a.1).total_cmp(&gap(p, b.1));
        let end = old.marks.into_iter().zip(ends(old)).filter(available).min_by(nearest);
        let dropped = old.hand.iter().flatten().chain(&old.hand_kept).filter(|h| !surviving.contains(&h.mark));
        let taken = end.or_else(|| dropped.map(|h| (h.mark, h.p)).filter(available).min_by(nearest));
        // A cut at a placed stop hides it under the end. It must have a separate identity if later exposed.
        let cut = if active(new, i) { new.hand.as_mut() } else { None };
        let cut = cut.into_iter().flatten().filter(|h| h.mark != 0 && gap(p, h.p) < HAND_GAP_M && !hidden.contains(&h.mark))
            .min_by(|a, b| gap(p, a.p).total_cmp(&gap(p, b.p)));
        new.marks[i] = match cut {
            Some(h) => std::mem::take(&mut h.mark),
            _ => taken.map_or(0, |t| t.0),
        };
    }
    if old.marks[2] != 0 && is_closed(&new.points) {
        let half = |r: &BusRoute| {
            let poly = Poly::new(net, &r.points, &r.kinds);
            poly.at_road(0.5 * poly.road_len()).into()
        };
        if gap(half(old), half(new)) <= STATION_REACH_M {
            new.marks[2] = old.marks[2];
        }
    }
}

/// Saves from before a route's ends were stored: each is stored at the station it is at, which moves no stop. Such a
/// save doesn't say what the player drew to, so a constructed route looks among constructed stations only.
pub fn store_end_stations(net: &mut Network) {
    for l in net.bus_lines() {
        if let Some(ends) = net.line_bus[l as usize].as_ref().map(|r| end_stations(net, r, r.built)) {
            net.line_bus[l as usize].as_mut().unwrap().ends = ends;
        }
    }
}

/// A Manual line's route as its placed stops read it (`places`): the one answer to which station a placed stop is at.
pub(crate) struct HandRoute<'a> {
    net: &'a Network,
    poly: &'a Poly<'a>,
    /// The passes a stop placed at a station can take, a loop's anchor's too.
    every: &'a [Pass],
    /// The stations the line would stop at by itself, which take the stops near them.
    kept: &'a [Pass],
    pub(crate) first: Place,
    last: Place,
    first_off: bool,
    /// A loop whose buses all go the one way round.
    pub(crate) one_way: bool,
}

impl<'a> HandRoute<'a> {
    /// `l`: the line, whose loop may run one way; `first_off`: a loop's is ignored.
    pub(crate) fn new(net: &'a Network, l: u32, poly: &'a Poly<'a>, every: &'a [Pass], kept: &'a [Pass], fixed: &[Place], first_off: bool) -> HandRoute<'a> {
        let closed = is_closed(poly.pts);
        HandRoute { net, poly, every, kept, first: fixed[0], last: fixed[fixed.len() - 1], first_off: first_off && !closed, one_way: runs_one_way(net, l, closed) }
    }

    pub(crate) fn with_first_off(&self, first_off: bool) -> HandRoute<'a> {
        HandRoute { first_off, ..*self }
    }

    /// The direction of the road at a place on the route.
    pub(crate) fn heading(&self, p: &Place) -> Option<f64> {
        heading_at(self.poly.pts, &self.poly.road, p.0)
    }

    /// The two directions buses drive over a placed stop, the way out first (as the route first comes by); None where
    /// they come one way only, or it is where the route turns round.
    pub(crate) fn two_ways(&self, h: &HandStop) -> Option<[f64; 2]> {
        let on: Vec<f64> = self.passes_of(h).iter().filter_map(|p| self.heading(p)).collect();
        let out = *on.first()?;
        let back = on.iter().copied().find(|&g| along(g, out + PI)).or_else(|| (!self.one_way).then_some(out + PI))?;
        Some([out, back])
    }

    /// Ground metres between two places on the route.
    pub(crate) fn apart(&self, a: &Place, b: &Place) -> f64 {
        let ((ax, ay), (bx, by)) = (self.poly.at_road(a.0), self.poly.at_road(b.0));
        (ax - bx).hypot(ay - by) / self.net.k_at(ay)
    }

    /// The line's stops of `list`, in road order: opposite directions at one point are one stop for both ways.
    fn joined(&self, list: Vec<HandPlace>) -> Vec<HandPlace> {
        let facing = |a: &HandPlace, b: &HandPlace| matches!((a.serves.way, b.serves.way), (Some(v), Some(w)) if !along(v, w)) && self.apart(&a.at, &b.at) <= SAME_POINT_M;
        let mut out: Vec<HandPlace> = vec![];
        for p in &list {
            if !list.iter().any(|q| facing(p, q)) {
                out.push(*p);
                continue;
            }
            match out.iter_mut().find(|o| o.serves == Serves::BOTH && same_point(&o.at, &p.at)) {
                Some(o) if o.at.2.is_none() => o.at = p.at,
                Some(_) => {}
                None => out.push(HandPlace::both(p.at)),
            }
        }
        out
    }

    /// `two_ways`, the one that the road clicked, heading `toward`, is driven first; the way out where both share the very
    /// road.
    pub(crate) fn ways_from(&self, h: &HandStop, toward: f64) -> Option<[f64; 2]> {
        let [out, back] = self.two_ways(h)?;
        let on = self.passes_of(h);
        let pass = |way: f64| on.iter().find(|p| self.heading(p).is_some_and(|g| along(g, way)));
        let own_road = matches!((pass(out), pass(back)), (Some(a), Some(b)) if self.apart(a, b) > SAME_POINT_M);
        Some(if own_road && along(toward, back) { [back, out] } else { [out, back] })
    }

    /// Where a placed stop is along the route, once per pass over its point where a bus stops: all of them, or with a
    /// direction chosen those a bus drives that way. Where none does any more it serves both ways.
    pub(crate) fn places(&self, h: &HandStop) -> Vec<HandPlace> {
        let at = self.passes_of(h);
        if let Some(way) = h.way.filter(|_| self.two_ways(h).is_some()) {
            let served = |&p: &Place| {
                let Some(runs) = self.poly.runs_driving(p.0, way, self.one_way) else { return Some(HandPlace::both(p)) };
                (runs != 0).then_some(HandPlace { at: p, serves: Serves { runs, way: Some(way) } })
            };
            let some: Vec<HandPlace> = at.iter().filter_map(served).collect();
            if some.iter().any(|p| p.serves.way.is_some()) {
                return some;
            }
        }
        at.into_iter().map(HandPlace::both).collect()
    }

    /// Where a placed stop's point is along the route, once per pass over it (T-3109). At a station, each takes the
    /// station's pass within `HAND_STATION_REACH_M`; where none has one (the station or the route moved), the stop is at
    /// the station's nearest pass, of those driven its way where there are any.
    fn passes_of(&self, h: &HandStop) -> Vec<Place> {
        let points = on_route_at(self.poly, self.net, h.p[0], h.p[1]);
        let near = |st: &[Pass], s: f64| nearest_pass(st, s).filter(|k| (k.0 - s).abs() <= HAND_STATION_REACH_M);
        let stop = |k: Pass| (k.0, KIND_STATION, Some(k.1));
        let own: Vec<Pass> = match h.at {
            HandAt::Station(n) => {
                let from = if self.first_off { 0.0 } else { self.first.0 };
                self.every.iter().copied().filter(|k| k.1 == n && !k.3 && k.0 >= from && k.0 <= self.last.0).collect()
            }
            HandAt::Near | HandAt::Exact => vec![],
        };
        if !own.is_empty() && !points.iter().any(|&s| near(&own, s).is_some()) {
            let driven: Vec<Pass> = own.iter().copied().filter(|k| h.way.and_then(|w| self.poly.runs_driving(k.0, w, self.one_way)).is_some_and(|runs| runs != 0)).collect();
            let own = if driven.is_empty() { own } else { driven };
            let off = |s: f64| nearest_pass(&own, s).map(|k| ((k.0 - s).abs(), k));
            return points.iter().filter_map(|&s| off(s)).min_by(|a, b| a.0.total_cmp(&b.0)).map(|x| stop(x.1)).into_iter().collect();
        }
        let street = if h.at == HandAt::Exact { &[][..] } else { self.kept };
        points.into_iter().map(|s| near(&own, s).or_else(|| near(street, s)).map_or((s, KIND_MIDDLE, None), stop)).collect()
    }
}

/// Ground metres within which two places are one point of the road.
pub(crate) const SAME_POINT_M: f64 = 1.0;

/// Whether two places on a route are one point of the road on one pass over it, and not two stations.
pub(crate) fn same_point(a: &Place, b: &Place) -> bool {
    (a.0 - b.0).abs() <= SAME_POINT_M * ROAD_FACTOR && (a.2 == b.2 || a.2.is_none() || b.2.is_none())
}

/// Whether line `l`'s buses all go one way round its loop.
pub(crate) fn runs_one_way(net: &Network, l: u32, closed: bool) -> bool {
    closed && net.line_one_way.get(l as usize).copied().unwrap_or(false)
}

fn nearest_pass(st: &[Pass], s: f64) -> Option<Pass> {
    st.iter().copied().min_by(|a, b| (a.0 - s).abs().total_cmp(&(b.0 - s).abs()))
}

/// Whether two stops are one station's on one pass of it.
pub(crate) fn same_pass(a: &Place, b: &Place, len: f64, closed: bool) -> bool {
    a.2.is_some() && a.2 == b.2 && road_gap(a.0, b.0, len, closed) < REPASS_M
}

/// For each of a Manual line's placed stops, the stops of its `plan` it made, once per pass of the route.
pub fn placed_as(net: &Network, l: u32, r: &BusRoute, plan: &Plan) -> Vec<Vec<usize>> {
    let poly = Poly::new(net, &r.points, &r.kinds);
    let (len, closed) = (poly.road_len(), is_closed(&r.points));
    let at = served_stations(net, &poly, r.built, REPASS_M, &r.ends);
    let on = HandRoute::new(net, l, &poly, &at.every, &at.kept, &at.fixed, r.first_off);
    let made = |p: HandPlace| {
        let c = p.at;
        let nearest = |own: bool| {
            (0..plan.stops.len())
                .filter(|&k| plan.stops[k].serves.meets(&p.serves))
                .filter(|&k| !own || same_pass(&c, &(plan.stops[k].s, plan.stops[k].kind, plan.stops[k].station), len, closed))
                .min_by(|&a, &b| (plan.stops[a].s - c.0).abs().total_cmp(&(plan.stops[b].s - c.0).abs()))
        };
        nearest(true).or_else(|| nearest(false))
    };
    // (one joined with the stop for the other direction made that one's passes at the point too, so both go and turn as one)
    let at = |j: usize| (plan.stops[j].s, plan.stops[j].kind, plan.stops[j].station);
    let both = |j: usize| plan.stops[j].serves.way.is_none();
    let stops = |h: &HandStop| -> Vec<usize> {
        let ks: Vec<usize> = on.places(h).into_iter().filter_map(made).collect();
        let with = |j: usize| h.way.is_some() && both(j) && ks.iter().any(|&k| both(k) && on.apart(&at(j), &at(k)) <= SAME_POINT_M);
        (0..plan.stops.len()).filter(|&j| ks.contains(&j) || with(j)).collect()
    };
    r.hand.iter().flatten().map(stops).collect()
}

/// Saves from before a placed stop's station was stored: each street stop that is at a station is stored as that
/// station's, where that leaves it in its place. `before_brt`: from before bus stations took a plain bus's stops
/// (`save::BUS_STATIONS_LEVEL`), so a stop only such a station would take now stays on the street.
pub fn store_hand_stations(net: &mut Network, before_brt: bool) {
    for l in net.bus_lines() {
        let Some(r) = net.line_bus[l as usize].as_ref() else { continue };
        let Some(mut hand) = r.hand.clone() else { continue };
        let poly = Poly::new(net, &r.points, &r.kinds);
        let at = served_stations(net, &poly, r.built, REPASS_M, &r.ends);
        let on = HandRoute::new(net, l, &poly, &at.every, &at.kept, &at.fixed, r.first_off);
        let no_brt: Vec<Pass> = at.kept.iter().copied().filter(|k| !(before_brt && !r.brt && net.is_brt_station(k.1))).collect();
        let then = HandRoute::new(net, l, &poly, &at.every, &no_brt, &at.fixed, r.first_off);
        for h in hand.iter_mut().filter(|h| h.at == HandAt::Near) {
            let was = then.places(h);
            // (its passes at two stations: it is neither's)
            let mut stations = was.iter().filter_map(|c| c.at.2);
            let station = stations.next().filter(|&n| stations.all(|m| m == n)).map(HandAt::Station);
            h.at = station.into_iter().chain([HandAt::Near, HandAt::Exact]).find(|&at| on.places(&HandStop { at, ..*h }) == was).unwrap_or(HandAt::Near);
        }
        net.line_bus[l as usize].as_mut().unwrap().hand = Some(hand);
    }
}

/// Whether a closed route's stops still need its automatic half-way stop (T-3123): fewer than 3 stops means no stop
/// survived between its closing start and end.
pub(crate) fn loop_needs_half(closed: bool, stops: usize) -> bool {
    closed && stops < 3
}

/// The route's ends and the stops the player placed between them (T-2891), in road order; a stop on top of an end or a
/// stop before it that serves the same direction is dropped, and opposite directions at one point are joined.
pub(crate) fn hand_stops(on: &HandRoute, placed: &[HandStop]) -> (Vec<HandPlace>, bool) {
    let (first, last, first_off) = (on.first, on.last, on.first_off);
    let mut inner: Vec<HandPlace> = placed.iter().flat_map(|h| on.places(h)).collect();
    inner.sort_by(|a, b| a.at.0.total_cmp(&b.at.0));
    // T-4380: with `first_off` the start is no stop, so nothing keeps a point off it
    let closed = is_closed(on.poly.pts);
    let len = on.poly.road_len();
    let mut out = if first_off { vec![] } else { vec![HandPlace::both(first)] };
    for p in inner {
        let c = p.at;
        // T-4382: two stations of their own are stops however close
        let clear = |o: &Place, gap: f64| gap >= HAND_GAP_M || (c.2.is_some() && o.2.is_some() && c.2 != o.2);
        // (the last stop before it on each run: a stop between them may serve the other one)
        let before = |run: u8| out.iter().rev().find(|o| o.serves.runs & p.serves.runs & run != 0 && o.serves.meets(&p.serves));
        let before: Vec<Place> = [1, 2].into_iter().filter_map(before).map(|o| o.at).collect();
        let same_station = before.iter().chain([&last]).chain((!first_off).then_some(&first)).any(|o| same_pass(&c, o, len, closed));
        if !same_station && before.iter().all(|o| clear(o, c.0 - o.0)) && clear(&last, last.0 - c.0) {
            out.push(p);
        }
    }
    let mut out = on.joined(out);
    // a line keeps two stops: with no stop placed the start stays one, whatever took the rest away (a redraw, Auto and back)
    let dropped = first_off && !out.is_empty();
    match out.first_mut() {
        // the buses turn round at the line's first stop, so both runs are there
        Some(p) => p.serves.runs = Serves::BOTH.runs,
        None => out.push(HandPlace::both(first)),
    }
    out.push(HandPlace::both(last));
    (out, dropped)
}

/// T-4380: whether `r.first_off` still holds: an open by-hand route whose placed stops keep the start out.
pub fn first_off_ok(net: &Network, l: u32, r: &BusRoute) -> bool {
    r.first_off && r.hand.as_ref().is_some_and(|h| !h.is_empty()) && !is_closed(&r.points) && plan_route(net, l, r, r.built).first_off
}

/// Line `l`'s stops over route `pts`, placed by themselves. `built_only`: a constructed route stops
/// only at constructed stations and crosses only constructed routes; a planned one previews them all.
pub fn plan(net: &Network, l: u32, pts: &[[f64; 2]], kinds: &[u8], built_only: bool) -> Plan {
    plan_by(net, l, pts, kinds, built_only, StopRule::Auto, &STREET_ENDS)
}

/// A route's stops by its own rule (`BusRoute::rule`), its ends where they are stored.
pub fn plan_route(net: &Network, l: u32, r: &BusRoute, built_only: bool) -> Plan {
    plan_by(net, l, &r.points, &r.kinds, built_only, r.rule(), &r.ends)
}

/// As `plan`, the stops `spacing` metres or so apart unless that is 0.
pub fn plan_spaced(net: &Network, l: u32, pts: &[[f64; 2]], kinds: &[u8], built_only: bool, spacing: u32) -> Plan {
    plan_by(net, l, pts, kinds, built_only, if spacing > 0 { StopRule::Spaced(spacing) } else { StopRule::Auto }, &STREET_ENDS)
}

/// The stops by `rule`, the route's ends at `ends`. Under any rule but `Auto` (T-2885) every stop is one demand sees,
/// there are no street stops, and each stop serves `SPACED_COVER_M` of the route each way.
pub fn plan_by(net: &Network, l: u32, pts: &[[f64; 2]], kinds: &[u8], built_only: bool, rule: StopRule, ends: &[HandAt; 2]) -> Plan {
    if !route_ok(net, pts, kinds) {
        return Plan::default();
    }
    let poly = Poly::new(net, pts, kinds);
    let len = poly.road_len();
    let closed = is_closed(pts);
    let ServedStations { every, reach, kept, mut fixed } = served_stations(net, &poly, built_only, rule.sep(), ends);
    // T-4080: a kept stop within KEEP_M of the route holds a stop at the route's point nearest it, as a station does,
    // between the line's first and last stops and where no end, station's stop or other held stop is within KEEP_M
    // (a crossing near it folds in below); by hand, the player's stops hold
    let near_keeps = keep::near_route(net, &poly);
    let mut held: Vec<(f64, u32)> = vec![];
    if let (false, Some(&first), Some(&last)) = (matches!(rule, StopRule::Hand(..)), fixed.first(), fixed.last()) {
        // nearest the route first, so of two kept stops within KEEP_M of each other the one nearer holds
        let mut order = near_keeps.clone();
        order.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.total_cmp(&b.0)).then(a.1.cmp(&b.1)));
        for &(s, id, _) in &order {
            if s <= first.0 || s >= last.0 || fixed.len() >= SPACED_MAX_STOPS as usize {
                continue;
            }
            let (x, y) = poly.at_road(s);
            let near = |f: &(f64, u8, Option<u32>)| {
                let (px, py) = poly.at_road(f.0);
                // within STATION_GAP_M along the road too: the other pass of an out-and-back route is a stop of its own
                (px - x).hypot(py - y) / net.k_at(y) <= keep::KEEP_M && (f.0 - s).abs() <= STATION_GAP_M
            };
            if !fixed.iter().any(near) {
                fixed.push((s, KIND_KEPT, None));
                held.push((s, id));
            }
        }
    }
    // T-2952: a crossing is decided alike from both lines' sides. Two crossings of the same two lines within
    // STATION_REACH_M of each other along both are one, the first in the lower-numbered line's order. Where
    // one station is a stop of both within STATION_REACH_M of the crossing along each, they change there and
    // neither stops at the crossing; else each stops at it unless a stop of its own is within CROSS_NEAR_M.
    let mut cross: Vec<f64> = vec![];
    for o in 0..net.line_count() as u32 {
        if o == l || !net.line_ok(o) || matches!(rule, StopRule::Hand(..)) {
            continue;
        }
        let Some(r) = net.line_bus[o as usize].as_ref() else { continue };
        if built_only && !r.built {
            continue;
        }
        let other = Poly::new(net, &r.points, &r.kinds);
        let mut all = crossings(&poly, &other);
        if o < l {
            all.sort_by(|x, y| x.1.total_cmp(&y.1));
        }
        let mut xs: Vec<(f64, f64)> = vec![];
        for x in all {
            if !xs.iter().any(|k| (k.0 - x.0).abs() < STATION_REACH_M && (k.1 - x.1).abs() < STATION_REACH_M) {
                xs.push(x);
            }
        }
        let near_station = |s: f64| every.iter().any(|k| !k.3 && (k.0 - s).abs() < STATION_REACH_M);
        let theirs: Vec<Pass> = if rule == StopRule::Auto && r.rule() == StopRule::Auto && xs.iter().any(|x| near_station(x.0)) {
            let sep = rule.sep();
            line_passes(net, &other, passes(net, &other, r.built, sep), sep, &r.ends).into_iter().filter(|k| !k.3).collect()
        } else {
            vec![]
        };
        for (sa, sb) in xs {
            let shared = every.iter().any(|k| !k.3 && (k.0 - sa).abs() < STATION_REACH_M && theirs.iter().any(|t| t.1 == k.1 && (t.0 - sb).abs() < STATION_REACH_M));
            if !shared {
                cross.push(sa);
            }
        }
    }
    cross.sort_by(f64::total_cmp);
    let place = |f: &(f64, u8, Option<u32>)| match f.2 {
        Some(n) => (net.node_x[n as usize], net.node_y[n as usize]),
        None => poly.at_road(f.0),
    };
    for s in cross {
        let (x, y) = poly.at_road(s);
        let near = |f: &(f64, u8, Option<u32>)| {
            let (px, py) = place(f);
            (px - x).hypot(py - y) / net.k_at(y) <= CROSS_NEAR_M
        };
        if !fixed.iter().any(near) {
            fixed.push((s, KIND_CROSSING, None));
        }
    }
    fixed.sort_by(|a, b| a.0.total_cmp(&b.0));
    // the middles, gap by gap
    let mut middles: Vec<f64> = vec![];
    let mut start_off = false;
    // of each of `fixed`, on a Manual line
    let mut serves: Vec<Serves> = vec![];
    let spaced = rule != StopRule::Auto;
    match rule {
        StopRule::Spaced(sp) => fixed = spaced_stops(&fixed, (sp as f64).max(len / SPACED_MAX_STOPS)),
        StopRule::Hand(placed, first_off) => {
            let on = HandRoute::new(net, l, &poly, &every, &kept, &fixed, first_off);
            let (by_hand, off) = hand_stops(&on, placed);
            (fixed, serves, start_off) = (by_hand.iter().map(|p| p.at).collect(), by_hand.iter().map(|p| p.serves).collect(), off);
        }
        StopRule::Auto => {}
    }
    // T-3924: on Auto every stop of the street grid is one demand sees, as stops placed that far apart are; a long
    // route's grid widens to keep its stops under SPACED_MAX_STOPS (stop ids hold 1,024 a line)
    let grid = STREET_STOP_M.max(len / SPACED_MAX_STOPS);
    let auto_gaps: &[(f64, u8, Option<u32>)] = if spaced { &[] } else { &fixed };
    for w in auto_gaps.windows(2) {
        let (s0, s1) = (w[0].0, w[1].0);
        let g = s1 - s0;
        if g <= 0.0 {
            continue;
        }
        let n = ((g / grid).round() as usize).max(1);
        let step = g / n as f64;
        middles.extend((1..n).map(|i| s0 + i as f64 * step));
    }
    let mut all: Vec<(f64, u8, Option<u32>)> = fixed;
    all.extend(middles.into_iter().map(|s| (s, KIND_MIDDLE, None)));
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    // a loop needs a stop between its first and its closing one
    if loop_needs_half(closed, all.len()) {
        all.insert(1, (0.5 * len, KIND_MIDDLE, None));
        serves.clear();
    }
    // T-2982: every stop is on the route, a station's too (where the route passes nearest the station)
    // T-4080: a held stop is its kept stop's; any other plain stop the nearest kept stop's within KEEP_M
    let near_ids: Vec<u32> = near_keeps.iter().map(|k| k.1).collect();
    let mut stops: Vec<BusStop> = all
        .iter()
        .enumerate()
        .map(|(k, &(s, kind, station))| {
            let (x, y) = poly.at_road(s);
            let keep = match (kind, station) {
                (KIND_KEPT, _) => held.iter().find(|h| h.0 == s).map(|h| h.1),
                (_, None) if !near_ids.is_empty() => keep::nearest_of(net, &near_ids, x, y),
                _ => None,
            };
            let kind = if kind == KIND_KEPT { KIND_MIDDLE } else { kind };
            BusStop { id: station.unwrap_or_else(|| stop_id(l, k)), s, x, y, kind, station, cover: None, keep, serves: serves.get(k).copied().unwrap_or(Serves::BOTH) }
        })
        .collect();
    if closed {
        let id = stops[0].id;
        if let Some(last) = stops.last_mut() {
            last.id = id;
        }
    }
    // In automatic mode, include rail-linked stops when finding neighboring stops.
    // Riders reach those stops through the station's walking access.
    let boundaries: Vec<usize> = (0..stops.len()).filter(|&k| !spaced || stops[k].station.is_none()).collect();
    let live = if runs_one_way(net, l, closed) { 1 } else { Serves::BOTH.runs };
    for (j, &k) in boundaries.iter().enumerate() {
        if stops[k].station.is_some() {
            continue;
        }
        let g = stops[k].s;
        // up to halfway to the next stop of a run that stops here, the farther where its two runs' differ: riders one way
        // have no use for a stop the other way
        let runs = [1, 2].into_iter().filter(|r| stops[k].serves.runs & live & r != 0);
        let (mut a, mut b) = (len, 0.0f64);
        for run in runs {
            let half = |j: &usize| Some(&stops[*j]).filter(|o| o.serves.runs & run != 0).map(|o| 0.5 * (g + o.s));
            a = a.min(boundaries[..j].iter().rev().find_map(half).unwrap_or(0.0));
            b = b.max(boundaries[j + 1..].iter().find_map(half).unwrap_or(len));
        }
        stops[k].cover = Some(if spaced { [a.max(g - SPACED_COVER_M), b.min(g + SPACED_COVER_M)] } else { [a, b] });
    }
    let reach = reach.iter().map(|&(s, node, _, unbuilt)| Reach { node, s, unbuilt }).collect();
    Plan { stops, street: vec![], len, cum: poly.road.clone(), reach, first_off: start_off }
}

/// T-3907: a route's road metres in town for BRT (`Pace::town_m`).
pub fn town_m(net: &Network, pts: &[[f64; 2]], kinds: &[u8]) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let poly = Poly::new(net, pts, kinds);
    let len = poly.road_len();
    Pace::along(net, pts, &poly.road, kinds, len).town_m(len)
}

/// T-4585: the pace a route's service reads the streets through: its timing, `town_m` and the BRT lanes all sample the
/// streets along its road metres this way, so the same pace with other street speeds installed gives the same service.
pub fn route_pace(net: &Network, pts: &[[f64; 2]], kinds: &[u8]) -> Pace {
    if pts.len() < 2 {
        return Pace::default();
    }
    let poly = Poly::new(net, pts, kinds);
    let len = poly.road_len();
    Pace::along(net, pts, &poly.road, kinds, len)
}

/// What a route's road is like along it: per `step` road metres the car's local street speed there,
/// km/h, and whether it is a trunk road. Empty: open country and no trunk all the way.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pace {
    step: f64,
    car: Vec<f64>,
    /// empty when the route has no trunk road
    trunk: Vec<bool>,
    /// T-3907: the line's floor, km/h (`streets::lane_kmh`); 0 for a plain line's, `BUS_LANE_KMH`
    lane: f64,
    /// T-3378 stage 4: per step, on a constructed busway (`Network::busways`); empty when on none
    busway: Vec<bool>,
    /// The line's buses' `BusSpec::stop_extra_s`
    stop_extra_s: f64,
}

impl Pace {
    /// From the street grids, the constructed busways and the route's `kinds`, at the middle of each
    /// `PACE_STEP_M` of road. `cum`: the road metres at each of `pts`.
    pub fn along(net: &Network, pts: &[[f64; 2]], cum: &[f64], kinds: &[u8], len: f64) -> Pace {
        Self::along_with(net, &net.busways(), pts, cum, kinds, len)
    }

    pub fn along_with(net: &Network, ways: &busway::Busways, pts: &[[f64; 2]], cum: &[f64], kinds: &[u8], len: f64) -> Pace {
        if len <= 0.0 || pts.len() < 2 {
            return Pace::default();
        }
        let has_trunk = kinds.iter().any(|k| k & K_TRUNK != 0);
        let n = (len / PACE_STEP_M).ceil().max(1.0) as usize;
        let step = len / n as f64;
        let mid = |i: usize| (i as f64 + 0.5) * step;
        let mut busway: Vec<bool> = vec![];
        if ways.has_built() {
            busway = (0..n)
                .map(|i| {
                    let (x, y) = at_road(pts, cum, mid(i));
                    let (ax, ay) = at_road(pts, cum, i as f64 * step);
                    let (bx, by) = at_road(pts, cum, (i + 1) as f64 * step);
                    ways.on(x, y, bx - ax, by - ay, net.k_at(y))
                })
                .collect();
            if !busway.iter().any(|&b| b) {
                busway.clear();
            }
        }
        if net.streets.is_empty() && !has_trunk && busway.is_empty() {
            return Pace::default();
        }
        let car = (0..n)
            .map(|i| {
                let (x, y) = at_road(pts, cum, mid(i));
                net.car_kmh_at(x, y)
            })
            .collect();
        let trunk = if has_trunk {
            // kinds[k] is the stretch ending at point k
            (0..n).map(|i| kinds.get(cum.partition_point(|&c| c < mid(i))).is_some_and(|k| k & K_TRUNK != 0)).collect()
        } else {
            vec![]
        };
        Pace { step, car, trunk, busway, ..Pace::default() }
    }
    /// T-3378: step `i` lies on a constructed busway.
    fn on_busway(&self, i: usize) -> bool {
        self.busway.get(i).copied().unwrap_or(false)
    }
    /// T-3378: the road metres from `a` to `b` on constructed busways.
    pub fn busway_m(&self, a: f64, b: f64) -> f64 {
        if self.busway.is_empty() || b <= a || self.step <= 0.0 {
            return 0.0;
        }
        let last = self.busway.len() - 1;
        let (i0, i1) = (((a / self.step).floor().max(0.0) as usize).min(last), ((b / self.step).floor().max(0.0) as usize).min(last));
        (i0..=i1).filter(|&i| self.busway[i]).map(|i| (b.min((i + 1) as f64 * self.step) - a.max(i as f64 * self.step)).max(0.0)).sum()
    }
    /// T-3378: whether the place `s` road metres along is on a constructed busway.
    pub fn busway_at(&self, s: f64) -> bool {
        !self.busway.is_empty() && self.step > 0.0 && self.on_busway(((s / self.step).floor().max(0.0) as usize).min(self.busway.len() - 1))
    }
    /// T-3907: the same road for a line on BRT (`brt`): its floor `streets::lane_kmh(true)`, on the streets and
    /// as the base of its trunk roads' cap.
    pub fn brt(mut self, brt: bool) -> Pace {
        self.lane = if brt { lane_kmh(true) } else { 0.0 };
        self
    }
    /// The same road for a line running `size` buses.
    pub fn buses(mut self, size: BusSize) -> Pace {
        self.stop_extra_s = size.spec().stop_extra_s;
        self
    }
    /// What a stop on no busway costs the line's buses, s.
    fn stop_s(&self) -> f64 {
        BUS_STOP_S + self.stop_extra_s
    }
    /// What they stand of it.
    fn stand_s(&self) -> f64 {
        STREET_DWELL_S + self.stop_extra_s
    }
    /// The line's floor, km/h: `lane`, where 0 means a plain line's `BUS_LANE_KMH`.
    fn floor(&self) -> f64 {
        if self.lane > 0.0 { self.lane } else { BUS_LANE_KMH }
    }
    /// T-3907: the road metres of a route `len` long that are in town for BRT (`streets::brt_in_town`), trunk roads
    /// included: none where no street grid reaches (open country).
    /// T-3378: not on a constructed busway, which needs no lane.
    pub fn town_m(&self, len: f64) -> f64 {
        (self.car.iter().enumerate().filter(|&(i, &c)| brt_in_town(c) && !self.on_busway(i)).count() as f64 * self.step).min(len.max(0.0))
    }
    /// T-3378: whether step `i`'s middle is in town for BRT (`streets::brt_in_town`).
    pub fn town_step(&self, i: usize) -> bool {
        self.car.get(i).is_some_and(|&c| brt_in_town(c))
    }
    /// T-3378: the steps, as their count.
    pub fn steps(&self) -> usize {
        self.car.len()
    }
    pub fn step_m(&self) -> f64 {
        self.step
    }
    /// T-3378: step `i` is on a constructed busway.
    pub fn busway_step(&self, i: usize) -> bool {
        self.on_busway(i)
    }
    /// The route cut into stretches that run at one moving speed on the streets (a bus's own, whole km/h):
    /// start and end road metres, km/h, and whether it is a trunk road. `len`: the route's road metres.
    pub fn speed_runs(&self, len: f64) -> Vec<(f64, f64, f64, bool)> {
        if len <= 0.0 {
            return vec![];
        }
        if self.car.is_empty() {
            return vec![(0.0, len, street_bus_kmh_at(CAR_TOWN_KMH, false, self.floor()).round(), false)];
        }
        let mut out: Vec<(f64, f64, f64, bool)> = vec![];
        for (i, &c) in self.car.iter().enumerate() {
            let on = self.on_busway(i);
            let trunk = !on && self.trunk.get(i).copied().unwrap_or(false);
            let kmh = if on { busway_kmh(c).round() } else { street_bus_kmh_at(c, trunk, self.floor()).round() };
            let (a, b) = (i as f64 * self.step, (i + 1) as f64 * self.step);
            match out.last_mut() {
                Some(l) if l.2 == kmh && l.3 == trunk => l.1 = b,
                _ => out.push((a, b, kmh, trunk)),
            }
        }
        out
    }
    /// The same route run from its other end.
    pub fn reversed(&self) -> Pace {
        Pace { car: self.car.iter().rev().copied().collect(), trunk: self.trunk.iter().rev().copied().collect(), busway: self.busway.iter().rev().copied().collect(), ..*self }
    }
    /// Seconds to run from road metre `a` to `b` (a before b) at `kmh(car's local street speed, trunk, the line's
    /// floor)`.
    fn seconds(&self, a: f64, b: f64, kmh: impl Fn(f64, bool, f64) -> f64) -> f64 {
        let d = (b - a).max(0.0);
        if d == 0.0 {
            return 0.0;
        }
        let lane = if self.lane > 0.0 { self.lane } else { BUS_LANE_KMH };
        let kmh = |car: f64, trunk: bool| kmh(car, trunk, lane);
        if self.car.is_empty() {
            return d * 3.6 / kmh(CAR_TOWN_KMH, false);
        }
        let last = self.car.len() - 1;
        // T-3378: any bus runs a constructed busway at its speed
        let at = |i: usize| if self.on_busway(i) { 3.6 / busway_kmh(self.car[i]) } else { 3.6 / kmh(self.car[i], self.trunk.get(i).copied().unwrap_or(false)) };
        let (i0, i1) = (((a / self.step).floor().max(0.0) as usize).min(last), ((b / self.step).floor().max(0.0) as usize).min(last));
        if i0 == i1 {
            return d * at(i0);
        }
        let mut t = ((i0 + 1) as f64 * self.step - a) * at(i0) + (b - i1 as f64 * self.step) * at(i1);
        for i in i0 + 1..i1 {
            t += self.step * at(i);
        }
        t
    }
    /// Seconds for road metres `a` to `b` on automatic stops: all local streets, a stop every
    /// `STREET_STOP_M`, each on a busway costing `BUSWAY_STOP_EXTRA_S` more (T-3378).
    pub fn auto_time(&self, a: f64, b: f64) -> f64 {
        self.seconds(a, b, street_bus_kmh_at) + (self.stop_s() * (b - a).max(0.0) + BUSWAY_STOP_EXTRA_S * self.busway_m(a, b)) / STREET_STOP_M
    }
    /// Seconds for a hop between two stops `a` and `b` road metres along a line whose ends are at `first` and `last`:
    /// local streets within `CAR_LOCAL_M` of the line's ends and `BUS_STOP_LOCAL_M` of each stop, open highway over
    /// `CAR_LOCAL_M + CAR_END_M` from both stops, main roads elsewhere, plus one stop (`BUSWAY_STOP_EXTRA_S` more
    /// where the stop at `b` is on a busway, T-3378).
    pub fn hop_time(&self, a: f64, b: f64, first: f64, last: f64) -> f64 {
        // measured from the line's end, across any stop near it: per hop, a stop near an end would speed the trip up
        let a1 = a + BUS_STOP_LOCAL_M.max(first + CAR_LOCAL_M - a);
        let b1 = b - BUS_STOP_LOCAL_M.max(b - (last - CAR_LOCAL_M));
        let run = if a1 >= b1 {
            self.seconds(a, b, street_bus_kmh_at)
        } else {
            let far = CAR_LOCAL_M + CAR_END_M;
            let h1 = (a + far).min(b1);
            let h2 = (b - far).max(h1);
            self.seconds(a, a1, street_bus_kmh_at) + self.seconds(a1, h1, main_bus_kmh_at) + self.seconds(h1, h2, |_, _, lane| bus_kmh_at(CAR_OPEN_KMH, lane)) + self.seconds(h2, b1, main_bus_kmh_at) + self.seconds(b1, b, street_bus_kmh_at)
        };
        run + self.stop_s() + if self.busway_at(b - 1e-6) { BUSWAY_STOP_EXTRA_S } else { 0.0 }
    }
}

/// T-4257: what the drawing tool weighs roads by before any street grid is known: a plain bus's moving speed, km/h,
/// on local streets, on a trunk road or motorway, and on a constructed busway, where the car's local streets run at
/// `CAR_TOWN_KMH` (what `Pace::speed_runs` takes with no grid). The same functions as `Pace`, so the tool's idea of a
/// quick road is the sim's, but as in town: T-5565's rise out of town (`streets::bus_open_road_kmh`) left out, since
/// one weight serves every place and in town a motorway lifts a bus at most `BUS_TRUNK_MAX_X`.
pub fn road_speeds() -> [f64; 3] {
    let street = bus_kmh_at(CAR_TOWN_KMH, BUS_LANE_KMH);
    [street, super::streets::bus_fast_kmh(CAR_TOWN_KMH, CAR_TOWN_KMH, BUS_LANE_KMH, super::streets::BUS_TRUNK_MAX_X), super::params::BUSWAY_KMH]
}

/// A bus's moving speed on local streets where the car's run at `car`, on a line whose floor is `lane`.
fn street_bus_kmh_at(car: f64, trunk: bool, lane: f64) -> f64 {
    if trunk { bus_trunk_kmh(car, car, lane) } else { bus_kmh_at(car, lane) }
}

/// And on main roads, at the same place.
fn main_bus_kmh_at(car: f64, trunk: bool, lane: f64) -> f64 {
    let main = car_main_kmh(car);
    if trunk { bus_trunk_kmh(main, car, lane) } else { bus_kmh_at(main, lane) }
}

/// A bus's trip on automatic stops at road offsets `stop_s` (ascending), standing `dwell[i]` at each
/// stop between the ends, and `Pace::stand_s` inside the hop at each with no dwell of its own: speeding up after
/// each stop and braking before the next (`ramp`), to the hop's time. It also stands `Pace::stand_s` at each
/// point of `street` (ascending) inside a hop: the hop's time stays what `pace` gives, the bus running faster
/// between the stands.
pub fn profile(stop_s: &[f64], dwell: &[f64], street: &[f64], pace: &Pace) -> Profile {
    run_profile(stop_s, dwell, &[], street, pace, false)
}

/// The trip of a line with its own spacing (T-2885): each hop is `Pace::hop_time`, and the bus
/// stands `Pace::stand_s` inside it at each stop with no dwell of its own.
pub fn spaced_profile(stop_s: &[f64], dwell: &[f64], pace: &Pace) -> Profile {
    run_profile(stop_s, dwell, &[], &[], pace, true)
}

/// T-3378: `profile` or (`spaced`) `spaced_profile` where the stop at each of `stop_s` costs `cut[i]` seconds
/// less than `Pace::stop_s` (a BRT line at a BRT station), taken off the hop arriving there; where it
/// stands no dwell, it stands what its stop costs inside the hop, as a spaced line's stop does.
pub fn profile_cut(stop_s: &[f64], dwell: &[f64], cut: &[f64], street: &[f64], pace: &Pace, spaced: bool) -> Profile {
    run_profile(stop_s, dwell, cut, if spaced { &[] } else { street }, pace, spaced)
}

/// A city bus's speeding up and braking, m/s^2.
const BUS_ACCEL: f64 = 1.1;

/// Phases for a bus leaving a standstill at road offset `s0` at time `t` and standing again `d` metres on
/// after `dur` seconds: speeding up at `BUS_ACCEL`, cruising, braking at the same rate. The speed is
/// worked out so the stretch takes exactly `dur`; where `BUS_ACCEL` is too gentle for that (a short or
/// fast stretch) it accelerates and brakes harder, with no cruise.
fn ramp(out: &mut Vec<Phase>, t: f64, s0: f64, d: f64, dur: f64) {
    if !(d > 0.0 && dur > 0.0) {
        out.push(Phase { t, s: s0, v: 0.0, a: 0.0 });
        return;
    }
    let a = BUS_ACCEL;
    let disc = a * a * dur * dur - 4.0 * a * d;
    let (a, v) = if disc >= 0.0 { (a, 0.5 * (a * dur - disc.sqrt())) } else { (4.0 * d / (dur * dur), 2.0 * d / dur) };
    let r = 0.5 * v * v / a;
    out.push(Phase { t, s: s0, v: 0.0, a });
    if d - 2.0 * r > 1e-6 {
        out.push(Phase { t: t + v / a, s: s0 + r, v, a: 0.0 });
    }
    out.push(Phase { t: t + dur - v / a, s: s0 + d - r, v, a: -a });
}

fn run_profile(stop_s: &[f64], dwell: &[f64], cut: &[f64], street: &[f64], pace: &Pace, spaced: bool) -> Profile {
    let n = stop_s.len();
    let mut p = Profile::default();
    if n < 2 {
        return p;
    }
    let mut t = 0.0;
    p.arr.push(0.0);
    p.dep.push(0.0);
    for i in 0..n - 1 {
        let mut run = if spaced { pace.hop_time(stop_s[i], stop_s[i + 1], stop_s[0], stop_s[n - 1]) } else { pace.auto_time(stop_s[i], stop_s[i + 1]) };
        let c = cut.get(i + 1).copied().unwrap_or(0.0).clamp(0.0, BUS_STOP_S);
        // half the hop at least stays moving, however short
        run = (run - c).max(0.5 * run);
        let d = (stop_s[i + 1] - stop_s[i]).max(0.0);
        let mut own_stand = 0.0;
        if i + 1 < n - 1 && dwell.get(i + 1).copied().unwrap_or(0.0) <= 0.0 {
            // an automatic hop's time is pro rata to its length (`Pace::auto_time`): a short one keeps most of it moving
            own_stand = pace.stand_s().min(pace.stop_s() - c).min(if spaced { run } else { 0.4 * run });
            run -= own_stand;
        }
        let lo = street.partition_point(|&s| s <= stop_s[i]);
        let hi = street.partition_point(|&s| s < stop_s[i + 1]);
        let ss = &street[lo..hi.max(lo)];
        // at most 40% of the hop standing; the rest is the same time spent moving
        let stand_at = if ss.is_empty() || run <= 0.0 { 0.0 } else { pace.stand_s().min(0.4 * run / ss.len() as f64) };
        let moving = run - stand_at * ss.len() as f64;
        let v = if moving > 0.0 { d / moving } else { 0.0 };
        // each stretch between two standstills takes what it did at the hop's mean speed, drawn as a ramp
        let (mut from, mut at) = (stop_s[i], t);
        if v > 0.0 {
            for &s in ss {
                let arrive = at + (s - from) / v;
                ramp(&mut p.phases, at, from, s - from, arrive - at);
                p.phases.push(Phase { t: arrive, s, v: 0.0, a: 0.0 });
                (from, at) = (s, arrive + stand_at);
            }
            ramp(&mut p.phases, at, from, stop_s[i + 1] - from, t + run - at);
        } else {
            p.phases.push(Phase { t, s: stop_s[i], v: 0.0, a: 0.0 });
        }
        t += run;
        p.arr.push(t);
        let stand = own_stand + if i + 1 < n - 1 { dwell.get(i + 1).copied().unwrap_or(0.0).max(0.0) } else { 0.0 };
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

#[cfg(test)]
mod tests;

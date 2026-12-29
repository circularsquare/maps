//! What demand reads, and what must stay beside it (T-6463): the constants, small functions and
//! world frame that both models use, kept out of `track` so demand's pipeline programs compile
//! without the track model. Keep this module minimal—only what demand reads, plus items that share
//! a bitfield or definition with it (such as all six station upgrade bits together).

pub mod frame;

#[cfg_attr(feature = "track-api", wasm_bindgen::prelude::wasm_bindgen)]
pub fn stop_discount_rate(first_km: f32, base: f32, last_km: f32, last: f32) -> f32 {
    (last - base) / (last_km - first_km)
}

#[cfg_attr(feature = "track-api", wasm_bindgen::prelude::wasm_bindgen)]
pub fn stop_charge(amount: f32, distance_fare: f32) -> f32 {
    amount.max(-distance_fare)
}

// ---- periods and vehicle capacities (re-exported by track::params and track::boarding) ----

/// The five periods of SPEC 4.2 in the demand kernel's order (morning peak, midday, evening
/// peak, evening, night): start and end hour, and which row schedules them. High runs 6-20,
/// medium 20-24, low 0-6 (Anita, 2026-10-27, T-1536). A row is a set of whole periods: demand
/// solves each period on its own row's trains.
pub const PERIOD_HOURS: [(f64, f64); 5] = [(6.0, 10.0), (10.0, 16.0), (16.0, 20.0), (20.0, 24.0), (0.0, 6.0)];
pub const PERIOD_ROW: [usize; 5] = [0, 0, 0, 1, 2];
pub const PERIODS: usize = PERIOD_HOURS.len();

/// Each period's busiest hour against its mean hour (T-087): how riders arrive over it (the
/// boarding account's shape, demand's crowding).
pub const PEAK_HOUR_FACTOR: [f32; 5] = [1.4, 1.15, 1.4, 1.3, 1.5];

/// Seats, riders at the rated load (100%) and at crush (150%, T-2186) per 20 m car.
pub const SEATS_PER_CAR: f64 = 44.0;
pub const RATED_PER_CAR: f64 = 160.0;
pub const CRUSH_PER_CAR: f64 = 240.0;

/// A Standard bus's riders at crush: 7/24 of a train car (T-5950, Anita 12-09; demand's `BUS_CARS`), 47 at the rated load.
pub const BUS_CRUSH: f64 = 70.0;

/// T-1255: a rider comes and waits for a train with room only when the riders ahead all get on
/// within this long (DECISIONS 2026-10-25); demand's cap (`kernel::capacity_fit`) is the same queue.
pub const WAIT_FOR_ROOM_S: f64 = 1800.0;

// ---- in-period arrival shapes (re-exported by track::boarding) ----

/// How each period's boardings spread over it: the peaks and midday rise to the middle and fall
/// away (a tent), the evening falls from its start, the night is busiest at its two ends. Scaled so
/// the busiest hour has the demand model's busiest-hour factor (T-087) times the period's mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Tent,
    Falling,
    Valley,
}
pub const SHAPE: [Shape; PERIODS] = [Shape::Tent, Shape::Tent, Shape::Tent, Shape::Falling, Shape::Valley];

/// The shape's deviation from flat, `g(x)` on [0, 1), mean 0, between -1 and 1.
pub fn shape_g(s: Shape, x: f64) -> f64 {
    let tent = 1.0 - (2.0 * x - 1.0).abs(); // 0 at the ends, 1 in the middle
    match s {
        Shape::Tent => 2.0 * tent - 1.0,
        Shape::Falling => 1.0 - 2.0 * x,
        Shape::Valley => 1.0 - 2.0 * tent,
    }
}

/// `x + c * integral of g from 0 to x`: the share of a period's arrivals by fraction `x` of it.
pub fn shape_cum(s: Shape, c: f64, x: f64) -> f64 {
    let tent = if x <= 0.5 { 2.0 * x * x - x } else { 3.0 * x - 2.0 * x * x - 1.0 };
    let g = match s {
        Shape::Tent => tent,
        Shape::Falling => x - x * x,
        Shape::Valley => -tent,
    };
    x + c * g
}

/// How strongly a period's shape is applied: `c` such that the busiest clock hour is `factor`
/// times the mean hour, at most 1 (no negative rates). `busiest` is the mean of `g` over that
/// hour: a tent's middle hour (beside the middle on an even number of hours), the falling shape's
/// first, the valley's first or last.
pub fn shape_strength(s: Shape, hours: f64, factor: f64) -> f64 {
    let even = (hours.round() as i64) % 2 == 0;
    let busiest = match s {
        Shape::Tent if even => 1.0 - 2.0 / hours,
        Shape::Tent | Shape::Falling => 1.0 - 1.0 / hours,
        Shape::Valley => 1.0 - 2.0 / hours,
    };
    if busiest <= 0.0 { 0.0 } else { ((factor - 1.0) / busiest).clamp(0.0, 1.0) }
}

// ---- service span marks and shared-stretch tolerance (re-exported by track::span) ----

/// Demand's marks in a `line_span` beside a share in 0..1: a stop the run passes on the other track,
/// where nobody boards or gets off (T-3332); one where riders only get off (T-4013); and one where
/// they only board, stored as this plus the share (T-4013).
pub const SPAN_PASS: f32 = -1.0;
pub const SPAN_NO_BOARD: f32 = -2.0;
pub const SPAN_NO_ALIGHT: f32 = 2.0;

/// A `line_span` value read: the share of riders with a train due within their tolerance, whether
/// riders may board there, and whether they may get off.
#[inline]
pub fn stop_span(v: f32) -> (f32, bool, bool) {
    if v <= -1.5 {
        (0.0, false, true)
    } else if v < 0.0 {
        (0.0, false, false)
    } else if v >= 1.5 {
        (v - SPAN_NO_ALIGHT, true, false)
    } else {
        (v, true, true)
    }
}

/// A `line_span` value with its share held to 0..1 and its marks kept.
pub fn span_clamped(v: f32) -> f32 {
    match stop_span(v) {
        (_, false, true) => SPAN_NO_BOARD,
        (_, false, false) => SPAN_PASS,
        (phi, true, false) => SPAN_NO_ALIGHT + phi.clamp(0.0, 1.0),
        (phi, true, true) => phi.clamp(0.0, 1.0),
    }
}

/// Rides to the next stop within this of the shortest are one stretch, seconds (the track side's one pattern,
/// `capacity::FOLLOW_TIMED_MIN_S`; demand's `EVEN_RIDE_MIN` is this).
pub const SAME_RIDE_S: f64 = 30.0;

// ---- station upgrades (re-exported by track::upgrades) ----

/// Turnback sidings past the platform: a line turning here holds its platforms only for the dwell.
pub const TERMINAL: u8 = 1;
/// Car park, bus bays and bike racks: a ride to the station costs `PARK_RIDE_MIN` perceived minutes less.
pub const PARK_RIDE: u8 = 2;
/// Waits at the station count at `WAITING_ROOM_WAIT` of their minutes in mode choice.
pub const WAITING_ROOM: u8 = 4;
/// Passing tracks (T-2231): the station panel's button for them. T-3972: they are real track now (`track::passing`), so no
/// station carries the bit: it is read only from saves before, as bit 7 of the node flags, and laid as track on load
/// (`TrackWorld::lay_old_passing`).
pub const PASSING: u8 = 8;
/// In a station building (T-2220): set in demand's snapshot on a building's members (the clock
/// worker, game/buildings.ts), never bought or saved, so not in `ALL`. A change there counts
/// `BUILDING_CHANGE` of its fixed minutes (the walk whole), and a wait there counts as in a
/// waiting room (T-2276).
pub const IN_BUILDING: u8 = 16;
/// A BRT station (T-3378): set in demand's snapshot alone (the clock worker), never bought or saved. A wait
/// there counts as in a waiting room (T-4012: built in, so none is sold there), and it takes a tram stop's slot among
/// a cell's nearest stations (`access::TRAM_SLOTS`).
pub const BRT_STATION: u8 = 32;

pub const PARK_RIDE_MIN: f32 = 10.0;
pub const WAITING_ROOM_WAIT: f32 = 0.8;
/// A change's fixed 2 minutes count 1 (T-2276).
pub const BUILDING_CHANGE: f32 = 0.5;
/// Walking speed through a station passage (moving walkways), m/s.
pub const PASSAGE_MPS: f32 = 2.0;

// ---- car street speeds (re-exported by track::streets) ----

/// The car's speed on local streets in open country, km/h (`Params::road_town_kmh`).
pub const CAR_TOWN_KMH: f64 = 44.0;
/// And where homes and jobs are dense (`Params::road_city_kmh`), on local streets and main roads alike.
pub const CAR_CITY_KMH: f64 = 16.5;
/// Homes and jobs a km² of land at which it is half way between them (`Params::road_dens50`).
pub const CAR_DENS50: f64 = 5000.0;
/// The car's speed on main roads in open country, km/h (`Params::road_far_kmh`).
pub const CAR_FAR_KMH: f64 = 88.0;
/// And on open highway, past each end's main roads (`Params::road_open_kmh`).
pub const CAR_OPEN_KMH: f64 = 110.0;

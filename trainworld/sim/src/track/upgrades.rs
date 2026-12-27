//! Station upgrades (T-1281, notes/T-1281.md): bits of a station's saved flags, their prices and
//! the turning rules they change. Bought on a blueprint station with it, or paid at once on a
//! constructed one; removing a constructed one refunds nothing. Each pays `UPKEEP_SHARE` of its price a day.

use super::lv::Lv;
use super::params::{at_level, level_mult, TrackKind, BASE_COST_PER_KM, WATER_COST};

pub use crate::shared::{
    BRT_STATION, BUILDING_CHANGE, IN_BUILDING, PARK_RIDE, PARK_RIDE_MIN, PASSAGE_MPS, PASSING, TERMINAL, WAITING_ROOM,
    WAITING_ROOM_WAIT,
};
pub const ALL: u8 = TERMINAL | PARK_RIDE | WAITING_ROOM | PASSING;

/// The terminal's price: this much double track at the station's level.
pub const TERMINAL_KM: f64 = 1.0;
pub const PARK_RIDE_COST: f64 = 20.0;
/// A tram stop's park and ride is a smaller lot (about 300 spaces; Anita 2026-11-25, to stop spamming them), so US$10k a game day of upkeep.
pub const TRAM_PARK_RIDE_COST: f64 = 5.0;
pub const WAITING_ROOM_COST: f64 = 5.0;

/// A passage between two stations (the player's link, T-197): a base price plus this a km of the
/// straight line between them, at most `PASSAGE_MAX_M` long; changing through it walks that line
/// at `PASSAGE_MPS` (moving walkways).
pub const PASSAGE_BASE: f64 = 10.0;
pub const PASSAGE_PER_KM: f64 = 90.0;
pub const PASSAGE_MAX_M: f64 = 1000.0;

/// A passage's price, US$M, for its straight line of `m` metres.
pub fn passage_price(m: f64) -> f64 {
    PASSAGE_BASE + PASSAGE_PER_KM * m / 1000.0
}

/// A station building (T-2217, `building.rs`): US$2,000 a m² of floor, paid at once.
pub const BUILDING_PER_M2: f64 = 0.002;

/// T-3922 (Anita 2026-11-21, to stop free spamming): the upkeep a game day of everything bought on a station (the
/// four upgrades, passages, buildings) over its price: 0.1% matched a port's ratio (US$10k a game day on US$10M)
/// and ground track's (US$35k on US$37.5M a km); Anita raised it to 0.2%. Prices stay real and upkeep is a game day's, so this is the game's
/// ratio as the player sees it, not a real figure times `ECONOMY`.
pub const UPKEEP_SHARE: f64 = 0.002;

/// The upkeep a game day, US$M, of upgrades that cost `price` US$M.
pub fn upkeep(price: f64) -> f64 {
    price * UPKEEP_SHARE
}

/// A station building's price, US$M, for `m2` of floor.
pub fn building_price(m2: f64) -> f64 {
    BUILDING_PER_M2 * m2
}

/// Least a turn holds, summed over the tracks it is pooled across (turnaround + margin, at least
/// this): 15 an hour on one track, 30 on two (about Toronto's 30 an hour theoretical), so a
/// short turnaround never turns more than a real terminus does.
pub const POOLED_TURN_MIN_S: f64 = 240.0;

/// Occupancy per train of a turn pooled over `tracks` (the places a turning train can stand,
/// `capacity::turn_places`), from the line's turnaround plus `margin`.
pub fn pooled_turn_s(turnaround_s: f64, margin_s: f64, tracks: f64) -> f64 {
    (turnaround_s + margin_s).max(POOLED_TURN_MIN_S) / tracks.max(1.0)
}

/// One upgrade's price, US$M, at a station on track of `kind`: tram track's km is at the tram kind's level table
/// (T-3574). Passing tracks are priced as the track they lay (T-3972), 0 here.
pub fn price(bit: u8, level: Lv, wet: bool, kind: TrackKind) -> f64 {
    let own_table = kind.spec().family != 0;
    let mult = if own_table { level.blend(|l| at_level(&kind.spec().level_mult, l)) } else { level.blend(level_mult) };
    let km = |km: f64| km * BASE_COST_PER_KM * mult * if wet { WATER_COST } else { 1.0 };
    match bit {
        TERMINAL => km(TERMINAL_KM),
        PARK_RIDE => if kind.is_tram() { TRAM_PARK_RIDE_COST } else { PARK_RIDE_COST },
        WAITING_ROOM => WAITING_ROOM_COST,
        _ => 0.0,
    }
}

/// All of a station's upgrades, US$M.
pub fn cost(bits: u8, level: Lv, wet: bool, kind: TrackKind) -> f64 {
    [TERMINAL, PARK_RIDE, WAITING_ROOM].iter().filter(|&&b| bits & b != 0).map(|&b| price(b, level, wet, kind)).sum()
}

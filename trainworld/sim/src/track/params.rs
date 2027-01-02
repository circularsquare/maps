//! Every tuning constant of the track model in one place (SPEC 6, notes/T-008.md, notes/T-040.md).

use super::lv::Lv;

// ---- geometry and speed (SPEC 6.1) ----

/// Lateral acceleration allowed in curves, m/s² (LGV design: 7,000 m for 320 km/h).
pub const A_LAT: f64 = 1.1;
/// Smallest radius a player may build on rail, m (19 km/h; T-3082: the Chicago Loop's corners are
/// about 27 m).
pub const MIN_RADIUS: f64 = 25.0;
/// High-speed track's smallest radius, m (27 km/h); unchanged by T-3082, which lowered rail's only.
pub const HSR_MIN_RADIUS: f64 = 50.0;
/// Smallest radius a traced real line takes, m (38 km/h): a jagged source must not slow its trains.
pub const TRACE_MIN_RADIUS: f64 = 100.0;
/// The cap on track other than high speed, m/s (160 km/h).
pub const V_TOP: f64 = 160.0 / 3.6;
/// The cap on high-speed track, m/s (T-817).
pub const V_HSR: f64 = 320.0 / 3.6;
/// The lowest speed limit the player can put on a piece of track, km/h (T-3405), as on a line (T-2987).
pub const EDGE_LIMIT_MIN: u16 = 40;
/// Auto radius cap: the smallest whole-metre radius that already allows V_TOP
/// (ceil(44.44² / 1.1) = 1,796 m; T-008 rounds it to 1,800).
pub const R_CAP: f64 = 1796.0;
/// Design speeds the drawing tool offers, km/h (T-817): the auto radius of track it draws is
/// capped at `design_radius` of the one chosen. 160 is `R_CAP`.
pub const DESIGN_SPEEDS: [f64; 4] = [160.0, 200.0, 250.0, 320.0];
/// T-3121: the lowest design speed the drawing tool takes, km/h: its radius (29 m) is over rail's
/// smallest.
pub const DESIGN_MIN_KMH: f64 = 20.0;
/// A guard on the numbers, km/h, far past any speed a player means: its radius (70 million km) is
/// straight on any map, fits the save's radius field and keeps its digits in `Piece::at_plane`.
pub const DESIGN_GUARD_KMH: f64 = 1_000_000.0;
/// T-3169: the flyover target max speed before the player sets one, km/h: the speed a real
/// flyover's crossing leg is laid out for where it has the room (DECISIONS.md).
pub const FLYOVER_KMH: f64 = 80.0;

/// The smallest whole-metre radius that allows `kmh`: 1,796 m at 160, 2,806 at 200, 4,385 at 250,
/// 7,183 at 320.
pub fn design_radius(kmh: f64) -> f64 {
    ((kmh / 3.6).powi(2) / A_LAT).ceil()
}
/// Positions and radii are quantised to this (1 mm) when the player places them, so derived
/// geometry is a deterministic f64 function of the save.
pub const QUANT: f64 = 0.001;
/// T-3883: the least turn an arc must make to limit speed, rad (0.017 degrees). A vertex a tool lays on a
/// straight (a bridge's or a crossing's ramp end) is put on the millimetre grid, so its legs meet at
/// up to about 1e-4 rad and it gets the automatic radius's 160 km/h arc a few millimetres long. In
/// real saves 3e-4 and 1e-3 free the same pieces (notes/T-3883.md).
pub const MIN_TURN: f64 = 3e-4;
/// Every edge end at a node must leave along the node's heading or its reverse, within this (rad).
pub const HEADING_TOL: f64 = 0.003;
/// Slack when checking that two tangent lengths fit on one leg, m.
pub const FIT_TOL: f64 = 0.01;
/// Intersections closer than this to a node both edges share are the node itself, not a crossing.
pub const SHARED_NODE_CLEAR: f64 = 25.0;
/// A piece's neighbouring tracks lie this far apart by default, m (double track 2 m either side of its centre
/// line, T-319); `compile.rs`.
pub const TRACK_PITCH_M: f64 = 4.0;
/// T-4865: the widest centre-to-centre spacing between parallel tracks the track tool sets, m.
pub const TRACK_PITCH_MAX_M: f64 = 20.0;
/// T-7156: widest rail-to-rail gap a pair stroke covers at every zoom, m (where doubles start to spread,
/// `TRACK_PITCH_M` is 4/7 of a line width, so one line width is 7 m there).
pub const PAIR_COVER_M: f64 = 1.75 * TRACK_PITCH_M;
/// How far the outer tracks of a piece of `n` tracks `pitch` m apart lie from its centre line, m.
pub fn outer_offset_at(n: usize, pitch: f64) -> f64 {
    (n.max(1) as f64 - 1.0) / 2.0 * pitch
}
/// Smallest centre-line radius for a piece whose innermost track needs `min_r` and whose outermost
/// track lies `outer_off_m` from the centre line (`validate::inside_tight`'s rule).
pub fn min_centre_radius(min_r: f64, outer_off_m: f64) -> f64 {
    min_r + if outer_off_m > TRACK_PITCH_M / 2.0 + 1e-6 { outer_off_m } else { 0.0 }
}
/// Across a node, the gap between the outer tracks of two neighbouring piece ends, m (T-3444 05-sim
/// "Node positions"): two double ends' centres 8 m apart, so their tracks never interleave.
pub const END_GAP_M: f64 = 4.0;
/// T-3976: the strip a platform between two tracks stands on, m (an island's, notes/T-4758.md decision 7): the tracks
/// either side are pushed apart to `TRACK_PITCH_M` plus this (`Network::station_spread`).
pub const PLATFORM_STRIP_M: f64 = 6.0;
/// T-7878: the narrowest platform strip between two tracks when 6 m doesn't fit, m (and the threshold from which
/// already-spaced tracks stay put: `TRACK_PITCH_M + PLATFORM_STRIP_MIN_M`).
pub const PLATFORM_STRIP_MIN_M: f64 = 4.0;
/// T-3976, T-7878: the least a spread's S keeps from a node, another station's platform or a ramp, m.
pub const SPREAD_CLEAR_M: f64 = 5.0;
/// T-4940: the least speed a drawn crossover, parted double or shunt S is laid for where room is short, m/s (40 km/h).
pub const S_LEAST_V: f64 = 40.0 / 3.6;
/// T-5462: the speed an auto-laid crossover is sized and priced for, or its track's own where lower, m/s (58 m on 4 m
/// pitch, not the ~170 m 160 km/h would take). Drawn crossovers keep the length the player draws.
pub const AUTO_XO_V: f64 = 55.0 / 3.6;
/// T-6124 (R73): top speed of a train running against its track's way more than `throat::THROAT_MAX_M` from where it
/// turns back, m/s (40 km/h, on-sight / restricted speed, matching `EDGE_LIMIT_MIN`).
pub const WRONG_WAY_V: f64 = 40.0 / 3.6;
/// Base length of a new end ease, m.
pub const EASE_M: f64 = 80.0;
/// Match the steepest slope of a single leaving the outer track of a quad.
pub const EASE_JUMP_M: f64 = 6.0;
/// Linear reach of leads and old bundle ramps, m.
pub const TAPER_M: f64 = 40.0;
/// T-3955 / T-5168: polyline sampling step where track offsets vary (easing, tapering, or station spread S-curves), m (`network.ts::OFFSET_STEP_M`).
pub const OFFSET_STEP_M: f64 = 5.0;
/// T-3120 / T-5171: how far from a junction a single track's shifted end may be held off its line beside a neighbouring track, m (`network.ts::LEG_REACH_M`).
pub const LEG_REACH_M: f64 = 300.0;

// ---- levels (SPEC 6.1) ----

/// T-4711: -30 to +30 (240 m), the app's "Any level"; its other choices offer -3 to +3 and -5 to +5
/// (`TrackApi::set_level_reach`).
pub const MIN_LEVEL: i8 = -30;
pub const MAX_LEVEL: i8 = 30;
/// A table by level lists -5 to +5 (T-3691), `LEVELS` values; `at_level` carries it past them.
pub const TABLE_REACH: i8 = 5;
pub const LEVELS: usize = (2 * TABLE_REACH + 1) as usize;
/// The highest level up or down the game's own tools (a ramp over track, a flyover) go to with the app's
/// choice of -3 to +3 (`TrackApi::set_level_reach`).
pub const BASE_REACH: i8 = 3;
/// T-4711: a table by level's value at `level`: past the table's ends, its outermost step again for each level
/// further (rail's track 0.5 a level up and 0.4 down, a station's 15 and 25).
pub fn at_level(t: &[f64; LEVELS], level: i8) -> f64 {
    let (r, n) = (TABLE_REACH, LEVELS - 1);
    if level > r {
        t[n] + (t[n] - t[n - 1]) * (level - r) as f64
    } else if level < -r {
        t[0] + (t[0] - t[1]) * (-r - level) as f64
    } else {
        t[(level + r) as usize]
    }
}
/// Height between levels, m.
pub const LEVEL_H: f64 = 8.0;
pub const MAX_GRADE: f64 = 0.04;
/// Ramp length per level of height change, m (8 m at 4%): every ramp before T-3027, and the
/// default stored as 0 off high-speed track.
pub const RAMP_PER_LEVEL: f64 = LEVEL_H / MAX_GRADE;
/// T-3027 (Anita, 2026-11-20): a ramp's speed limit, km/h per metre of ramp per level, so 200 m a
/// level is 160 and 400 m is 320. The lie: real ramps this short would need vertical curves good
/// for about 65 km/h at 200 m (DECISIONS.md).
pub const RAMP_KMH_PER_M: f64 = 0.8;
/// T-3027, T-6484: the shortest ramp per level where there is no room for a longer one, m: 120 m
/// on rail (6.67%, 96 km/h), 75 m on tram and busway track (10.7%, 60 km/h), 86 m on monorail (9.3%, 69 km/h).
pub const RAMP_FLOOR: f64 = 120.0;
pub const TRAM_RAMP_FLOOR: f64 = 75.0;
/// T-6484: the least ramp length per level tools and automatic flyovers aim for where there is
/// room, m: 5% on rail (128 km/h), 8% on tram and busway track (80 km/h), about 6% on monorail (135 m).
pub const RAMP_AIM_FLOOR: f64 = 160.0;
pub const TRAM_RAMP_AIM_FLOOR: f64 = 100.0;

/// T-3027: the ramp per level the drawing tool aims for at a target of `kmh`, m: the length whose
/// speed limit is that target (400 m at 320), never under `floor`.
pub fn ramp_for(kmh: f64, floor: f64) -> u16 {
    (kmh / RAMP_KMH_PER_M - 1e-9).ceil().max(floor).min(u16::MAX as f64) as u16
}

// ---- stations and trains (SPEC 6.1, 6.3) ----

pub const PLATFORM_MIN: u16 = 60;
pub const PLATFORM_MAX: u16 = 400;
pub const PLATFORM_STEP: u16 = 20;
pub const CAR_LEN: f64 = 20.0;
pub const DEFAULT_DWELL_S: f32 = 30.0;
pub const DEFAULT_TURNAROUND_S: f32 = 180.0;
/// What a bus stands at a train station, and where its line ends, s.
pub const BUS_DWELL_S: f32 = 30.0;
pub const BUS_TURN_S: f32 = 120.0;

/// Traction: 1.0 m/s² up to 60 km/h, 0.5 m/s² to 200 km/h, 0.3 m/s² above, which only high-speed
/// trains reach (T-817). A constant-power EMU falls off with speed; bands keep every phase at
/// constant acceleration, so keyframes stay exact. Braking 0.9 m/s² (normal service braking;
/// 1.1-1.3 is the usual maximum service rate). notes/T-040.md.
pub const TRAIN_PULL: [f64; 3] = [1.0, 0.5, 0.3];
pub const ACCEL_SWITCH_V: f64 = 60.0 / 3.6;
pub const ACCEL_TOP_V: f64 = 200.0 / 3.6;
pub const BRAKE: f64 = 0.9;

// ---- costs, US$M (SPEC 6.4) ----

/// Per route-km of double track at multiplier 1, which is the first viaduct and cut and cover (T-1928,
/// Anita 2026-11-02, notes/T-1897.md): ground is 0.5 of it (US$37.5M; T-2017), bored tunnels 1.6 and 2.0, a
/// bored tunnel near cheap-country metros (Korea, Spain: about $100-150M a tunnelled km with stations).
pub const BASE_COST_PER_KM: f64 = 75.0;
/// Multiplier per level, -5 to +5 (`at_level`): 0.5 a level up from +1, 0.4 a level down from -2 (T-3691).
pub const LEVEL_MULT: [f64; LEVELS] = [2.8, 2.4, 2.0, 1.6, 1.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
pub const SINGLE_TRACK_COST: f64 = 0.6;
/// Each additional track shares the same alignment with the first.
pub const TRACK_SHARE_PER: f64 = 0.4;
/// High-speed track's price over double track at the same level (T-817, notes/T-817.md).
pub const HSR_COST: f64 = 1.5;
/// The track count a blueprint quote row gives high-speed track (`blueprint_cost_items`).
pub const HSR_ROW: u8 = 3;
/// the same for tram track (T-2926): a quote row's price is the tram table's, not rail's
pub const TRAM_ROW: u8 = 4;
/// and for street tram track (T-2927)
pub const STREET_TRAM_ROW: u8 = 5;
/// T-3352: a single-track row of those kinds is the kind's row plus this
pub const SINGLE_ROW_OFFSET: u8 = 3;
/// T-3378: and for a busway, always double (past the single rows of the three above)
pub const BUSWAY_ROW: u8 = 9;
/// T-4485: and for monorail (single-track is this plus `SINGLE_ROW_OFFSET`)
pub const MONORAIL_ROW: u8 = 10;
/// and for rubber-tyred metro, likewise
pub const RUBBER_ROW: u8 = 11;
/// and for a cable, likewise
pub const CABLE_ROW: u8 = 12;
pub const MAGLEV_ROW: u8 = CABLE_ROW + SINGLE_ROW_OFFSET + 1;
pub const WATER_COST: f64 = 2.0;
/// 200 m station with two platform tracks: the part every station has wherever it is (platforms,
/// halls, systems), plus its structure's part by level, -5 to +5 (`at_level`): 50 + 25 a level down,
/// 25 + 15 a level up. Ground to -2 is 75 to 150, half, where track is 0.45 (T-1267).
pub const STATION_FIXED_200: f64 = 50.0;
pub const STATION_LEVEL_200: [f64; LEVELS] = [175.0, 150.0, 125.0, 100.0, 75.0, 25.0, 40.0, 55.0, 70.0, 85.0, 100.0];
pub const SINGLE_TRACK_STATION: f64 = 0.7;
/// The share of a station's price that is the same whatever its length; the rest is in proportion to it, whole at 200 m.
pub const STATION_LENGTH_FIXED: f64 = 0.4;
/// A tram stop's price on the ground, US$M, and off it the share of a train station's by level.
pub const TRAM_STOP_COST: f64 = 4.0;
pub const TRAM_STOP_SHARE: f64 = 0.2;
pub const JUNCTION_KM: f64 = 0.25;
pub const FLYOVER_KM: f64 = 0.6;
pub const FLAT_CROSSING_KM: f64 = 0.1;
/// Water mask sampling step along track, m: half the pack mask's 25 m pixel (notes/T-004.md).
pub const WATER_STEP: f64 = 12.5;
/// Unbroken water in metres that needs no ramps, so a small lake can be crossed at grade.
pub const SMALL_WATER_M: f64 = 100.0;
/// The mask reads water in from both banks, so 90 m counted represents about 100 m drawn.
pub const SMALL_WATER_COUNTED: f64 = 90.0;
/// A pack mask reads as water where the 0/1 values of the four cells around a point, weighted by closeness,
/// add to this or more (T-3553): the cells reach up to ~15 m past the drawn coast, so ground track near a shore
/// stays on land, and a 50 m channel still leaves a band (about 35 m) the sampling catches.
pub const WATER_READ: f64 = 0.8;
/// What each terrain class adds to the level's multiplier (T-1890, Anita 2026-10-31): flat, low
/// hills, high hills, mountains. Added, so at grade in mountains is 0.5 + 3 = 3.5x.
pub const TERRAIN_SURCHARGE: [f64; 4] = [0.0, 0.5, 1.2, 3.0];
/// What water adds to track's multiplier at any level (T-1890); stations, junctions and crossings
/// over water take `WATER_COST` times their price.
pub const WATER_SURCHARGE: f64 = 2.5;
/// The most unbroken water a viaduct or a cut and cover tunnel may cross, m (T-1930): Hangzhou Bay's
/// rail bridge is 29 km. Bored tunnels have no limit.
pub const WATER_SPAN_MAX: f64 = 30_000.0;
/// The farthest apart a cable's towers are drawn, m: a guess, real ones stand 150 to 300 m apart.
pub const TOWER_GAP_M: f64 = 300.0;
/// No tower stands this close to a station's stop, m.
pub const TOWER_STATION_M: f64 = 15.0;
/// How far each side of a stop its cabins are drawn creeping, m: half a cable's platform.
pub const CABIN_CREEP_M: f64 = 10.0;
/// How far past its last stop a cable's wire runs straight on, and its cabins on it, before the half circle over to the other
/// wire, m: the circle's far point is 7 m out, inside the 10 m of platform.
pub const CABIN_ROUND_M: f64 = 5.0;
/// The whole way round an end, from the stop on one wire to the stop on the other, m: 16.3.
pub const CABIN_WAY_M: f64 = 2.0 * CABIN_ROUND_M + std::f64::consts::PI * TRACK_PITCH_M / 2.0;
/// The lowest level the terrain surcharge applies to: bored tunnels (-2 and down) cost the same anywhere.
pub const TERRAIN_MIN_LEVEL: i8 = -1;
/// Terrain sampling step along track, m: under a quarter of the class grid's ~115 m cell (T-1854).
pub const TERRAIN_STEP: f64 = 25.0;
/// Width of a terrain hex across its flats, in world widths on the mercator plane (T-2890): 1/768 of
/// a degree of longitude, about 110 m at 40 N. The app draws the same lattice (`game/terrain.ts`).
pub const TERRAIN_HEX: f64 = 1.0 / (360.0 * 768.0);
/// How far east the hex lattice is shifted, world widths: 1/16 of a class grid cell at 960 a degree,
/// so no hex centre falls exactly on a cell edge, where rounding could pick different cells here and
/// in the app.
pub const TERRAIN_HEX_SHIFT: f64 = 1.0 / (360.0 * 15360.0);
/// Per road that track at ground level crosses, US$M (T-1929; 10 since T-2732, Anita, standing in for
/// the buildings cleared: a viaduct is cheaper to build from about 3.75 crossings a km, open country's
/// under 1 a km stays cheapest at grade). Each road comes with its weight, a motorway's 3 (app `roadTiles.ts`).
pub const ROAD_CROSSING_COST: f64 = 10.0;
/// Step along track for finding road crossings, m: chords this long stray under 20 cm from a
/// 300 m curve.
pub const ROAD_STEP: f64 = 20.0;
/// Share of running cost saved where trains reach `SLOW_SAVING_AT` of their type's top speed or less; none at the top speed.
pub const SLOW_SAVING_MAX: f64 = 0.10;
pub const SLOW_SAVING_AT: f64 = 0.70;
/// Price of one 20 m car, US$M (T-028; a New York R211 car is about 2.6). Trains are bought when
/// the running lines need more cars than the network owns; spare cars are kept, never sold.
pub const CAR_PRICE: f64 = 2.5;
/// A tram section's price, US$M (T-2926; section 8: about 2 for 20 m).
pub const TRAM_CAR_PRICE: f64 = 2.0;
/// A high-speed car's price, US$M (T-817, T-867): 1.5x a car.
pub const HS_CAR_PRICE: f64 = 3.75;
/// A monorail car's price, US$M (T-4485).
pub const MONORAIL_CAR_PRICE: f64 = 3.0;
/// A rubber-tyred metro car's price, US$M.
pub const RUBBER_CAR_PRICE: f64 = 2.5;
/// Guess, US$M.
pub const MAGLEV_CAR_PRICE: f64 = 10.0;
/// A cable car's price, US$M.
pub const CABIN_PRICE: f64 = 0.1;
/// Upkeep a day, real US$ (US$35k, 50k, 100k, 130k, 10k and 40k a game day at `ECONOMY`), charged
/// whether trains run or not (T-867, notes/T-867.md): per route-km of constructed double track,
/// by its kind and tracks and less what its trains pay (`cost::track_upkeep`), and per constructed station.
/// Track pays by structure (T-1931, Anita 2026-11-02): ground, viaduct (+1 to +5), cut and cover
/// (-1), bored tunnel (-2 to -5); an edge pays the dearest it touches (`cost::track_upkeep_km`). A
/// station pays `UPKEEP_STATION` at grade or above and `UPKEEP_STATION_UNDER` below ground, -1 to
/// -5, where its construction price takes the dearer per-level step (`cost::station_upkeep`).
/// Anita's figures (track: T-2619, 2026-11-06, research/upkeep-france.md; stations: T-7996, 2026-12-24).
pub const UPKEEP_GROUND_KM: f64 = 350.0;
pub const UPKEEP_VIADUCT_KM: f64 = 500.0;
pub const UPKEEP_CUT_KM: f64 = 1000.0;
pub const UPKEEP_BORED_KM: f64 = 1300.0;
pub const UPKEEP_STATION: f64 = 100.0;
pub const UPKEEP_STATION_UNDER: f64 = 400.0;
/// A station with one platform track (a one way station, or a stop on single track with no passing
/// loop) pays this share of either station figure (Anita, 2026-11-13); `Network::one_platform`.
pub const UPKEEP_ONE_PLATFORM_SHARE: f64 = 0.6;

/// A station's upkeep, real US$: a flat amount a day by the kind of station, and an amount each time a rider boards or
/// disembarks there, which the app works out from its riders (`useByStop`, app/src/game/moneyRules.ts).
pub struct UpkeepRates {
    pub station: f64,
    pub station_under: f64,
    pub port: f64,
    pub stop: f64,
    pub bus_station: f64,
    /// a rider at a train or cable car station, or a port
    pub rider: f64,
    pub rider_stop: f64,
    pub rider_bus: f64,
}
static UPKEEP_RATES: UpkeepRates = UpkeepRates {
    station: UPKEEP_STATION,
    station_under: UPKEEP_STATION_UNDER,
    port: UPKEEP_PORT,
    stop: 20.0,
    bus_station: UPKEEP_BRT_STATION,
    rider: 0.10,
    rider_stop: 0.05,
    rider_bus: 0.02,
};
pub fn upkeep_rates() -> &'static UpkeepRates {
    &UPKEEP_RATES
}
/// Which of `UpkeepRates`' flat amounts a station pays.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StationRate {
    Station,
    Stop,
    BusStation,
    Cable,
}
/// The economy runs at 100x (T-081; Anita, 2026-10-09): fares and running
/// costs per game day are this many times the real figures, so a line pays back in about a game
/// week. Construction and train prices stay real. The one constant: running costs here, fares in
/// app/src/game/money.ts (which reads it through `TrackApi.money_params`).
pub const ECONOMY: f64 = 100.0;

// ---- buses (T-1464, notes/T-1445.md) ----

/// Per road-km of bus route (stops, shelters, signs), US$M, paid on Construct: a token, so a bus
/// route costs about nothing beside its buses (Anita, T-3856: "basically 0 cost").
pub const BUS_ROUTE_COST_PER_KM: f64 = 0.1;
/// Price of one bus, US$M; buses are a fleet of their own, spares shared between bus lines.
pub const BUS_PRICE: f64 = 0.6;
/// Running cost per bus-km, real US$: two-thirds of real cost, nearer rail's discount (T-1718).
pub const RUN_COST_BUS_KM: f64 = 6.0;
/// Upkeep a day per road-km of constructed route, real US$ (US$3k a game day at `ECONOMY`).
pub const UPKEEP_BUS_KM: f64 = 30.0;
/// T-3907: a BRT line's floor over a plain bus's (`streets::BUS_LANE_KMH`), km/h: Anita, "10km/h faster than bus
/// whatever it is", so it follows the plain floor when that moves.
pub const BRT_LANE_BONUS_KMH: f64 = 10.0;
/// T-3907: switching a bus line to BRT, US$M per road-km of its route: real BRT runs about US$5-20M a km, the low
/// end while the game has no corridors or stations for it.
pub const BRT_COST_PER_KM: f64 = 5.0;
/// T-3907: a BRT route's upkeep a day per road-km in place of `UPKEEP_BUS_KM`, real US$: street tram track's at
/// ground (US$21k a game day at `ECONOMY`), as Anita asked, since bus lanes wear the road faster than rails wear.
pub const UPKEEP_BRT_KM: f64 = UPKEEP_GROUND_KM * STREET_TRAM_UPKEEP;
/// T-3378: a BRT station's price, US$M (Anita 11-21), and upkeep a day, real US$ (US$1k a game day; Anita 12-24).
pub const BRT_STATION_COST: f64 = 2.0;
pub const UPKEEP_BRT_STATION: f64 = 10.0;
/// T-3378: a BRT station's platform, m: room for three buses, a two-section tram stop's.
pub const BRT_STATION_PLATFORM: u16 = 40;
/// T-3378: what a BRT line's stop at a BRT station costs, s, in place of `streets::BUS_STOP_S` (level boarding,
/// fares paid on the platform); it stands no dwell of its own there (Anita 11-21).
pub const BRT_STATION_STOP_S: f64 = 18.0;
/// Street tram track's upkeep over double track's (its `TrackSpec::upkeep`).
pub const STREET_TRAM_UPKEEP: f64 = 0.6;
pub use crate::shared::frame::EARTH_R;
pub use crate::shared::{BUS_CRUSH, PEAK_HOUR_FACTOR, PERIOD_HOURS, PERIOD_ROW};
/// T-5565: an Articulated bus's price, US$M, running cost per bus-km, real US$, and riders at crush (Anita 12-06;
/// `bus::BusSize`).
pub const ART_BUS_PRICE: f64 = 0.9;
pub const ART_RUN_COST_BUS_KM: f64 = 8.0;
pub const ART_BUS_CRUSH: f64 = 120.0;
/// T-8318: a Double decker's (Anita 2027-01; Mexico City's 13 m bus holds 130), and the seconds it stands at a stop
/// beyond a Standard bus. Real ones cost more to run and lose less at stops (research/bus-types.md): at these figures
/// it pays best on busy lines with few stops.
pub const DOUBLE_BUS_PRICE: f64 = 0.9;
pub const DOUBLE_RUN_COST_BUS_KM: f64 = 7.0;
pub const DOUBLE_BUS_CRUSH: f64 = 130.0;
pub const DOUBLE_BUS_STOP_EXTRA_S: f64 = 12.0;

// ---- ferries (T-2193, notes/T-2177.md 3.1, 3.4, 3.5) ----

/// Price of a port, US$M, paid on Construct (a NYC Ferry landing barge).
pub const PORT_COST: f64 = 10.0;
/// Upkeep a day per constructed port, real US$ (US$2k a game day at `ECONOMY`, a fifth of a station's).
pub const UPKEEP_PORT: f64 = 20.0;
/// Price of one Medium boat, US$M (a NYC Ferry 350-seat boat is US$7-9M); each kind of boat
/// (`ferry::Boat`, T-3892) is a fleet of its own, spares shared between ferry lines.
pub const BOAT_PRICE: f64 = 8.0;
/// A Small boat, US$M (a new 250-seat fast ferry is about US$17.5M) and a Large one (T-3892).
pub const SMALL_BOAT_PRICE: f64 = 15.0;
pub const LARGE_BOAT_PRICE: f64 = 50.0;

pub fn level_mult(level: i8) -> f64 {
    at_level(&LEVEL_MULT, level)
}

// ---- track kinds (T-2921 section 5, T-2925) ----

/// What an edge of track is. The number is what a save stores (edge flags bits 8-10; 0 reads bit 6).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
#[repr(u8)]
pub enum TrackKind {
    #[default]
    Regular = 0,
    HighSpeed = 1,
    StreetTram = 2,
    Tram = 3,
    /// T-3378 stage 4: an off-road busway, for buses only.
    Busway = 4,
    Monorail = 5,
    RubberTyred = 6,
    Cable = 7,
    Maglev = 8,
}

pub const TRACK_KINDS: usize = 9;

/// T-3378: what a busway's price per level is over off-road tram track's (Anita 11-21: US$25M a km at ground, as
/// BRT lanes in town are two thirds of street tram track's).
pub const BUSWAY_COST: f64 = 2.0 / 3.0;
/// T-3378: a busway's smallest curve, m (a bus turns tighter than a tram).
pub const BUSWAY_MIN_RADIUS: f64 = 12.0;
/// T-3378: any bus on a constructed busway runs this, km/h (Anita 11-21).
pub const BUSWAY_KMH: f64 = 60.0;
/// T-3378: a stop on a busway costs this much more than `streets::BUS_STOP_S`, s: the run has no acceleration, and
/// a bus takes about 15 s to reach 60 against 8 s for 35.
pub const BUSWAY_STOP_EXTRA_S: f64 = 7.0;
/// T-3378: a route's pace step lies on a busway when its middle is this near a constructed busway (ground m) and
/// runs within `BUSWAY_MATCH_DEG` of it, either way.
pub const BUSWAY_MATCH_M: f64 = 8.0;
pub const BUSWAY_MATCH_DEG: f64 = 30.0;

pub const MONORAIL_MIN_RADIUS: f64 = 30.0;
pub const MONORAIL_KMH: f64 = 80.0;
pub const MONORAIL_RAMP_FLOOR: f64 = 86.0;
pub const MONORAIL_RAMP_AIM_FLOOR: f64 = 135.0;
const MONORAIL_MULT: [f64; LEVELS] = {
    let mut prices = LEVEL_MULT;
    prices[TABLE_REACH as usize] = 0.6;
    let mut i = TABLE_REACH as usize + 1;
    while i < LEVELS {
        prices[i] = LEVEL_MULT[i] * 0.75;
        i += 1;
    }
    prices
};

/// T-2997: tram track's smallest curve, centre line, m: what a Combino takes (Citadis and Skoda 18); old street
/// networks go down to 11-13 (notes/T-2921.md).
pub const TRAM_MIN_RADIUS: f64 = 15.0;

/// Off-street tram track's cap, km/h.
pub const TRAM_V_CAP_KMH: f64 = 75.0;

/// T-3004: the share of the terrain surcharge tram track pays, street and off-street (Anita, 2026-11-10).
pub const TRAM_TERRAIN: f64 = 0.25;

pub enum StationPrice {
    Rail,
    LevelSteps(f64),
    RailShare { ground: f64, share: f64 },
    Flat(f64),
}

/// Everything that differs between kinds of track. How a train runs is its type's (`TrainSpec`).
pub struct TrackSpec {
    /// Vehicles carried (0 rail, 1 tram, 2 bus, 3 monorail, 4 rubber-tyred metro, 5 cable cars, 6 maglev). A line runs its stops' highest family's (`TrainType::of_line`).
    pub family: u8,
    /// R109 permits joins within a group. Changing groups requires all joined track to change together.
    pub join_group: u8,
    pub lowest_level: Lv,
    pub v_cap_kmh: f64,
    pub min_radius: f64,
    /// What its corners are laid on whatever the target speed, m; None for as wide as that speed asks.
    pub corner_radius: Option<f64>,
    /// Its two tracks are one ring: at a station a train turns back onto the other one (`Network::turn_track`).
    pub ring: bool,
    /// Price multiplier per level, -5 to +5 (`at_level`), in the units of `LEVEL_MULT`.
    pub level_mult: [f64; LEVELS],
    /// What terrain (hills, mountains) and what water add to a level's multiplier are scaled by.
    pub terrain_mult: f64,
    /// Override for `terrain_mult` below ground (`level < 0`); `None` uses `terrain_mult`.
    pub terrain_under: Option<f64>,
    pub water_mult: f64,
    /// What the preview's price multiplier is measured against (`cost::price_scale`).
    pub price_scale: f64,
    /// Upkeep over ground rail's.
    pub upkeep: f64,
    /// Taken off that per route-km of double track, real US$ a day: what the trains pay instead (`TrainSpec::wear_train_km`).
    pub upkeep_cut: f64,
    /// Vehicles drive on sight like road traffic, so they pay no road crossing charges,
    /// give way at flat crossings and turn onto streets when drawing routes.
    pub on_sight: bool,
    pub ramp_floor: f64,
    pub ramp_aim: f64,
    pub section_s: f64,
    pub conflict_s: f64,
    pub platform_margin_s: f64,
    /// Shortest and longest platform, m.
    pub platform: (u16, u16),
    pub station_price: StationPrice,
    pub station_rate: StationRate,
    /// Blueprint quote row codes for `(double, single)` track (`net::costs`).
    pub quote_rows: (u8, u8),
}

/// Tram track's multipliers by level: rail's less 0.4 off the ground (T-2926), on streets 0.1 at ground (T-2927).
const TRAM_MULT: [f64; LEVELS] = [2.4, 2.0, 1.6, 1.2, 0.6, 0.5, 0.6, 1.1, 1.6, 2.1, 2.6];
const STREET_TRAM_MULT: [f64; LEVELS] = [2.4, 2.0, 1.6, 1.2, 0.6, 0.1, 0.6, 1.1, 1.6, 2.1, 2.6];

const fn scaled(m: [f64; LEVELS], k: f64) -> [f64; LEVELS] {
    let mut out = m;
    let mut i = 0;
    while i < LEVELS {
        out[i] = m[i] * k;
        i += 1;
    }
    out
}

const REGULAR: TrackSpec = TrackSpec {
    family: 0,
    join_group: 0,
    lowest_level: Lv::MIN,
    v_cap_kmh: 160.0,
    min_radius: MIN_RADIUS,
    corner_radius: None,
    ring: false,
    level_mult: LEVEL_MULT,
    terrain_mult: 1.0,
    terrain_under: None,
    water_mult: 1.0,
    price_scale: 1.0,
    upkeep: 1.0,
    upkeep_cut: 200.0,
    on_sight: false,
    ramp_floor: RAMP_FLOOR,
    ramp_aim: RAMP_AIM_FLOOR,
    section_s: SECTION_BASE_S,
    conflict_s: CONFLICT_S,
    platform_margin_s: PLATFORM_MARGIN_S,
    platform: (PLATFORM_MIN, PLATFORM_MAX),
    station_price: StationPrice::Rail,
    station_rate: StationRate::Station,
    quote_rows: (2, 1),
};

const HIGH_SPEED_TRACK: TrackSpec = TrackSpec {
    family: 0,
    join_group: 0,
    lowest_level: Lv::MIN,
    v_cap_kmh: 320.0,
    min_radius: HSR_MIN_RADIUS,
    corner_radius: None,
    ring: false,
    level_mult: scaled(LEVEL_MULT, HSR_COST),
    terrain_mult: HSR_COST,
    terrain_under: None,
    water_mult: HSR_COST,
    price_scale: HSR_COST,
    upkeep: HSR_COST,
    upkeep_cut: 200.0,
    on_sight: false,
    ramp_floor: RAMP_FLOOR,
    ramp_aim: RAMP_AIM_FLOOR,
    section_s: SECTION_BASE_S,
    conflict_s: CONFLICT_S,
    platform_margin_s: PLATFORM_MARGIN_S,
    platform: (PLATFORM_MIN, PLATFORM_MAX),
    station_price: StationPrice::Rail,
    station_rate: StationRate::Station,
    quote_rows: (HSR_ROW, HSR_ROW + SINGLE_ROW_OFFSET),
};

const STREET_TRAM_TRACK: TrackSpec = TrackSpec {
    family: 1,
    join_group: 0,
    lowest_level: Lv::MIN,
    v_cap_kmh: 60.0,
    min_radius: TRAM_MIN_RADIUS,
    corner_radius: None,
    ring: false,
    level_mult: STREET_TRAM_MULT,
    // T-2928: half the water street tram track pays (Anita, 2026-11-09)
    terrain_mult: TRAM_TERRAIN,
    terrain_under: None,
    water_mult: 0.5,
    price_scale: 1.0,
    upkeep: STREET_TRAM_UPKEEP,
    upkeep_cut: 100.0,
    on_sight: true,
    ramp_floor: TRAM_RAMP_FLOOR,
    ramp_aim: TRAM_RAMP_AIM_FLOOR,
    section_s: 60.0,
    conflict_s: 45.0,
    platform_margin_s: 60.0,
    platform: (20, 80),
    station_price: StationPrice::RailShare { ground: TRAM_STOP_COST, share: TRAM_STOP_SHARE },
    station_rate: StationRate::Stop,
    quote_rows: (STREET_TRAM_ROW, STREET_TRAM_ROW + SINGLE_ROW_OFFSET),
};

const TRAM_TRACK: TrackSpec = TrackSpec {
    family: 1,
    join_group: 0,
    lowest_level: Lv::MIN,
    v_cap_kmh: TRAM_V_CAP_KMH,
    min_radius: TRAM_MIN_RADIUS,
    corner_radius: None,
    ring: false,
    level_mult: TRAM_MULT,
    terrain_mult: TRAM_TERRAIN,
    terrain_under: None,
    water_mult: 1.0,
    price_scale: 1.0,
    upkeep: 1.0,
    upkeep_cut: 100.0,
    on_sight: true,
    ramp_floor: TRAM_RAMP_FLOOR,
    ramp_aim: TRAM_RAMP_AIM_FLOOR,
    section_s: 60.0,
    conflict_s: 45.0,
    platform_margin_s: 60.0,
    platform: (20, 80),
    station_price: StationPrice::RailShare { ground: TRAM_STOP_COST, share: TRAM_STOP_SHARE },
    station_rate: StationRate::Stop,
    quote_rows: (TRAM_ROW, TRAM_ROW + SINGLE_ROW_OFFSET),
};

// Busway stops use BRT stations even though the track geometry comes from tram track.
const BUSWAY_TRACK: TrackSpec = TrackSpec {
    family: 2,
    join_group: 1,
    lowest_level: Lv::MIN,
    v_cap_kmh: BUSWAY_KMH,
    min_radius: BUSWAY_MIN_RADIUS,
    corner_radius: None,
    ring: false,
    level_mult: scaled(TRAM_MULT, BUSWAY_COST),
    terrain_mult: TRAM_TERRAIN,
    terrain_under: None,
    water_mult: 1.0,
    price_scale: 1.0,
    upkeep: 1.0,
    upkeep_cut: 0.0,
    on_sight: true,
    ramp_floor: TRAM_RAMP_FLOOR,
    ramp_aim: TRAM_RAMP_AIM_FLOOR,
    section_s: 60.0,
    conflict_s: 45.0,
    platform_margin_s: 60.0,
    platform: (BRT_STATION_PLATFORM, BRT_STATION_PLATFORM),
    station_price: StationPrice::LevelSteps(2.0),
    station_rate: StationRate::BusStation,
    quote_rows: (BUSWAY_ROW, BUSWAY_ROW),
};

const MONORAIL_TRACK: TrackSpec = TrackSpec {
    family: 3,
    join_group: 2,
    v_cap_kmh: MONORAIL_KMH,
    min_radius: MONORAIL_MIN_RADIUS,
    level_mult: MONORAIL_MULT,
    terrain_mult: 0.5,
    terrain_under: Some(1.0),
    ramp_floor: MONORAIL_RAMP_FLOOR,
    ramp_aim: MONORAIL_RAMP_AIM_FLOOR,
    conflict_s: 150.0,
    platform: (40, 120),
    quote_rows: (MONORAIL_ROW, MONORAIL_ROW + SINGLE_ROW_OFFSET),
    ..REGULAR
};

/// Prices, terrain, curves and stations are train track's. The ramp floor is Anita's (10% at a 6 m level); the aim (100 m,
/// 80 km/h, so ramps the tools lay keep top speed) and the platforms are guesses, as are the rubber-tyred train's top
/// speed, acceleration, stand, riders and longest train.
const RUBBER_TRACK: TrackSpec = TrackSpec {
    family: 4,
    join_group: 3,
    v_cap_kmh: 80.0,
    ramp_floor: 60.0,
    ramp_aim: 100.0,
    platform: (40, 200),
    quote_rows: (RUBBER_ROW, RUBBER_ROW + SINGLE_ROW_OFFSET),
    ..REGULAR
};

/// A cable's price a km at any height, US$M, towers included.
pub const CABLE_COST_KM: f64 = 10.0;
/// A cable car station's price, US$M, at any height, over water too.
pub const CABLE_STATION_COST: f64 = 10.0;

/// One price anywhere: only its towers touch the ground. It runs straight and turns at a tower or a station's end, on a corner
/// that leaves its inner track 1 m; the smallest curve is half a metre under that, as places are kept to the millimetre. The
/// ramps are a guess (27 m a level keeps full speed).
const CABLE_TRACK: TrackSpec = TrackSpec {
    family: 5,
    join_group: 4,
    lowest_level: Lv::of(1),
    v_cap_kmh: 21.6,
    min_radius: 2.5,
    corner_radius: Some(3.0),
    ring: true,
    station_price: StationPrice::Flat(CABLE_STATION_COST),
    station_rate: StationRate::Cable,
    upkeep: 0.2,
    level_mult: [CABLE_COST_KM / BASE_COST_PER_KM; LEVELS],
    terrain_mult: 0.0,
    water_mult: 0.0,
    upkeep_cut: 0.0,
    ramp_floor: 20.0,
    ramp_aim: 27.0,
    platform: (20, 20),
    quote_rows: (CABLE_ROW, CABLE_ROW + SINGLE_ROW_OFFSET),
    ..REGULAR
};

// Apart from 600 km/h the figures are guesses. Below ground the price is three times high speed's.
const MAGLEV_TRACK: TrackSpec = TrackSpec {
    family: 6,
    join_group: 5,
    v_cap_kmh: 600.0,
    min_radius: 100.0,
    level_mult: {
        let mut m = scaled(LEVEL_MULT, 4.5);
        let mut i = 6;
        while i < LEVELS {
            m[i] = 2.667 + (i - 6) as f64 * 0.5;
            i += 1;
        }
        m
    },
    terrain_mult: 4.5,
    water_mult: 4.5,
    price_scale: 4.5,
    upkeep: 3.0,
    platform: (40, 320),
    quote_rows: (MAGLEV_ROW, MAGLEV_ROW + 1),
    ..REGULAR
};

pub static TRACK_SPECS: [TrackSpec; TRACK_KINDS] = [
    REGULAR, HIGH_SPEED_TRACK, STREET_TRAM_TRACK, TRAM_TRACK, BUSWAY_TRACK, MONORAIL_TRACK, RUBBER_TRACK, CABLE_TRACK, MAGLEV_TRACK,
];

impl TrackSpec {
    pub fn terrain_at(&self, level: i8) -> f64 {
        if level < 0 { self.terrain_under.unwrap_or(self.terrain_mult) } else { self.terrain_mult }
    }
}

impl TrackKind {
    pub const ALL: [TrackKind; TRACK_KINDS] = [TrackKind::Regular, TrackKind::HighSpeed, TrackKind::StreetTram, TrackKind::Tram, TrackKind::Busway, TrackKind::Monorail, TrackKind::RubberTyred, TrackKind::Cable, TrackKind::Maglev];

    pub fn spec(self) -> &'static TrackSpec {
        &TRACK_SPECS[self as usize]
    }

    pub fn from_u8(n: u8) -> Option<TrackKind> {
        Self::ALL.get(n as usize).copied()
    }

    /// Top speed of the track, m/s.
    pub fn v_cap(self) -> f64 {
        self.spec().v_cap_kmh / 3.6
    }

    /// The kind a crossover between track of this kind and `other` is laid as.
    pub fn slower(self, other: TrackKind) -> TrackKind {
        if self.v_cap() <= other.v_cap() { self } else { other }
    }

    /// Top speed of this kind of track along an alignment with height breakpoints `vert`, m/s: street
    /// tram track keeps its 60 km/h only at grade; raised or sunk it is priced as tram track and
    /// takes tram track's cap (T-4438, Anita 2026-11-27).
    pub fn v_cap_on(self, vert: &[[f64; 2]]) -> f64 {
        if self == TrackKind::StreetTram && super::roads::off_ground(vert) { TrackKind::Tram.v_cap() } else { self.v_cap() }
    }

    pub fn is_hsr(self) -> bool {
        self == TrackKind::HighSpeed
    }

    /// Whether it and `other` may cross on one level: a ring's cabins wait for nothing, so nothing crosses one (R116).
    pub fn crosses_flat(self, other: TrackKind) -> bool {
        !self.spec().ring && !other.spec().ring
    }

    /// T-3378: a busway (family 2), for buses only.
    pub fn is_busway(self) -> bool {
        self.spec().family == 2
    }

    /// Tram track, street or off-street (family 1).
    pub fn is_tram(self) -> bool {
        self.spec().family == 1
    }

    /// The kind a high-speed flag stands for.
    pub fn from_hsr(hsr: bool) -> TrackKind {
        if hsr { TrackKind::HighSpeed } else { TrackKind::Regular }
    }

    pub fn of_real_line(kind: &str, hsr: bool) -> Result<(TrackKind, TrainType), String> {
        Ok(match kind {
            "commuter" if hsr => (Self::HighSpeed, TrainType::HighSpeed),
            // Light rail covers both suburban trains and tram-like lines.
            "commuter" | "light_rail" => (Self::Regular, TrainType::Train),
            "metro" => (Self::Regular, TrainType::Metro),
            "tram" => (Self::Tram, TrainType::Tram),
            "monorail" => (Self::Monorail, TrainType::Monorail),
            "maglev" => (Self::Maglev, TrainType::Maglev),
            _ => return Err(format!("unknown kind of line {kind:?}")),
        })
    }

    /// The radius corners of this kind are laid on where the target speed's is `aim`, m; the caller keeps it over the smallest.
    pub fn lay_radius(self, aim: f64) -> f64 {
        self.spec().corner_radius.unwrap_or(aim)
    }

    /// `(min_radius, design_radius)` in metres for tracing real-network track of this kind.
    pub fn trace_radii(self) -> (f64, f64) {
        match self {
            TrackKind::Tram | TrackKind::StreetTram => (self.spec().min_radius, design_radius(TRAM_V_CAP_KMH)),
            TrackKind::HighSpeed => (TRACE_MIN_RADIUS, design_radius(320.0)),
            _ => (TRACE_MIN_RADIUS, R_CAP),
        }
    }
}

// ---- train types (T-7691, docs/track-and-service.md "Trains and lines") ----

/// What a line runs, but for a bus line. The number is an index into `TRAIN_TYPES` and is never saved.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum TrainType {
    #[default]
    Train,
    HighSpeed,
    Tram,
    Monorail,
    Metro,
    Intercity,
    SmallBoat,
    MediumBoat,
    LargeBoat,
    RubberTyred,
    Cabin,
    Maglev,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    pub accel: f64,
    pub brake: f64,
    pub pull: [f64; 3],
}

impl Default for Motion {
    fn default() -> Self {
        TrainType::Train.spec().motion()
    }
}

impl TrainSpec {
    pub fn max_tph(&self) -> Option<f64> {
        match self.min_gap_s { 0 => None, gap => Some(3600.0 / gap as f64) }
    }

    pub fn motion(&self) -> Motion {
        Motion { accel: self.accel, brake: self.brake, pull: self.pull }
    }
}

/// How a type of train or boat runs.
pub struct TrainSpec {
    /// Its own top speed; slower track holds it to the track's cap (`TrackSpec::v_cap_kmh`), a boat's route to its
    /// own speeds (`ferry::Boat::v`).
    pub top_kmh: f64,
    /// Acceleration from a stand, m/s².
    pub accel: f64,
    /// Service braking, m/s².
    pub brake: f64,
    /// The share of `accel` left in each speed band: to `ACCEL_SWITCH_V`, to `ACCEL_TOP_V`, above.
    pub pull: [f64; 3],
    /// What it stands at a stop, and where it turns back (`Network::stands`), s.
    pub dwell_s: f32,
    pub turnaround_s: f32,
    /// It takes a place on its track, so others wait for it. A boat and a cabin wait for nothing.
    pub holds_track: bool,
    /// The shortest gap between two of a line, s; 0 for one the track alone limits.
    pub min_gap_s: u32,
    /// Share of an ordinary car's capacity. Applied before a line's cars are sent to the trip model.
    pub riders_scale: f64,
    /// The longest train, cars of `CAR_LEN`.
    pub max_cars: u8,
    /// The cars a new line starts with; None: as many as the player set last.
    pub new_cars: Option<u8>,
    /// Running cost per train-km, US$, and per car-km on top: the crew and the trains. Track and
    /// stations pay their own upkeep (`UPKEEP_*`, T-867), so a 9-car train costs 26.5 a train-km and a
    /// 4-car one 14. Under real figures so fares can cover it at 100x (research/running-costs.md).
    pub run_train_km: f64,
    pub run_car_km: f64,
    /// The share of that running cost that is the same in every country; the rest follows the country's income.
    pub run_fixed: f64,
    /// What it pays towards the track's upkeep per train-km, real US$, worked out by the app from the line's running cost
    /// (`wearShare`, app/src/game/runningCost.ts).
    pub wear_train_km: f64,
    /// The fleet its cars are bought into (`FLEET_ROWS`, which has their price).
    pub fleet: usize,
}

// tools/wiki_build.py reads these rows: one field a line, none from another row
const TRAIN: TrainSpec = TrainSpec {
    top_kmh: 140.0,
    accel: 1.0,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: DEFAULT_DWELL_S,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 0.9375,
    max_cars: 20,
    new_cars: None,
    run_train_km: 4.0,
    run_car_km: 2.5,
    run_fixed: 0.0,
    wear_train_km: 0.5,
    fleet: 0,
};
const HIGH_SPEED: TrainSpec = TrainSpec {
    top_kmh: 320.0,
    accel: 0.8,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: 60.0,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 0.875,
    max_cars: 20,
    new_cars: None,
    run_train_km: 5.0,
    run_car_km: 3.5,
    run_fixed: 0.0,
    wear_train_km: 0.5,
    fleet: 1,
};
const TRAM: TrainSpec = TrainSpec {
    top_kmh: 75.0,
    accel: 1.0,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: DEFAULT_DWELL_S,
    turnaround_s: 120.0,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 0.75,
    max_cars: 4,
    new_cars: Some(2),
    run_train_km: 4.0,
    run_car_km: 2.5,
    run_fixed: 0.0,
    wear_train_km: 0.25,
    fleet: 4,
};
const MONORAIL: TrainSpec = TrainSpec {
    top_kmh: 80.0,
    accel: 1.0,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: DEFAULT_DWELL_S,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 0.8125,
    max_cars: 6,
    new_cars: None,
    run_train_km: 2.0,
    run_car_km: 2.5,
    run_fixed: 0.0,
    wear_train_km: 0.5,
    fleet: 8,
};
const METRO: TrainSpec = TrainSpec {
    top_kmh: 100.0,
    accel: 1.2,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: 25.0,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 1.0,
    max_cars: 12,
    new_cars: None,
    run_train_km: 4.0,
    run_car_km: 3.0,
    run_fixed: 0.0,
    wear_train_km: 0.5,
    fleet: 0,
};
const INTERCITY: TrainSpec = TrainSpec {
    top_kmh: 160.0,
    accel: 0.9,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: 60.0,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 0.875,
    max_cars: 20,
    new_cars: None,
    run_train_km: 4.0,
    run_car_km: 2.5,
    run_fixed: 0.0,
    wear_train_km: 0.5,
    fleet: 0,
};
const RUBBER_TYRED: TrainSpec = TrainSpec {
    top_kmh: 80.0,
    accel: 1.4,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: 25.0,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 1.0,
    max_cars: 10,
    new_cars: None,
    run_train_km: 4.0,
    run_car_km: 4.0,
    run_fixed: 0.0,
    wear_train_km: 0.5,
    fleet: 9,
};
// The rope pulls the same at any speed (a guess). 12 s apart is the closest the cabins of a real gondola run.
const CABIN: TrainSpec = TrainSpec {
    top_kmh: 21.6,
    accel: 1.0,
    brake: 1.0,
    pull: [1.0, 1.0, 1.0],
    dwell_s: 30.0,
    turnaround_s: 60.0,
    holds_track: false,
    min_gap_s: 12,
    riders_scale: 10.0 / 240.0,
    max_cars: 1,
    new_cars: None,
    run_train_km: 0.3,
    run_car_km: 0.0,
    run_fixed: 0.0,
    wear_train_km: 0.0,
    fleet: 10,
};
// Boats (T-3892), each one car. Running costs are notes/T-3892.md 2's 40, 40 and 100 cut by a quarter (Anita 2026-11-20,
// "for fun over realism").
const SMALL_BOAT: TrainSpec = TrainSpec {
    top_kmh: 65.0,
    accel: 0.25,
    brake: 0.25,
    pull: [1.0, 1.0, 1.0],
    dwell_s: 60.0,
    turnaround_s: 300.0,
    holds_track: false,
    min_gap_s: 0,
    riders_scale: 1.0,
    max_cars: 1,
    new_cars: None,
    run_train_km: 30.0,
    run_car_km: 0.0,
    run_fixed: 0.0,
    wear_train_km: 0.0,
    fleet: 5,
};
const MEDIUM_BOAT: TrainSpec = TrainSpec {
    top_kmh: 45.0,
    accel: 0.2,
    brake: 0.2,
    pull: [1.0, 1.0, 1.0],
    dwell_s: 60.0,
    turnaround_s: 300.0,
    holds_track: false,
    min_gap_s: 0,
    riders_scale: 2.0,
    max_cars: 1,
    new_cars: None,
    run_train_km: 30.0,
    run_car_km: 0.0,
    run_fixed: 0.0,
    wear_train_km: 0.0,
    fleet: 3,
};
const LARGE_BOAT: TrainSpec = TrainSpec {
    top_kmh: 45.0,
    accel: 0.15,
    brake: 0.15,
    pull: [1.0, 1.0, 1.0],
    dwell_s: 300.0,
    turnaround_s: 1200.0,
    holds_track: false,
    min_gap_s: 0,
    riders_scale: 8.0,
    max_cars: 1,
    new_cars: None,
    run_train_km: 75.0,
    run_car_km: 0.0,
    run_fixed: 0.0,
    wear_train_km: 0.0,
    fleet: 6,
};

/// Every type of train and boat, in `TrainType`'s order.
// Apart from speed and dwell these are guesses.
const MAGLEV: TrainSpec = TrainSpec {
    top_kmh: 600.0,
    accel: 1.4,
    brake: BRAKE,
    pull: TRAIN_PULL,
    dwell_s: 90.0,
    turnaround_s: DEFAULT_TURNAROUND_S,
    holds_track: true,
    min_gap_s: 0,
    riders_scale: 0.625,
    max_cars: 16,
    new_cars: None,
    run_train_km: 10.0,
    run_car_km: 5.0,
    run_fixed: 0.5,
    wear_train_km: 0.1,
    fleet: 11,
};

/// Cars on each train of a new line, where its type has no `new_cars` and the player hasn't picked another number. T-2271:
/// few, as Anita has players add cars where trains are crowded.
pub const NEW_LINE_CARS: u8 = 5;

pub static TRAIN_TYPES: [TrainSpec; 12] = [TRAIN, HIGH_SPEED, TRAM, MONORAIL, METRO, INTERCITY, SMALL_BOAT, MEDIUM_BOAT, LARGE_BOAT, RUBBER_TYRED, CABIN, MAGLEV];
impl TrainType {
    pub const ALL: [TrainType; 12] = [
        TrainType::Train, TrainType::HighSpeed, TrainType::Tram, TrainType::Monorail, TrainType::Metro, TrainType::Intercity,
        TrainType::SmallBoat, TrainType::MediumBoat, TrainType::LargeBoat, TrainType::RubberTyred, TrainType::Cabin, TrainType::Maglev,
    ];
    /// The types a player may pick for a line of train stations (`LineData::pick`).
    pub const PICKS: [TrainType; 4] = [TrainType::Train, TrainType::Metro, TrainType::Intercity, TrainType::HighSpeed];

    /// The type a new rail line of `pick` runs, from its stops' family (`TrackSpec::family`): the player's pick counts at train stations alone.
    /// No train line stops on a busway (family 2).
    pub fn of_line(family: u8, pick: TrainType) -> TrainType {
        match family {
            1 => TrainType::Tram,
            3 => TrainType::Monorail,
            4 => TrainType::RubberTyred,
            5 => TrainType::Cabin,
            6 => TrainType::Maglev,
            _ => pick,
        }
    }

    /// Whether the player picks it for a line; the others come from the line's stops.
    pub fn is_picked(self) -> bool {
        Self::PICKS.contains(&self)
    }

    /// Whether it stops on track of `family`: trams also stop at train stations.
    pub fn stops_on(self, family: u8) -> bool {
        let own = if self.is_picked() { TrainType::Train } else { self };
        Self::of_line(family, TrainType::Train) == own || self == TrainType::Tram && family == 0
    }

    pub fn spec(self) -> &'static TrainSpec {
        &TRAIN_TYPES[self as usize]
    }

    /// What it stands at a stop, and where it turns back, s.
    pub fn stands(self) -> (f32, f32) {
        (self.spec().dwell_s, self.spec().turnaround_s)
    }

    /// `raw_cars` within the longest train of this type.
    pub fn line_cars(self, raw_cars: u64) -> u8 {
        raw_cars.clamp(1, self.spec().max_cars as u64) as u8
    }
}

// ---- capacity (SPEC 6.2) ----

/// With `v / SIGNAL_BRAKE`, the most trains an hour a track takes (T-517: published maxima).
pub const SECTION_BASE_S: f64 = 70.0;
/// Signalling braking rate behind the block length term `v / 0.6`.
pub const SIGNAL_BRAKE: f64 = 0.6;
pub const SINGLE_TRACK_MARGIN_S: f64 = 120.0;
pub const PLATFORM_MARGIN_S: f64 = 60.0;
pub const PASSING_S: f64 = 40.0;
pub const TERMINUS_MARGIN_S: f64 = 60.0;
/// Extra time per turn standing on another line's platform track, s: a 150 m train plus a 60 m crossover at ~30 km/h
/// clears the other track's fouling points in ~25 s.
pub const CROSS_TURN_S: f64 = 25.0;
pub const CONFLICT_S: f64 = 120.0;
/// The least a train stands at its last stop when its own timetable ran longer than the slot's (s): it takes its next
/// departure as the slot's train would where this allows.
pub const TURN_MIN_S: f64 = 60.0;
/// T-5415: what an unbuilt crossover costs the full-cycle search on top of its running time, once however often the
/// cycle crosses it (s): an existing turnback wins every tie, and every near-tie inside this.
pub const XO_TIE_S: f64 = 20.0;
/// `XO_TIE_S` for a crossover in the middle of a run, where trains don't turn.
pub const MID_XO_S: f64 = XO_TIE_S;
/// The most labels one route search holds, so that it can't use up the browser's 4 GB: about 640 MB of
/// them. Converting an old save can come to it. A search that gets here answers "no way".
pub const CYCLE_SETTLE_MAX: usize = 3_600_000;
/// The most states the search for the joint that stops a line looks at: with the Issues list open, every broken line asks
/// again after each edit. A search that gets here names no joint.
pub const OPPOSED_JOINT_MAX: usize = 100_000;
/// The most places a stop click tries to build in, since each costs a whole pick and commit.
pub const STOP_PLACES_MAX: usize = 8;
/// How far short of a bare track end a reversing train's tail stops, m (T-797 B3).
pub const BARE_END_CLEAR_M: f64 = 20.0;
pub const KINGMAN_C0: f64 = 0.2;
pub const RHO_KNEE: f64 = 0.9;
pub const OVERLOAD_WINDOW_S: f64 = 3600.0;
/// A resource at this utilisation counts as full: count schedules are cut to fit (T-517).
pub const FULL_RHO: f64 = 0.9999;
/// T-4178: a turn partway this full, the map's "near full" orange, limits its line when it is the line's
/// tightest spot by `TURN_LIMIT_MARGIN_TPH` trains an hour (`Capacity::turn_limits`).
pub const TURN_LIMIT_RHO: f64 = 0.9;
pub const TURN_LIMIT_MARGIN_TPH: f64 = 0.1;
/// Delays are rounded to whole seconds; under this they are dropped.
pub const HOLD_MIN_S: f64 = 2.0;
/// A hold point closer than this to the previous stop becomes extra dwell there.
pub const HOLD_NEAR_STOP_M: f64 = 50.0;
/// Length of the slow approach for a short hold, m.
pub const CRAWL_ZONE_M: f64 = 300.0;
/// The train stops this far before a conflict point (plus half its length).
pub const HOLD_MARGIN_M: f64 = 20.0;
/// T-1924: a slower line on shared track counts for a faster one's following loss only when it
/// takes at least this much longer over the stretch, s.
pub const FOLLOW_MIN_S: f64 = 1.0;
/// T-2018: the slowest a following loss lowers a stretch's speed to, m/s; a loss too big for it
/// waits at the stop before the stretch.
pub const FOLLOW_CRAWL_MIN_V: f64 = 0.5;

// ---- service (SPEC 6.3, 6.5) ----

/// A station-to-station time moving this much or more wakes the city's demand.
pub const DEMAND_TIME_EPS_S: f64 = 5.0;
/// A rate an edit's settle moves on another line by this much or more (trains an hour) wakes demand
/// for that line (T-1805: a train every 100 hours changes no wait anyone could see).
pub const DEMAND_TPH_EPS: f32 = 0.01;
/// The rows a line sets its trains in (high, medium and low demand): what the player sets, a save
/// keeps and the app reads (`LineData::trains`, `auto`, `tph`, `Weekend`), as a row index.
pub const ROWS: usize = 3;
/// T-3542: service slots, one per demand period (`PERIOD_HOURS`, slot = period): what the track
/// side keeps per period (rates, capacity, holds, profiles, round trips, pacing, departures). Slots
/// that every line runs alike share one (`Network::period_slot`): only those are worked out and
/// read, so a game of 3-row lines costs what three levels did. The app's copy is
/// app/src/map/profiles.ts `SLOTS` (a trip's profile is `(line * 2 + run) * SLOTS + slot`).
pub const SLOTS: usize = 5;
/// The slot that serves each period when every line sets three rows: its row's first period's.
pub const PERIOD_SLOT_3: [usize; 5] = if SLOTS == 5 { [0, 0, 0, 3, 4] } else { [0, 0, 0, 1, 2] };
/// The slot each row is kept in (its first period's), for a line of three rows.
pub const ROW_SLOT: [usize; ROWS] = [PERIOD_SLOT_3[0], PERIOD_SLOT_3[3], PERIOD_SLOT_3[4]];
/// The slots of the three rows: high, medium and low demand, as indices into a per-slot array.
pub const HIGH: usize = ROW_SLOT[0];
pub const MEDIUM: usize = ROW_SLOT[1];
pub const LOW: usize = ROW_SLOT[2];
/// The row that sets each slot's trains on a line of three rows.
pub const SLOT_ROW: [usize; SLOTS] = {
    let mut a = [0; SLOTS];
    let mut s = 0;
    while s < SLOTS {
        a[s] = if SLOTS == 5 { PERIOD_ROW[s] } else { s };
        s += 1;
    }
    a
};
/// A row array of a line of three rows in its slots (`PERIOD_SLOT_3`), `none` in the slots no
/// period uses (`Network::rows_in`).
pub fn rows_to_slots<T: Copy>(r: [T; ROWS], none: T) -> [T; SLOTS] {
    std::array::from_fn(|s| if PERIOD_SLOT_3.contains(&s) { r[SLOT_ROW[s]] } else { none })
}
/// A slot array read back per row (each row from its slot, `ROW_SLOT`).
pub fn slots_to_rows<T: Copy>(s: [T; SLOTS]) -> [T; ROWS] {
    ROW_SLOT.map(|k| s[k])
}
const _: () = assert!(SLOTS == 5, "4 and 5 rows (T-3542) need a slot per period");
/// T-3542: a line sets its trains in 3, 4 or 5 rows (`Network::rows`). A row's value is kept in one
/// of five places: 0-2 the three rows' arrays (`LineData::tph`, `trains`, `auto`, `Weekend`: high,
/// medium and low demand on a line of three rows; rush or morning, evening, night on one of four
/// or five), 3 and 4 the midday and afternoon rows (`Extra`).
pub const ROWS_MIN: usize = 3;
pub const ROWS_MAX: usize = 5;
/// The place each period reads, for a line of `n` rows (index `n - ROWS_MIN`): four rows split
/// midday out of high demand (rush is the morning and afternoon peaks), five the afternoon too.
pub const PERIOD_PLACE: [[usize; 5]; 3] = [[0, 0, 0, 1, 2], [0, 3, 0, 1, 2], [0, 3, 4, 1, 2]];
/// The slot serving each period when the finest line sets `n` rows: each period joins its row's
/// earliest. The choices nest (each splits a row of the one before), so this is the game's
/// `Network::period_slot` and every line's rows are whole slots.
pub const PERIOD_SLOT_N: [[usize; 5]; 3] = [[0, 0, 0, 3, 4], [0, 1, 0, 3, 4], [0, 1, 2, 3, 4]];
/// A line's rows in the day's order, as places.
pub const ROW_PLACES: [&[usize]; 3] = [&[0, 1, 2], &[0, 3, 1, 2], &[0, 3, 4, 1, 2]];
/// T-3542: the hours a line's day splits at (the cuts), local whole hours: where its morning (rush,
/// high), midday, afternoon, evening and night stretches start, in that order (`PERIOD_HOURS`'s).
/// Stretch `i` runs from `cuts[i]` to `cuts[i + 1]` (the night to the next morning's, 24 h on). Each
/// stretch is at least `STRETCH_MIN_H`, the first starts in 0-23 and the night reaches past
/// midnight only as far as the morning leaves it (`cuts_ok`). Stretch `i`'s row is
/// `PERIOD_PLACE[n][i]`, so a line of three rows only shows cuts 0, 3 and 4 (high, medium, low);
/// the other two stay inside high, at least two hours apart.
pub type Cuts = [u8; 5];
pub const CUTS_DEFAULT: Cuts = [6, 10, 16, 20, 24];
/// The shortest stretch a line's hours may have (Anita, 2026-11-17: shortest row 2 hours).
pub const STRETCH_MIN_H: u8 = 2;
/// Whether `c` is a line's hours: whole hours in order, every stretch at least `STRETCH_MIN_H`.
pub fn cuts_ok(c: Cuts) -> bool {
    c[0] < 24 && (0..5).all(|i| {
        let next = if i == 4 { c[0] as u32 + 24 } else { c[i + 1] as u32 };
        next >= c[i] as u32 + STRETCH_MIN_H as u32
    })
}
/// Stretch `i`'s hours (start, end) by `c`, the end past the start (night's past 24).
pub fn stretch_hours(c: Cuts, i: usize) -> (u32, u32) {
    (c[i] as u32, if i == 4 { c[0] as u32 + 24 } else { c[i + 1] as u32 })
}
/// One piece of a line's local day: hours `a..b` (0-24) inside one demand period `q` and one
/// stretch of the line's own hours, run by place `k` (`params::places`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DayPiece {
    pub a: u8,
    pub b: u8,
    pub q: u8,
    pub k: u8,
}
/// The most pieces a day splits into (five periods cut at five more hours, plus midnight).
pub const PIECES_MAX: usize = 12;
/// A line's local day in pieces (`DayPiece`), from midnight, by its hours `c` and rows `n` (3-5): cut
/// at every period bound and every cut, joined where the period and the place stay the same. At
/// the default hours the five periods (night, morning, midday, afternoon, evening).
pub fn day_pieces(c: Cuts, n: usize) -> ([DayPiece; PIECES_MAX], usize) {
    let mut at: Vec<u8> = vec![0, 24];
    at.extend(PERIOD_HOURS.iter().map(|p| p.0 as u8));
    at.extend(c.iter().map(|&h| h % 24));
    at.sort_unstable();
    at.dedup();
    let period = |h: u8| PERIOD_HOURS.iter().position(|&(a, b)| (h as f64) >= a && (h as f64) < b).unwrap_or(0);
    // the stretch in force at local hour h
    let stretch = |h: u8| (0..5).find(|&i| { let (a, b) = stretch_hours(c, i); let h = h as u32; (a..b).contains(&h) || (a..b).contains(&(h + 24)) }).unwrap_or(0);
    let mut out = [DayPiece::default(); PIECES_MAX];
    let mut m = 0;
    for w in at.windows(2) {
        let (q, k) = (period(w[0]) as u8, PERIOD_PLACE[n - ROWS_MIN][stretch(w[0])] as u8);
        if m > 0 && out[m - 1].q == q && out[m - 1].k == k {
            out[m - 1].b = w[1];
        } else {
            out[m] = DayPiece { a: w[0], b: w[1], q, k };
            m += 1;
        }
    }
    (out, m)
}
/// Half the shortest row of a line's hours `c` with `n` rows, seconds: the most its departures may
/// lead a stretch's start (`service::LEAD_MAX_S` at the default hours, four-hour rows). A row is the
/// stretches next to each other with one place (high's three on a line of three rows).
pub fn shortest_row_h(c: Cuts, n: usize) -> u32 {
    let p = PERIOD_PLACE[n - ROWS_MIN];
    let mut best = 24;
    for i in 0..5 {
        // a row's first stretch: its place differs from the stretch before's
        if p[i] == p[(i + 4) % 5] { continue; }
        let mut h = 0;
        let mut j = i;
        loop {
            let (a, b) = stretch_hours(c, j);
            h += b - a;
            j = (j + 1) % 5;
            if j == i || p[j] != p[i] { break; }
        }
        best = best.min(h);
    }
    best
}
/// Three rows' values and the midday and afternoon ones as the five places.
pub fn places<T: Copy>(m: [T; ROWS], x: [T; 2]) -> [T; 5] {
    [m[0], m[1], m[2], x[0], x[1]]
}
/// The places back as three rows' values and the midday and afternoon ones.
pub fn unplace<T: Copy>(p: [T; 5]) -> ([T; ROWS], [T; 2]) {
    ([p[0], p[1], p[2]], [p[3], p[4]])
}
/// The kinds of day a line sets its trains for (`LineData::weekend`): weekdays (a superholiday's
/// days too) and weekends (Saturday and Sunday or the country's own weekend, and public holidays).
pub const WEEKDAYS: usize = 0;
pub const WEEKEND: usize = 1;
pub const DAY_ROWS: usize = 2;
/// T-3521: the percents a line's weekends may run at (`LineData::weekend`).
pub const WEEKEND_SHARE_MIN: u32 = 10;
pub const WEEKEND_SHARE_MAX: u32 = 200;
/// A local game day's kind of day by the week alone: a weekend day (`day_kind_at` 1 or 2) or a
/// weekday. A line's own calendar (holidays, its country's weekend) overrides it (`service::Cal`).
pub fn row_of_day(day: i64) -> usize {
    match (day - 1).rem_euclid(7) {
        5 | 6 => WEEKEND,
        _ => WEEKDAYS,
    }
}
/// The first local game day at or after `from` whose plain-week kind (`row_of_day`) is `row`.
pub fn first_day_of_row(from: i64, row: usize) -> i64 {
    let mut day = from;
    while row_of_day(day) != row {
        day += 1;
    }
    day
}
/// Kinds of day (T-260, T-262, T-264, T-1373): weekday 0, Saturday 1, Sunday 2, a superholiday's
/// away day 3, going-out day 4 and coming-back day 5. Game day 1, a new game's first, is a Monday,
/// so days 6 and 7 of each week are Saturday and Sunday where a line's country says nothing else
/// (`Boarding::set_holidays`). The main thread's copy is app/src/game/days.ts.
pub const DAY_KINDS: usize = 6;
pub const AWAY: usize = 3;
pub const BACK: usize = 5;
pub fn day_kind_at(t: f64) -> usize {
    let day = (t / 86400.0).floor() as i64;
    match (day - 1).rem_euclid(7) {
        5 => 1,
        6 => 2,
        _ => 0,
    }
}

/// Round to the placement grid (1 mm).
pub fn quant(v: f64) -> f64 {
    (v / QUANT).round() * QUANT
}

/// A radius recovered from curvature can fall just below its original grid line.
pub(super) fn floor_mm(v: f64) -> f64 {
    ((v / QUANT) + 1e-6).floor() * QUANT
}

#[cfg(test)]
mod kind_tests {
    use super::*;

    #[test]
    fn t4484_on_sight_and_ramps_are_row_values() {
        for kind in TrackKind::ALL {
            let s = kind.spec();
            let expected = match kind {
                TrackKind::Regular | TrackKind::HighSpeed | TrackKind::Maglev => (false, 120.0, 160.0),
                TrackKind::StreetTram | TrackKind::Tram | TrackKind::Busway => (true, 75.0, 100.0),
                TrackKind::Monorail => (false, 86.0, 135.0),
                TrackKind::RubberTyred => (false, 60.0, 100.0),
                TrackKind::Cable => (false, 20.0, 27.0),
            };
            assert_eq!((s.on_sight, s.ramp_floor, s.ramp_aim), expected, "{kind:?}");
        }
    }

    #[test]
    fn street_tram_keeps_60_only_at_grade() {
        let st = TrackKind::StreetTram;
        let (flat, up, down, ramp) = ([[0.0, 0.0], [100.0, 0.0]], [[0.0, 7.0], [100.0, 7.0]], [[0.0, -7.0], [100.0, -7.0]], [[0.0, 0.0], [100.0, 7.0]]);
        assert_eq!((st.v_cap_on(&flat) * 3.6).round(), 60.0);
        assert_eq!((st.v_cap_on(&ramp) * 3.6).round(), 60.0);
        assert_eq!((st.v_cap_on(&up) * 3.6).round(), 75.0);
        assert_eq!((st.v_cap_on(&down) * 3.6).round(), 75.0);
        assert_eq!((TrackKind::Regular.v_cap_on(&up) * 3.6).round(), 160.0);
    }

    #[test]
    fn tram_rows_hold_annitas_prices() {
        let (s, t) = (TrackKind::StreetTram.spec(), TrackKind::Tram.spec());
        // the old -3 .. +3 prices, then T-3691: the same 0.4 under rail off the ground at -5, -4, +4 and +5
        assert_eq!(s.level_mult, [2.4, 2.0, 1.6, 1.2, 0.6, 0.1, 0.6, 1.1, 1.6, 2.1, 2.6]);
        assert_eq!(t.level_mult, [2.4, 2.0, 1.6, 1.2, 0.6, 0.5, 0.6, 1.1, 1.6, 2.1, 2.6]);
        assert_eq!((s.upkeep, t.upkeep), (0.6, 1.0));
        assert_eq!((s.v_cap_kmh, t.v_cap_kmh), (60.0, 75.0));
        assert!(s.on_sight && t.on_sight);
        assert!(s.family == 1 && t.family == 1);

        for (name, hsr, track, train) in [
            ("commuter", false, TrackKind::Regular, TrainType::Train),
            ("commuter", true, TrackKind::HighSpeed, TrainType::HighSpeed),
            ("metro", false, TrackKind::Regular, TrainType::Metro),
            ("light_rail", false, TrackKind::Regular, TrainType::Train),
            ("tram", false, TrackKind::Tram, TrainType::Tram),
            ("tram", true, TrackKind::Tram, TrainType::Tram),
            ("monorail", false, TrackKind::Monorail, TrainType::Monorail),
            ("maglev", false, TrackKind::Maglev, TrainType::Maglev),
        ] {
            assert_eq!(TrackKind::of_real_line(name, hsr), Ok((track, train)));
        }
        assert!(TrackKind::of_real_line("funicular", false).unwrap_err().contains("funicular"));

        assert_eq!(TrackKind::Tram.trace_radii(), (15.0, design_radius(TRAM_V_CAP_KMH)));
        assert_eq!(TrackKind::Regular.trace_radii(), (TRACE_MIN_RADIUS, R_CAP));
        assert_eq!(TrackKind::HighSpeed.trace_radii(), (TRACE_MIN_RADIUS, design_radius(320.0)));

        assert_eq!(TrainType::Tram.line_cars(2), 2);
        assert_eq!(TrainType::Tram.line_cars(8), 4);
        assert_eq!(TrainType::Train.line_cars(8), 8);
    }

    #[test]
    fn a_kind_reads_back_from_its_number() {
        for k in TrackKind::ALL {
            assert_eq!(TrackKind::from_u8(k as u8), Some(k));
        }
        assert_eq!(TrackKind::from_u8(TRACK_KINDS as u8), None);
    }

    #[test]
    fn tram_track_prices_by_its_own_table() {
        use super::super::cost::track_cost;
        let flat = [[0.0, 0.0], [1000.0, 0.0]];
        assert!((track_cost(1000.0, &flat, &[], 2, TrackKind::StreetTram) - 7.5).abs() < 1e-9);
        assert!((track_cost(1000.0, &flat, &[], 2, TrackKind::Tram) - 37.5).abs() < 1e-9);
        assert!((track_cost(1000.0, &flat, &[], 2, TrackKind::Regular) - 37.5).abs() < 1e-9);
        // T-3378: a busway, two thirds of off-road tram track: US$25M a km at ground, 30 a level up
        assert!((track_cost(1000.0, &flat, &[], 2, TrackKind::Busway) - 25.0).abs() < 1e-9);
        assert!((at_level(&TrackKind::Busway.spec().level_mult, 1) * BASE_COST_PER_KM - 30.0).abs() < 1e-9);
        assert!(TrackKind::Busway.is_busway() && TrackKind::Busway.spec().upkeep == TrackKind::Tram.spec().upkeep);
        // T-2928: over water street tram track pays half water's 2.5, off-street tram track all of it
        let wet = [[0.0, 1000.0]];
        assert!((track_cost(1000.0, &flat, &wet, 2, TrackKind::StreetTram) - 75.0 * (0.1 + 1.25)).abs() < 1e-9);
        assert!((track_cost(1000.0, &flat, &wet, 2, TrackKind::Tram) - 75.0 * (0.5 + 2.5)).abs() < 1e-9);

        // docs/track-and-service.md "Stations": a stop from -2 to +2, US$M, and a bus station
        use super::super::cost::station_cost_k;
        use TrackKind::*;
        let prices = |kind| [-2, -1, 0, 1, 2].map(|l| station_cost_k(kind, Lv::of(l), 40, 2, false));
        let flat = [-2, -1, 0, 1, 2].map(|l| 2.0 * (STATION_FIXED_200 + at_level(&STATION_LEVEL_200, l)) / (STATION_FIXED_200 + at_level(&STATION_LEVEL_200, 0)));
        assert_eq!(prices(Busway), flat);
        for level in [1, 3, 30] {
            for wet in [false, true] {
                assert_eq!(station_cost_k(Cable, Lv::of(level), 20, 2, wet), 10.0);
            }
        }
        for kind in [StreetTram, Tram] {
            assert!(prices(kind).iter().zip([30.0, 25.0, 4.0, 18.0, 21.0]).all(|(got, want)| (got - want).abs() < 1e-9), "{:?}", prices(kind));
            // part of a level up is part of the way between the two prices; over water it all costs more
            assert!((station_cost_k(kind, Lv::of_levels(0.4), 40, 2, false) - (4.0 + 0.4 * 14.0)).abs() < 1e-9);
            assert!((station_cost_k(kind, Lv::GROUND, 40, 2, true) - 4.0 * WATER_COST).abs() < 1e-9);
        }
    }

    #[test]
    fn t4483_monorail_prices_by_level_and_terrain() {
        use super::super::cost::{track_cost, track_cost_t};
        use TrackKind::{Monorail, Regular};
        let cost = |kind, z| track_cost(1000.0, &[[0.0, z], [1000.0, z]], &[], 2, kind);
        let mtn = |kind, z0, z1| track_cost_t(1000.0, &[[0.0, z0], [1000.0, z1]], &[], &[[0.0, 1000.0, 3.0]], 2, kind);
        for (level, price) in [45.0, 56.25, 84.375, 112.5].into_iter().enumerate() {
            assert!((cost(Monorail, level as f64 * LEVEL_H) - price).abs() < 1e-9);
        }
        for level in 1..=MAX_LEVEL {
            let z = Lv::of(level).m();
            assert!((cost(Monorail, z) - 0.75 * cost(Regular, z)).abs() < 1e-9);
        }
        let hill = |kind| track_cost_t(1000.0, &[[0.0, 0.0], [1000.0, 0.0]], &[], &[[0.0, 1000.0, 1.0]], 2, kind) - cost(kind, 0.0);
        assert!(hill(Regular) > 0.0 && (hill(Monorail) - hill(Regular) / 2.0).abs() < 1e-9);
        for level in [-1, -2, -5] {
            let z = Lv::of(level).m();
            assert!((cost(Monorail, z) - cost(Regular, z)).abs() < 1e-9, "flat level {level}");
            assert!((mtn(Monorail, z, z) - mtn(Regular, z, z)).abs() < 1e-9, "mountains level {level}");
        }
        assert!((track_cost(1000.0, &[[0.0, 0.0], [1000.0, -LEVEL_H]], &[], 2, Monorail) - cost(Regular, -LEVEL_H)).abs() < 1e-9);
        assert!((mtn(Monorail, 0.0, -LEVEL_H) - mtn(Regular, -LEVEL_H, -LEVEL_H)).abs() < 1e-9);
    }

    #[test]
    fn t4483_only_train_tram_and_high_speed_track_join_other_kinds() {
        use super::super::net::Issue;
        use TrackKind::*;
        let check = |pair| line_net(pair, Lv::GROUND).validate(&[0, 1], &[0, 1, 2], &[]);
        for other in [Regular, HighSpeed, StreetTram, Tram, Busway] {
            for pair in [[other, Monorail], [Monorail, other]] {
                let issues = check(pair);
                assert!(matches!(issues.as_slice(), [Issue::JoinsOwnOnly { node: 1, kind: Monorail }]), "{pair:?} {issues:?}");
            }
        }
        assert!(check([Monorail, Monorail]).is_empty());
        for other in [Regular, HighSpeed, StreetTram, Tram, Busway, Monorail] {
            for pair in [[other, RubberTyred], [RubberTyred, other]] {
                assert!(matches!(check(pair).as_slice(), [Issue::JoinsOwnOnly { node: 1, .. }]), "{pair:?}");
            }
        }
        assert!(check([RubberTyred, RubberTyred]).is_empty());
        for other in [Regular, HighSpeed, StreetTram, Tram, Busway, Monorail, RubberTyred] {
            for pair in [[other, Cable], [Cable, other]] {
                let node: Vec<_> = check(pair).into_iter().filter(|i| matches!(i, Issue::JoinsOwnOnly { .. })).collect();
                assert_eq!(node, [Issue::JoinsOwnOnly { node: 1, kind: Cable }], "{pair:?}");
            }
        }
        assert!(line_net([Cable, Cable], Lv::of(1)).validate(&[0, 1], &[0, 1, 2], &[]).is_empty());
        assert!(matches!(check([Busway, Regular]).as_slice(), [Issue::JoinsOwnOnly { node: 1, kind: Busway }]));
        for other in TrackKind::ALL.into_iter().filter(|&k| k != Maglev) {
            for pair in [[other, Maglev], [Maglev, other]] {
                assert!(check(pair).iter().any(|i| matches!(i, Issue::JoinsOwnOnly { node: 1, .. })), "{pair:?}");
            }
        }
        assert!(check([Maglev, Maglev]).is_empty());
        assert!(check([Regular, Tram]).is_empty());
    }

    #[test]
    fn cable_starts_at_one() {
        use super::super::{geom::GeomIssue, net::Issue};
        use TrackKind::{Cable, Monorail, Regular};
        let check = |kind, level| line_net([kind; 2], Lv::of(level)).validate(&[0, 1], &[0, 1, 2], &[]);
        let vertices = |issues: Vec<Issue>| issues.into_iter().filter_map(|i| match i {
            Issue::Geom { edge, issue: GeomIssue::LevelRange(v) } => Some((edge, v)),
            _ => None,
        }).collect::<Vec<_>>();
        // set_node rejects heights outside the global range before edge validation.
        let mut net = line_net([Monorail; 2], Lv::MIN);
        let mut d = net.edge_data(0).unwrap();
        d.pis.push(super::super::geom::Corner::new(250.0, 0.0, 0.0));
        d.ramps.push(super::super::heights::LaidRamp::new(50.0, 250.0, Lv::of(-31)));
        net.set_edge(0, Some(d)).unwrap();
        let bad = vertices(net.validate(&[0], &[], &[]));
        assert_eq!(bad, [(0, 1)]);
        assert_eq!(vertices(check(Cable, 0)), [(0, 0), (1, 0)]);
        assert!(check(Cable, 1).is_empty());
        assert!(check(Monorail, -1).is_empty());
        assert!(check(Monorail, 0).is_empty());
        assert!(check(Monorail, 1).is_empty());
        assert!(check(Regular, -1).is_empty());
    }

    fn line_net(kinds: [TrackKind; 2], level: Lv) -> super::super::net::Network {
        use super::super::net::{EdgeData, Network, NodeData};
        let mut net = Network::new(0.0, 0.0, false);
        for x in [0.0f64, 500.0, 1000.0] {
            let n = net.alloc_node();
            net.set_node(n, Some(NodeData { x, y: 0.0, level, flying: false })).unwrap();
        }
        for (k, kind) in kinds.into_iter().enumerate() {
            let e = net.alloc_edge();
            net.set_edge(e, Some(EdgeData { a: k as u32, b: k as u32 + 1, tracks: crate::track::tracks::Tracks::new(2), pis: vec![], ramps: vec![], built: false, off: false, kind, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default(), shift: Default::default() })).unwrap();
        }
        let t = net.take_touch();
        net.derive(&t);
        net
    }

    /// T-3889: tram track meets regular and high-speed track at a node; the node is rail's.
    #[test]
    fn rail_and_tram_track_meet_at_a_node() {
        for pair in [[TrackKind::Regular, TrackKind::Tram], [TrackKind::StreetTram, TrackKind::HighSpeed], [TrackKind::Regular, TrackKind::HighSpeed], [TrackKind::StreetTram, TrackKind::Tram]] {
            let net = line_net(pair, Lv::GROUND);
            assert!(net.validate(&[0, 1], &[0, 1, 2], &[]).is_empty(), "{pair:?}");
            let rail = pair.iter().find(|k| k.spec().family == 0).copied().unwrap_or(pair[0]);
            assert_eq!(net.node_kind(1), rail, "{pair:?}");
        }
    }
}

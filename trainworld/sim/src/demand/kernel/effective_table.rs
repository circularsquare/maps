//! Writes `app/src/game/effectiveTable.ts`, the demand rules and ride times the Effective time window works its
//! examples out from. The drives' own distances and densities are here, since the drives are worked out here.

use super::*;
use crate::demand::api::{CRUSH_PER_CAR, FARE_MIN_PER_USD, RATED_PER_CAR, SEATS_PER_CAR};
use crate::demand::network::BUS_RIDE_WEIGHT;
use crate::track::params::{TrackKind, TrainType};
use crate::track::{profile, streets};

const TS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../app/src/game/effectiveTable.ts");

/// Residents, commuters living and working, and jobs, per km² of land: in the zones (2 km squares) of Toronto's pack that hold
/// Yonge and Eglinton, King and Bay, and the middle of Mississauga, as `park_parts`, `home_density` and `density` read them.
struct Place {
    residents: f32,
    commuters: f32,
    jobs: f32,
}
const HOME: Place = Place { residents: 14221.0, commuters: 9754.0, jobs: 4865.0 };
const DOWNTOWN: Place = Place { residents: 0.0, commuters: 37971.0, jobs: 32614.0 };
const TOWN: Place = Place { residents: 0.0, commuters: 5540.0, jobs: 2906.0 };

/// The plot's points, evenly spaced on its log axis, and what each half spans in km (miles start and end elsewhere).
const POINTS: usize = 61;
const NEAR_KM: [f64; 2] = [0.4, 25.0];
const FAR_KM: [f64; 2] = [48.0, 2000.0];
/// A line's length over the straight line, and how far apart the lines between cities stop.
const FAR_DETOUR: f64 = 1.067;
const INTERCITY_STOP_KM: f64 = 60.0;
const FAST_STOP_KM: f64 = 250.0;

fn points([from, to]: [f64; 2]) -> impl Iterator<Item = f64> {
    (0..POINTS).map(move |i| from * (to / from).powf(i as f64 / (POINTS - 1) as f64))
}

/// Minutes aboard for `n` stretches in `km` of line, standing at the stops between them.
fn ride_min(kind: TrainType, km: f64, n: f64) -> f64 {
    (n * profile::stop_to_stop_s(kind, km * 1000.0 / n) - f64::from(kind.spec().dwell_s)) / 60.0
}

/// The same for a tram on the street, whose track is slower than the one `stop_to_stop_s` takes.
fn street_tram_min(km: f64, n: f64) -> f64 {
    let s = TrainType::Tram.spec();
    let limit = (s.top_kmh / 3.6).min(TrackKind::StreetTram.v_cap());
    let run = profile::run(&[[0.0, limit]], &[0.0, km * 1000.0 / n], &[], &[0.0; 2], &[], s.motion()).duration;
    (n * run + (n - 1.0) * f64::from(s.dwell_s)) / 60.0
}

/// The crowding curve's loads are this far apart, as shares of the rated load. Both starts (`crowd_start`, `BUS_CROWD_START`)
/// fall on a step, so the curve drawn through the points keeps its corner.
const CROWD_STEP: f32 = 0.05;

/// What a minute aboard counts as at each load up to the most the vehicle holds: `crowd_factors` on one line of `kind`.
fn riding(kind: LineKind, [seats, rated, crush]: [f32; 3]) -> Vec<f64> {
    let p = Params::default();
    let mut net = super::tests::common_test_net(&[&[0, 1]], &[6.0], &[2.0]);
    net.line_kind = vec![kind];
    (net.line_seats[0], net.line_rated, net.line_crush[0]) = (seats, vec![rated], crush);
    let g = build_graph(&net, &p);
    let weight = if kind == LineKind::Bus { BUS_RIDE_WEIGHT } else { 1.0 };
    (0..=(crush / rated / CROWD_STEP).round() as usize).map(|i| {
        let mut loads = Loads::zero(g.n_st, g.rn_line.len());
        let hour = i as f32 * CROWD_STEP * rated * net.line_tph(0, p.period);
        loads.seg[0] = hour * p.period_hours / p.peak_hour_factor;
        f64::from(crowd_factors(&g, &net, &loads, &p).0[0] * weight)
    }).collect()
}

/// Three decimals, so the file doesn't move with a platform's last bits.
fn num(v: f64) -> String {
    ((v * 1000.0).round() / 1000.0).to_string()
}

fn render_ts() -> String {
    use std::fmt::Write;
    let p = Params::default();
    let f = |v: f32| v.to_string();
    let list = |v: &[f64]| v.iter().map(|&x| num(x)).collect::<Vec<_>>().join(", ");
    let drive = |km: f64, to: &Place| f64::from(p.drive_min(km as f32 * 1000.0, p.place_min_per_km(HOME.commuters), p.place_min_per_km(to.commuters)));
    let end = |to: &Place| {
        // a paid space at home is `home_park_f` of one where the trip ends
        let paid = p.home_park_at(to.jobs) / p.home_park_f;
        format!("paidMin: {}, free: {}, homeMin: {}", num(paid.into()), num((1.0 / (1.0 + to.jobs / p.park_free_d)).into()), num(p.home_park_at(HOME.residents).into()))
    };
    let (board, leave) = p.ends_min(LineKind::Train);
    let (cable_board, cable_leave) = p.ends_min(LineKind::Cable);
    // a street tram stop has none either (`build_graph`'s `street_stop`)
    let (stop_board, stop_leave) = p.ends_min(LineKind::Bus);
    // the window names these together in one row
    assert_eq!(p.ends_min(LineKind::Tram), p.ends_min(LineKind::Train));
    assert_eq!(p.ends_min(LineKind::Ferry), p.ends_min(LineKind::Bus));
    let bus_kmh = streets::bus_kmh_at(60.0 / f64::from(p.place_min_per_km(HOME.commuters).local),streets::lane_kmh(false));
    let bands: Vec<f64> = (0..p.n_bands()).map(|b| p.band(b).0.into()).collect();

    let mut out = String::from("// Written by sim/src/demand/kernel/effective_table.rs from the demand rules and the trains' speeds. Update with\n\
        // agent_cargo.py test --demand write_effective_table --ignored (`effective_table_file_is_current` fails while it is stale).\n\n\
        /** What a real minute, or a thing with no minutes of its own, counts as. */\nexport const COUNTS = {\n");
    for (name, v) in [
        ("walk", f(p.w_walk)), ("walkWhole", f(p.walk_trip_w)), ("walkBetween", f(p.w_xfer)), ("bus", f(BUS_RIDE_WEIGHT)), ("drive", f(p.w_drive)),
        ("boarding", f(board)), ("disembarking", f(leave)), ("cableBoarding", f(cable_board)), ("cableDisembarking", f(cable_leave)),
        ("stopBoarding", f(stop_board)), ("stopDisembarking", f(stop_leave)),
        ("changing", f(p.transfer_min)), ("changingInBuilding", f(p.transfer_min * crate::shared::BUILDING_CHANGE)),
        // `island_margin` takes off the whole fixed cost
        ("changingAcrossIsland", f(0.0)),
        ("space", f(p.park_min)),
        ("carUsd", f(p.car_own_usd_trip)), ("carUsdPerKm", f(p.car_own_usd_km)), ("carMinPerUsd", f(FARE_MIN_PER_USD)),
    ] {
        writeln!(out, "  {name}: {v},").unwrap();
    }
    // ferries take the trains' branch of `crowd_factors`, with the same seats a car
    let car = [SEATS_PER_CAR, RATED_PER_CAR, CRUSH_PER_CAR];
    writeln!(out, "}} as const;\n\n/** What a minute riding counts as by load, every `step` of the rated load from 0 to the most the vehicle holds (`max` for a train\n \
        * or bus); `train` is the metro's, tram's and ferry's too. */\nexport const RIDING = {{\n  step: {CROWD_STEP}, max: {},", num((CRUSH_PER_CAR / RATED_PER_CAR).into())).unwrap();
    for (name, kind, room) in [("train", LineKind::Train, car), ("bus", LineKind::Bus, car), ("cable", LineKind::Cable, [10.0; 3])] {
        writeln!(out, "  {name}: [{}],", list(&riding(kind, room))).unwrap();
    }
    writeln!(out, "}} as const;\n\n/** How people choose: `Params`' `beta`, `damp_min`, `ratio_fade_*`, `walk_tier`, `walk_tier_m`, `WALK_REACH_KM`, and\n \
        * `band`'s scale up to each of `bandKm` and past the last; `longBand` between cities, softened past `longSoftMin` (`rel_tmax`) of the car's minutes. */\n\
        export const CHOICE = {{\n  beta: {}, dampMin: {}, fade: [{}, {}], neverWalk: {}, neverWalkKm: {}, walkReachKm: {},\n  bandKm: [{}], bands: [{}], longBand: {}, longSoftMin: {},\n}} as const;\n",
        p.beta, p.damp_min, p.ratio_fade_lo, p.ratio_fade_hi, p.walk_tier, p.walk_tier_m / 1000.0, WALK_REACH_KM,
        REL_EDGES[1..REL_EDGES.len() - 1].iter().map(|k| k.to_string()).collect::<Vec<_>>().join(", "), list(&bands), num(p.band_unsoftened(p.n_bands() - 1).into()), p.rel_tmax).unwrap();
    writeln!(out, "/** Minutes a straight km on foot; a bus's minutes a km and at each stop. */\nexport const WALK_MIN_PER_KM = {};\nexport const BUS_MIN_PER_KM = {};\nexport const BUS_STOP_MIN = {};\n",
        num(p.walk_min(1000.0).into()), num(60.0 / bus_kmh), num(streets::BUS_STOP_S / 60.0)).unwrap();
    writeln!(out, "/** Road km over a straight km in town. */\nexport const ROAD_DETOUR = {};\n", p.road_detour).unwrap();
    out.push_str("/** The example trips' drives in town: km in a straight line, minutes at the wheel, and what parking counts as where it isn't\n \
        * free, the share of people it is free for, and parking at home. */\nexport const DRIVES = {\n");
    for (name, km, to) in [("errand", 1.0, &HOME), ("commute", 6.6, &DOWNTOWN), ("friends", 23.4, &TOWN)] {
        writeln!(out, "  {name}: {{ km: {km}, min: {}, {} }},", num(drive(km, to)), end(to)).unwrap();
    }
    writeln!(out, "}} as const;\n\n/** The example trips' rides: km of line, the stretches between stops, minutes aboard. */\nexport const RIDES = {{").unwrap();
    for (name, km, n, min) in [
        ("metro", 7.2, 10.0, ride_min(TrainType::Metro, 7.2, 10.0)),
        ("train", 25.0, 6.0, ride_min(TrainType::Train, 25.0, 6.0)),
        ("tram", 7.5, 15.0, street_tram_min(7.5, 15.0)),
        ("hsr", 540.0, 2.0, ride_min(TrainType::HighSpeed, 540.0, 2.0)),
    ] {
        writeln!(out, "  {name}: {{ km: {km}, stretches: {n}, min: {} }},", num(min)).unwrap();
    }
    writeln!(out, "}} as const;\n\n/** The plot's points are evenly spaced on a log axis over these km: the drive to the city center, and the time aboard\n \
        * on `FAR_DETOUR` times the distance. */\nexport const NEAR_KM = [{}, {}] as const;\nexport const FAR_KM = [{}, {}] as const;\nexport const FAR_DETOUR = {FAR_DETOUR};",
        NEAR_KM[0], NEAR_KM[1], FAR_KM[0], FAR_KM[1]).unwrap();
    writeln!(out, "export const NEAR_DRIVE_MIN = [{}] as const;\nexport const FAR_RIDE_MIN = {{", list(&points(NEAR_KM).map(|km| drive(km, &DOWNTOWN)).collect::<Vec<_>>())).unwrap();
    for (name, kind, gap) in [("intercity", TrainType::Intercity, INTERCITY_STOP_KM), ("hsr", TrainType::HighSpeed, FAST_STOP_KM), ("maglev", TrainType::Maglev, FAST_STOP_KM)] {
        // part stretches, so the line has no steps
        let mins = points(FAR_KM).map(|d| ride_min(kind, d * FAR_DETOUR, (d * FAR_DETOUR / gap).max(1.0))).collect::<Vec<_>>();
        writeln!(out, "  {name}: [{}],", list(&mins)).unwrap();
    }
    out.push_str("} as const;\n");
    out
}

// docs/ui-panels.md "Help"
#[test]
#[ignore]
fn write_effective_table() {
    std::fs::write(TS_PATH, render_ts()).unwrap();
}

// docs/ui-panels.md "Help"
#[test]
fn effective_table_file_is_current() {
    let file = std::fs::read_to_string(TS_PATH).unwrap_or_default().replace("\r\n", "\n");
    assert!(file == render_ts(), "effectiveTable.ts is stale. Run agent_cargo.py test --demand write_effective_table --ignored");
}

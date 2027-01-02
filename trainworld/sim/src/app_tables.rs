use crate::track::params::*;
use crate::track::{bus, cost, lv::Lv, profile, streets};

const PLATFORM_M: u16 = 200;
const KM: [f64; 3] = [1.0, 5.0, 20.0];
const MI: [f64; 3] = [0.5, 3.0, 12.0];

fn averages(seconds: impl Fn(f64) -> f64) -> String {
    let average = |m: f64| 3.6 * m / seconds(m);
    let km = KM.map(|d| average(d * 1000.0));
    let mi = MI.map(|d| average(d * 1609.344));
    format!("{{ km: {km:?}, mi: {mi:?} }}")
}

fn train_figures(kind: TrainType) -> String {
    let track = profile::own_track(kind);
    let s = kind.spec();
    let v = s.top_kmh / 3.6;
    let limit = track.map_or(v, |k| v.min(k.v_cap()));
    let seconds = |m| profile::stop_to_stop_s(kind, m);
    // Even the fastest train must reach cruising speed before braking.
    let adds = seconds(100_000.0) - 100_000.0 / limit;
    let hourly = s.max_tph().or_else(|| track.map(|k| 3600.0 / (k.spec().section_s + limit / SIGNAL_BRAKE)))
        .map_or("null".into(), |v| v.to_string());
    format!("accel: {}, stopAddsS: {adds}, perHour: {hourly},\n    averageKmh: {}", s.accel, averages(seconds))
}

fn bus_figures(out: &mut String) {
    use std::fmt::Write;
    use streets::{bus_kmh_at, lane_kmh, BUS_STOP_S, CAR_CITY_KMH};
    let town = |brt| vec![bus_kmh_at(CAR_CITY_KMH, lane_kmh(brt)), bus::road_speeds()[1]];
    let double = bus::BusSize::DoubleDecker.spec().stop_extra_s;
    writeln!(out, "export const BUS_FIGURES = {{\n  turnaroundS: {BUS_TURN_S},").unwrap();
    for (name, speeds, adds, dwell) in [
        ("bus", town(false), BUS_STOP_S, bus::STREET_DWELL_S),
        ("doubleDecker", town(false), BUS_STOP_S + double, bus::STREET_DWELL_S + double),
        ("brt", town(true), BRT_STATION_STOP_S, BRT_STATION_STOP_S),
        ("busway", vec![BUSWAY_KMH], BRT_STATION_STOP_S + BUSWAY_STOP_EXTRA_S, BRT_STATION_STOP_S),
    ] {
        let avg = speeds.iter().map(|v| averages(|m| m * 3.6 / v + adds)).collect::<Vec<_>>().join(", ");
        row(out, name, [format!("topKmh: {speeds:?}, dwellS: {dwell}, stopAddsS: {adds}"), format!("averageKmh: [{avg}]")], &[1]);
    }
    out.push_str("} as const;\n");
}

const TS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../app/src/game/trackSpecs.ts");

fn row<const N: usize>(out: &mut String, name: &str, fields: [String; N], breaks: &[usize]) {
    use std::fmt::Write;
    write!(out, "  {name}: {{ ").unwrap();
    for (i, field) in fields.iter().enumerate() {
        if i != 0 {
            out.push_str(if breaks.contains(&i) { ",\n    " } else { ", " });
        }
        out.push_str(field);
    }
    out.push_str(" },\n");
}

fn render_ts() -> String {
    use std::fmt::Write;
    use crate::track::net::SPLIT_ROOM;
    let mut out = String::from("// Generated from params.rs by app_tables.rs. Update with agent_cargo.py test write_track_specs --ignored.\n\nexport const TRACK_SPECS = {\n");
    for kind in TrackKind::ALL {
        let mut name = format!("{kind:?}");
        name[..1].make_ascii_lowercase();
        let s = kind.spec();
        // The placement tag gives terrain and water in preview units. The quote shows the scale separately.
        let scale = s.price_scale;
        let stations = [0, 1, -1].map(|l| {
            let level = Lv::of(l);
            if level < s.lowest_level { "null".into() }
            else { cost::station_cost_k(kind, level, PLATFORM_M.min(s.platform.1), 2, false).to_string() }
        });
        let fields = [
            format!("id: {}", kind as u8), format!("name: \"{name}\""), format!("family: {}", s.family),
            format!("joinGroup: {}", s.join_group), format!("lowestLevel: {}", s.lowest_level.levels()),
            format!("vCapKmh: {}", s.v_cap_kmh), format!("minRadius: {}", s.min_radius),
            format!("priceScale: {scale}"), format!("levelMult: {:?}", s.level_mult.map(|m| m / scale)),
            format!("terrain: {}", s.terrain_mult / scale), format!("terrainUnder: {}", s.terrain_at(-1) / scale),
            format!("water: {}", s.water_mult / scale),
            format!("upkeep: {}", s.upkeep), format!("upkeepCut: {}", s.upkeep_cut), format!("platform: {:?}", [s.platform.0, s.platform.1]),
            format!("quoteRows: {:?}", [s.quote_rows.0, s.quote_rows.1]),
            format!("grade: {}, stationM: [{}]", LEVEL_H / s.ramp_floor, stations.join(", ")),
        ];
        row(&mut out, &name, fields, &[7, 14]);
    }
    out.push_str("} as const;\n\nexport const TRAIN_TYPES = {\n");
    for kind in TrainType::ALL {
        let mut name = format!("{kind:?}");
        name[..1].make_ascii_lowercase();
        let s = kind.spec();
        let fields = [
            format!("topKmh: {}", s.top_kmh), format!("dwellS: {}", s.dwell_s), format!("turnaroundS: {}", s.turnaround_s),
            format!("ridersScale: {}", s.riders_scale), format!("maxCars: {}", s.max_cars),
            format!("newCars: {}", s.new_cars.map_or("null".into(), |n| n.to_string())),
            format!("runTrainKm: {}", s.run_train_km), format!("runCarKm: {}", s.run_car_km), format!("runFixed: {}", s.run_fixed), format!("wearTrainKm: {}", s.wear_train_km),
            format!("carPrice: {}", crate::track::wasm::FLEET_ROWS[s.fleet].price), format!("fleet: {}", s.fleet),
            format!("pick: {}", TrainType::PICKS.contains(&kind)), format!("holdsTrack: {}", s.holds_track),
            train_figures(kind),
        ];
        row(&mut out, &name, fields, &[6, 14]);
    }
    out.push_str("} as const;\n\nexport const BUS_TYPES = {\n");
    for size in bus::BusSize::ALL {
        let s = size.spec();
        let fleet = &crate::track::wasm::FLEET_ROWS[s.fleet];
        row(&mut out, &size.code().to_string(), [
            format!("ridersScale: {}", s.crush / crate::shared::CRUSH_PER_CAR), format!("lengthM: {}", s.len_m),
            format!("dwellS: {}", bus::STREET_DWELL_S + s.stop_extra_s), format!("runKm: {}", fleet.run_km.unwrap()),
            format!("price: {}", fleet.price), format!("fleet: {}", s.fleet),
        ], &[]);
    }
    writeln!(out, "}} as const;\n\nexport const BASE_M_PER_KM = {BASE_COST_PER_KM};\n\
        export const SPLIT_ROOM = {SPLIT_ROOM};\n\
        export const SINGLE_TRACK_COST = {SINGLE_TRACK_COST};\n\
        export const STATION_FIXED_M = {STATION_FIXED_200};\n\
        export const STATION_LEVEL_200 = {STATION_LEVEL_200:?} as const;\n\
        export const SINGLE_STATION_COST = {SINGLE_TRACK_STATION};\n\
        export const SMALL_WATER_M = {SMALL_WATER_M};\n\
        export const WATER_COST = {WATER_COST};\n\
        export const WATER_SURCHARGE = {WATER_SURCHARGE};").unwrap();
    writeln!(out, "export const NEW_LINE_CARS = {NEW_LINE_CARS};\nexport const SLOW_SAVING_AT = {SLOW_SAVING_AT};").unwrap();
    writeln!(out, "export const HAND_STATION_REACH_M = {};", crate::track::bus::HAND_STATION_REACH_M).unwrap();
    writeln!(out, "export const HAND_TRY_STOP_M = {};\nexport const HAND_TRY_START_M = {};\nexport const HAND_TRY_STATION_M = {};",
        crate::track::bus::HAND_TRY_STOP_M, crate::track::bus::HAND_TRY_START_M, crate::track::bus::HAND_TRY_STATION_M).unwrap();
    writeln!(out, "export const CABLE_ROUND = {{ straightM: {}, radiusM: {} }} as const;", crate::track::params::CABIN_ROUND_M, crate::track::params::TRACK_PITCH_M / 2.0).unwrap();
    writeln!(out, "export const TURN_MIN_S = {};", crate::track::params::TURN_MIN_S).unwrap();
    writeln!(out, "export const PLATFORM_M = {PLATFORM_M};\nexport const STOP_SPACING = {{ km: {KM:?}, mi: {MI:?} }} as const;").unwrap();
    bus_figures(&mut out);
    out
}

// docs/code-map.md "Stations, lines and helpers"
#[test]
#[ignore]
fn write_track_specs() {
    std::fs::write(TS_PATH, render_ts()).unwrap();
}

// docs/code-map.md "Stations, lines and helpers"
#[test]
fn track_specs_file_is_current() {
    let file = std::fs::read_to_string(TS_PATH).unwrap_or_default().replace("\r\n", "\n");
    assert!(file == render_ts(), "trackSpecs.ts is stale. Run agent_cargo.py test write_track_specs --ignored");
}

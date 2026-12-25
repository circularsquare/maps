use crate::track::params::*;

const TS_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../app/src/game/trackSpecs.ts");

fn render_ts() -> String {
    use std::fmt::Write;
    let mut out = String::from("// Generated from params.rs by app_tables.rs. Update with agent_cargo.py test write_track_specs --ignored.\n\nexport const TRACK_SPECS = {\n");
    for kind in TrackKind::ALL {
        let s = kind.spec();
        let mut name = format!("{kind:?}");
        name[..1].make_ascii_lowercase();
        // The placement tag gives terrain and water in preview units. The quote shows the scale separately.
        let scale = s.price_scale;
        writeln!(out, "  {name}: {{ id: {}, name: \"{name}\", family: {}, joinGroup: {}, lowestLevel: {}, vCapKmh: {}, minRadius: {},",
            kind as u8, s.family, s.join_group, s.lowest_level.levels(), s.v_cap_kmh, s.min_radius).unwrap();
        writeln!(out, "    priceScale: {scale}, levelMult: {:?}, terrain: {}, water: {}, upkeep: {},",
            s.level_mult.map(|m| m / scale), s.terrain_mult / scale, s.water_mult / scale, s.upkeep).unwrap();
        writeln!(out, "    platform: {:?}, quoteRows: {:?} }},", [s.platform.0, s.platform.1], [s.quote_rows.0, s.quote_rows.1]).unwrap();
    }
    out.push_str("} as const;\n\nexport const TRAIN_TYPES = {\n");
    for kind in TrainType::ALL {
        let s = kind.spec();
        let mut name = format!("{kind:?}");
        name[..1].make_ascii_lowercase();
        writeln!(out, "  {name}: {{ topKmh: {}, dwellS: {}, turnaroundS: {}, ridersScale: {}, maxCars: {}, newCars: {},",
            s.top_kmh, s.dwell_s, s.turnaround_s, s.riders_scale, s.max_cars, s.new_cars.map_or("null".into(), |n| n.to_string())).unwrap();
        writeln!(out, "    runTrainKm: {}, runCarKm: {}, carPrice: {} }},", s.run_train_km, s.run_car_km, crate::track::wasm::FLEET_ROWS[s.fleet].price).unwrap();
    }
    writeln!(out, "}} as const;\n\nexport const BASE_M_PER_KM = {BASE_COST_PER_KM};\n\
        export const SINGLE_TRACK_COST = {SINGLE_TRACK_COST};\n\
        export const STATION_FIXED_M = {STATION_FIXED_200};\n\
        export const STATION_LEVEL_200 = {STATION_LEVEL_200:?} as const;\n\
        export const SINGLE_STATION_COST = {SINGLE_TRACK_STATION};\n\
        export const WATER_COST = {WATER_COST};\n\
        export const WATER_SURCHARGE = {WATER_SURCHARGE};\n\
        export const TRAM_STOP_UPKEEP = {};", TrackKind::Tram.spec().station_upkeep.unwrap()).unwrap();
    writeln!(out, "export const HAND_STATION_REACH_M = {};", crate::track::bus::HAND_STATION_REACH_M).unwrap();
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

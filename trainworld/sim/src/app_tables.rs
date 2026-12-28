use crate::track::params::*;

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
    let mut out = String::from("// Generated from params.rs by app_tables.rs. Update with agent_cargo.py test write_track_specs --ignored.\n\nexport const TRACK_SPECS = {\n");
    for kind in TrackKind::ALL {
        let mut name = format!("{kind:?}");
        name[..1].make_ascii_lowercase();
        let s = kind.spec();
        // The placement tag gives terrain and water in preview units. The quote shows the scale separately.
        let scale = s.price_scale;
        let fields = [
            format!("id: {}", kind as u8), format!("name: \"{name}\""), format!("family: {}", s.family),
            format!("joinGroup: {}", s.join_group), format!("lowestLevel: {}", s.lowest_level.levels()),
            format!("vCapKmh: {}", s.v_cap_kmh), format!("minRadius: {}", s.min_radius),
            format!("priceScale: {scale}"), format!("levelMult: {:?}", s.level_mult.map(|m| m / scale)),
            format!("terrain: {}", s.terrain_mult / scale), format!("water: {}", s.water_mult / scale),
            format!("upkeep: {}", s.upkeep), format!("upkeepCut: {}", s.upkeep_cut), format!("platform: {:?}", [s.platform.0, s.platform.1]),
            format!("quoteRows: {:?}", [s.quote_rows.0, s.quote_rows.1]),
        ];
        row(&mut out, &name, fields, &[7, 13]);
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
            format!("runTrainKm: {}", s.run_train_km), format!("runCarKm: {}", s.run_car_km), format!("runWorldPrices: {}", s.run_world_prices), format!("wearTrainKm: {}", s.wear_train_km),
            format!("carPrice: {}", crate::track::wasm::FLEET_ROWS[s.fleet].price), format!("fleet: {}", s.fleet),
            format!("pick: {}", TrainType::PICKS.contains(&kind)), format!("holdsTrack: {}", s.holds_track),
        ];
        row(&mut out, &name, fields, &[6]);
    }
    writeln!(out, "}} as const;\n\nexport const BASE_M_PER_KM = {BASE_COST_PER_KM};\n\
        export const SINGLE_TRACK_COST = {SINGLE_TRACK_COST};\n\
        export const STATION_FIXED_M = {STATION_FIXED_200};\n\
        export const STATION_LEVEL_200 = {STATION_LEVEL_200:?} as const;\n\
        export const SINGLE_STATION_COST = {SINGLE_TRACK_STATION};\n\
        export const WATER_COST = {WATER_COST};\n\
        export const WATER_SURCHARGE = {WATER_SURCHARGE};").unwrap();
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

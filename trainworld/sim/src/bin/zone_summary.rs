//! T-276: each zone pack's local trip legs a day with no rail (commutes kept in the pack and every
//! everyday purpose, both legs), for the far-zoomed per-zone bubble of a zone not opened in the
//! game (docs/zones.md 6). T-5451: and how those trips split on an empty network, for the Cities
//! tab's country rows. pipeline/zones.py writes them into the registry and local-splits.json.
//!
//!   cargo run --release --features demand --bin zone_summary -- data/packs/nyc.json [more packs]
//!
//! Prints one JSON object: {"<pack file stem>": [legs, walkPermille, nonePermille], ...}.

use trainworld_sim::demand::{api::DemandApi, bare_split::bare_split, everyday::EverydayApi, pack};

fn main() {
    let mut out = serde_json::Map::new();
    for path in std::env::args().skip(1) {
        let (h, b) = pack::load_raw(&path).unwrap_or_else(|e| panic!("{e}"));
        let mut a = DemandApi::new(&h, &b).unwrap_or_else(|e| panic!("{path}: {e}"));
        let commute = a.info()[2];
        let mut e = h.contains("\"errand_jobs\"").then(|| EverydayApi::new(&h, &b).unwrap_or_else(|e| panic!("{path}: {e}")));
        let outings: f64 = e.as_ref().map_or(0.0, |e| e.info().chunks_exact(3).map(|v| v[0]).sum());
        let [walk, none] = bare_split(&mut a, e.as_mut());
        let stem = std::path::Path::new(&path).file_stem().unwrap().to_string_lossy().to_string();
        eprintln!("{stem}: {commute:.0} commuters in the pack, {outings:.0} outings, bare walk {walk} permille, none {none} permille");
        out.insert(stem, serde_json::json!([(2.0 * (commute + outings)).round(), walk, none]));
    }
    println!("{}", serde_json::Value::Object(out));
}

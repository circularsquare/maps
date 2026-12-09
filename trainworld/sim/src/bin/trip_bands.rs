//! T-5849: count the game's trips per resident per day by straight-line distance band and trip kind.
//!
//!   cargo run --release --features demand --bin trip_bands -- [--root DIR] [--packs-dir DIR]
//!       [--day weekday|average|saturday|sunday] [--csv | --json] [--no-market] PACK [PACK ...]
//!
//! Each PACK is a pack id (e.g. `tyo`, `nyc`) or a path to `<id>.json`. Reports resident trip legs
//! per person per day in straight-line distance bands `0-2, 2-5, 5-10, 10-20, 20-50, 50-100,
//! 100-300, 300+` km, split by kind (in-pack + cross-pack commutes, each everyday purpose, and
//! regional-market long trips). Respects `TW_GAME_JSON` for registry/market-rows/attractions.

use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use trainworld_sim::demand::{
    api::DemandApi,
    days::{day_rate, everyday as everyday_purpose, AVERAGE, SATURDAY, SUNDAY, WEEKDAY, WORK},
    everyday::{EverydayApi, KINDS, KIND_COUNT},
    intercity::{self, IntercityApi, MarketPacks, PlaceTripBands},
    lengths::{N_SURVEY_BANDS, SURVEY_BAND_NAMES},
    pack,
};

type Bands = [f64; N_SURVEY_BANDS];

#[derive(Default)]
struct PackCounts {
    id: String,
    place: Option<usize>,
    country: String,
    pop: f64,
    commute_local: Bands,
    commute_cross: Bands,
    everyday_local: [Bands; KIND_COUNT],
    everyday_cross: [Bands; KIND_COUNT],
    long: Bands,
    unplaced_long: f64,
    // layer reference totals (legs/day) for stderr verification
    layer_commute_local: f64,
    layer_everyday_local: f64,
}

impl PackCounts {
    fn commute(&self) -> Bands {
        add_bands(&self.commute_local, &self.commute_cross)
    }
    fn everyday_kind(&self, k: usize) -> Bands {
        add_bands(&self.everyday_local[k], &self.everyday_cross[k])
    }
    fn everyday_all(&self) -> Bands {
        let mut out = [0.0; N_SURVEY_BANDS];
        for k in 0..KIND_COUNT {
            for b in 0..N_SURVEY_BANDS {
                out[b] += self.everyday_local[k][b] + self.everyday_cross[k][b];
            }
        }
        out
    }
    fn total(&self) -> Bands {
        let c = self.commute();
        let e = self.everyday_all();
        std::array::from_fn(|b| c[b] + e[b] + self.long[b])
    }
    fn add_from(&mut self, other: &PackCounts) {
        self.pop += other.pop;
        for b in 0..N_SURVEY_BANDS {
            self.commute_local[b] += other.commute_local[b];
            self.commute_cross[b] += other.commute_cross[b];
            self.long[b] += other.long[b];
            for k in 0..KIND_COUNT {
                self.everyday_local[k][b] += other.everyday_local[k][b];
                self.everyday_cross[k][b] += other.everyday_cross[k][b];
            }
        }
        self.unplaced_long += other.unplaced_long;
        self.layer_commute_local += other.layer_commute_local;
        self.layer_everyday_local += other.layer_everyday_local;
    }
    fn to_json(&self) -> Value {
        let per = |v: &Bands| -> Vec<f64> { v.iter().map(|&x| if self.pop > 0.0 { x / self.pop } else { 0.0 }).collect() };
        let sum_per = |v: &Bands| -> f64 { if self.pop > 0.0 { v.iter().sum::<f64>() / self.pop } else { 0.0 } };
        let c = self.commute();
        let e = self.everyday_all();
        let t = self.total();
        let mut by_kind = serde_json::Map::new();
        let mut sums = serde_json::Map::new();
        let mut put = |name: &str, v: &Bands| {
            by_kind.insert(name.to_string(), json!(per(v)));
            sums.insert(name.to_string(), json!(sum_per(v)));
        };
        put("commute", &c);
        put("commute_local", &self.commute_local);
        put("commute_cross", &self.commute_cross);
        put("everyday", &e);
        for (k, &name) in KINDS.iter().enumerate() {
            put(name, &self.everyday_kind(k));
        }
        put("long", &self.long);
        put("total", &t);
        json!({
            "id": self.id,
            "place": self.place,
            "country": self.country,
            "pop": self.pop.round(),
            "per_resident": by_kind,
            "totals_per_resident": sums,
            "unplaced_long_per_resident": if self.pop > 0.0 { self.unplaced_long / self.pop } else { 0.0 },
        })
    }
    fn print_csv_rows(&self) {
        let place_s = self.place.map_or_else(String::new, |p| p.to_string());
        let emit = |kind: &str, part: &str, v: &Bands| {
            for (b, &trips) in v.iter().enumerate() {
                let per = if self.pop > 0.0 { trips / self.pop } else { 0.0 };
                println!("{},{place_s},{},{:.0},{kind},{part},{},{trips:.3},{per:.6}", self.id, self.country, self.pop, SURVEY_BAND_NAMES[b]);
            }
        };
        emit("commute", "local", &self.commute_local);
        emit("commute", "cross", &self.commute_cross);
        for (k, &name) in KINDS.iter().enumerate() {
            emit(name, "local", &self.everyday_local[k]);
            emit(name, "cross", &self.everyday_cross[k]);
        }
        emit("long", "market", &self.long);
    }
    fn print_table(&self, day_name: &str) {
        println!("{} (pop {:.0}, day {day_name}; trips/resident/day):", self.id, self.pop);
        print!("{:<15}", "kind");
        for name in SURVEY_BAND_NAMES {
            print!(" {:>8}", name);
        }
        println!(" {:>8}", "sum");
        let row = |label: &str, v: &Bands| {
            print!("{:<15}", label);
            let mut s = 0.0;
            for &x in v {
                let p = if self.pop > 0.0 { x / self.pop } else { 0.0 };
                s += p;
                print!(" {:>8.4}", p);
            }
            println!(" {:>8.4}", s);
        };
        row("commute", &self.commute());
        row("  local", &self.commute_local);
        row("  cross", &self.commute_cross);
        row("everyday", &self.everyday_all());
        for (k, &name) in KINDS.iter().enumerate() {
            row(&format!("  {name}"), &self.everyday_kind(k));
        }
        row("long", &self.long);
        row("total", &self.total());
        if self.unplaced_long > 0.0 && self.pop > 0.0 {
            println!("  (unplaced long trips to unzoned world: {:.4}/resident/day)", self.unplaced_long / self.pop);
        }
    }
    fn print_stderr_check(&self) {
        let cl: f64 = self.commute_local.iter().sum();
        let cc: f64 = self.commute_cross.iter().sum();
        let el: f64 = self.everyday_local.iter().flatten().sum();
        let ec: f64 = self.everyday_cross.iter().flatten().sum();
        let lg: f64 = self.long.iter().sum();
        eprintln!(
            "{}: pop {:.0}; commute local {:.0} (layer {:.0}), cross {:.0}; everyday local {:.0} (layer {:.0}), cross {:.0}; long {:.0} (unplaced {:.0})",
            self.id, self.pop, cl, self.layer_commute_local, cc, el, self.layer_everyday_local, ec, lg, self.unplaced_long
        );
    }
}

fn add_bands(a: &Bands, b: &Bands) -> Bands {
    std::array::from_fn(|i| a[i] + b[i])
}

fn parse_day(s: &str) -> Result<(usize, &'static str), String> {
    match s {
        "weekday" | "wd" => Ok((WEEKDAY, "weekday")),
        "average" | "avg" => Ok((AVERAGE, "average")),
        "saturday" | "sat" => Ok((SATURDAY, "saturday")),
        "sunday" | "sun" => Ok((SUNDAY, "sunday")),
        other => Err(format!("unknown --day {other} (expected weekday, average, saturday, sunday)")),
    }
}

struct MarketCtx {
    api: IntercityApi,
    id_to_place: HashMap<String, usize>,
    id_to_country: HashMap<String, String>,
}

fn build_market(game_dir: &str, packs_dir: &str, ids: &[String]) -> Result<MarketCtx, String> {
    let reg_path = format!("{game_dir}/registry.json");
    let reg: Value = serde_json::from_str(&std::fs::read_to_string(&reg_path).map_err(|e| format!("{reg_path}: {e}"))?).map_err(|e| e.to_string())?;
    let rows_path = format!("{game_dir}/market-rows.json");
    let rows_by_id: Value = serde_json::from_str(&std::fs::read_to_string(&rows_path).map_err(|e| format!("{rows_path}: {e}"))?).map_err(|e| e.to_string())?;
    let mut id_to_place: HashMap<String, usize> = HashMap::new();
    let mut id_to_country: HashMap<String, String> = HashMap::new();
    let mut place_to_id: HashMap<usize, String> = HashMap::new();
    let mut shared_places: HashSet<usize> = HashSet::new();
    for c in reg["cities"].as_array().ok_or("registry missing cities")? {
        let Some(id) = c["id"].as_str() else { continue };
        let Some(p) = c["place"].as_u64() else { continue };
        let p = p as usize;
        id_to_place.insert(id.to_owned(), p);
        if let Some(cc) = c["country"].as_str() {
            id_to_country.insert(id.to_owned(), cc.to_owned());
        }
        if place_to_id.insert(p, id.to_owned()).is_some() {
            shared_places.insert(p);
        }
    }
    let mut need: BTreeSet<usize> = BTreeSet::new();
    let mut seen_req_places: HashSet<usize> = HashSet::new();
    for id in ids {
        let p = *id_to_place.get(id).ok_or_else(|| format!("{id}: not in {reg_path}"))?;
        if shared_places.contains(&p) || !seen_req_places.insert(p) {
            return Err(format!("{id}: place {p} is shared by multiple packs"));
        }
        need.insert(p);
        if let Some(row) = rows_by_id.get(id) {
            for key in ["near", "commute"] {
                if let Some(arr) = row[key].as_array() {
                    for pair in arr {
                        if let Some(q) = pair[0].as_u64() {
                            need.insert(q as usize);
                        }
                    }
                }
            }
        }
        let mp = format!("{packs_dir}/{id}.market.json");
        let text = std::fs::read_to_string(&mp).map_err(|e| format!("{mp}: {e}"))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| format!("{mp}: {e}"))?;
        for key in ["commute_place", "everyday_place"] {
            if let Some(arr) = v[key].as_array() {
                for q in arr {
                    if let Some(q) = q.as_u64() {
                        need.insert(q as usize);
                    }
                }
            }
        }
    }
    let world = intercity::world_json(&reg, &rows_by_id)?;
    let mut packs = MarketPacks::new(&world)?;
    for p in need {
        let nid = place_to_id.get(&p).ok_or_else(|| format!("place {p} has no pack id in registry"))?;
        let mp = format!("{packs_dir}/{nid}.market.json");
        let text = std::fs::read_to_string(&mp).map_err(|e| format!("missing market file {mp}: {e}"))?;
        packs.add(&text)?;
    }
    let api = packs.market()?;
    Ok(MarketCtx { api, id_to_place, id_to_country })
}

fn count_local(id: &str, path: &str, day: usize, attractions_ll: &[[f64; 3]]) -> Result<PackCounts, String> {
    let (h, b) = pack::load_raw(path)?;
    let hv: Value = serde_json::from_str(&h).map_err(|e| e.to_string())?;
    let d = DemandApi::new(&h, &b)?;
    let mut out = PackCounts {
        id: id.to_owned(),
        country: hv["country"].as_str().unwrap_or("").to_owned(),
        pop: d.total_pop(),
        commute_local: d.commute_lengths(day),
        layer_commute_local: 2.0 * d.info()[2] * day_rate(day, WORK) as f64,
        ..Default::default()
    };
    if h.contains("\"errand_jobs\"") {
        let attr = if attractions_ll.is_empty() {
            vec![]
        } else {
            let (lon0, lat0) = (hv["origin"]["lon"].as_f64().ok_or("no origin.lon")?, hv["origin"]["lat"].as_f64().ok_or("no origin.lat")?);
            pack::project_attractions(attractions_ll, lon0, lat0, f64::INFINITY)
        };
        let e = EverydayApi::beside_with(&d, &h, &b, &attr)?;
        out.everyday_local = e.outing_lengths(day);
        out.layer_everyday_local = e
            .info()
            .chunks_exact(3)
            .enumerate()
            .map(|(k, v)| 2.0 * v[0] * day_rate(day, everyday_purpose(k)) as f64)
            .sum();
    } else {
        eprintln!("warning: {id} has no errand_jobs; local everyday outings are 0");
    }
    Ok(out)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut root = concat!(env!("CARGO_MANIFEST_DIR"), "/..").to_string();
    let mut packs_dir: Option<String> = None;
    let mut day_arg = "weekday".to_string();
    let mut fmt = "table";
    let mut no_market = false;
    let mut inputs: Vec<String> = vec![];
    let mut i = 0;
    let next = |args: &[String], i: &mut usize, flag: &str| -> String {
        *i += 1;
        args.get(*i).cloned().unwrap_or_else(|| {
            eprintln!("error: {flag} requires a value");
            std::process::exit(2);
        })
    };
    while i < args.len() {
        match args[i].as_str() {
            "--root" => root = next(&args, &mut i, "--root"),
            "--packs-dir" => packs_dir = Some(next(&args, &mut i, "--packs-dir")),
            "--day" => day_arg = next(&args, &mut i, "--day"),
            "--json" => fmt = "json",
            "--csv" => fmt = "csv",
            "--no-market" => no_market = true,
            a if a.starts_with("--") => {
                eprintln!("error: unknown argument {a}");
                std::process::exit(2);
            }
            a => inputs.push(a.to_string()),
        }
        i += 1;
    }
    if inputs.is_empty() {
        eprintln!("usage: trip_bands [--root DIR] [--packs-dir DIR] [--day weekday|average|saturday|sunday] [--csv | --json] [--no-market] PACK [PACK ...]");
        std::process::exit(2);
    }
    let (day, day_name) = parse_day(&day_arg).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    let game_dir = std::env::var("TW_GAME_JSON").unwrap_or_else(|_| format!("{root}/app/src/game"));
    let packs_dir = packs_dir.unwrap_or_else(|| format!("{root}/data/packs"));
    let specs: Vec<(String, String)> = inputs
        .iter()
        .map(|arg| {
            if arg.ends_with(".json") || Path::new(arg).exists() {
                let stem = Path::new(arg).file_stem().unwrap().to_string_lossy().to_string();
                (stem, arg.clone())
            } else {
                (arg.clone(), format!("{packs_dir}/{arg}.json"))
            }
        })
        .collect();
    let ids: Vec<String> = specs.iter().map(|(id, _)| id.clone()).collect();
    let att_path = format!("{game_dir}/attractions.json");
    let attractions = match std::fs::read_to_string(&att_path) {
        Ok(text) => pack::parse_attractions(&text).unwrap_or_else(|e| panic!("{att_path}: {e}")),
        Err(e) => {
            eprintln!("warning: {att_path}: {e}; attractions omitted");
            vec![]
        }
    };
    let market = if no_market {
        None
    } else {
        Some(build_market(&game_dir, &packs_dir, &ids).unwrap_or_else(|e| {
            eprintln!("error: market: {e}");
            std::process::exit(1);
        }))
    };
    let mut results: Vec<PackCounts> = Vec::with_capacity(specs.len());
    for (id, path) in &specs {
        let mut counts = count_local(id, path, day, &attractions).unwrap_or_else(|e| panic!("{path}: {e}"));
        if let Some(mctx) = &market {
            let place = *mctx.id_to_place.get(id).unwrap();
            counts.place = Some(place);
            if counts.country.is_empty() {
                if let Some(cc) = mctx.id_to_country.get(id) {
                    counts.country = cc.clone();
                }
            }
            let PlaceTripBands { commute, everyday, long, unplaced_long } = mctx.api.place_trip_bands(place, day);
            counts.commute_cross = commute;
            counts.everyday_cross = everyday;
            counts.long = long;
            counts.unplaced_long = unplaced_long;
        }
        counts.print_stderr_check();
        results.push(counts);
    }
    let combined = if results.len() > 1 {
        let mut c = PackCounts { id: "combined".to_string(), ..Default::default() };
        for r in &results {
            c.add_from(r);
        }
        Some(c)
    } else {
        None
    };
    match fmt {
        "json" => {
            let mut doc = json!({
                "day": day_name,
                "bands": SURVEY_BAND_NAMES,
                "packs": results.iter().map(PackCounts::to_json).collect::<Vec<_>>(),
            });
            if let Some(c) = &combined {
                doc["combined"] = c.to_json();
            }
            println!("{}", serde_json::to_string_pretty(&doc).unwrap());
        }
        "csv" => {
            println!("pack,place,country,residents,kind,part,band,trips,per_resident");
            for r in &results {
                r.print_csv_rows();
            }
        }
        _ => {
            for (idx, r) in results.iter().enumerate() {
                if idx > 0 {
                    println!();
                }
                r.print_table(day_name);
            }
            if let Some(c) = &combined {
                println!();
                c.print_table(day_name);
            }
        }
    }
}

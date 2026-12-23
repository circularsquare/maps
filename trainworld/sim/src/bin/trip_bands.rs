//! T-5849: count the game's trips per resident per day by straight-line distance band and trip kind.
//!
//!   cargo run --release --features demand --bin trip_bands -- [--root DIR] [--packs-dir DIR]
//!       [--day average|weekday|saturday|sunday] [--csv | --json] [--no-market]
//!       [--country-parts DIR] PACK [PACK ...]
//!
//! Each PACK is a pack id (e.g. `tyo`, `nyc`) or a path to `<id>.json`. Reports one-way resident
//! trips per person per day (the average day by default) in straight-line distance bands `0-2,
//! 2-5, 5-10, 10-20, 20-50, 50-100, 100-300, 300+` km, split by kind (in-pack + cross-pack
//! commutes, each everyday purpose, and regional-market long trips) and scope (T-5975: domestic,
//! international, and both). Long trips to unzoned world cells (elsewhere) have no band; with
//! `--country-parts` (T-5998: `<DIR>/<id>.json` from pipeline/country_parts.py) they are split by
//! destination country into the two scopes, with what doesn't fit as `short` and `unknown` in both;
//! without it, all of them are `unknown`. Respects `TW_GAME_JSON` for
//! registry/market-rows/attractions, and counts packs on `OMP_NUM_THREADS` threads (the pipeline's
//! cores for a step; 1 when unset), with the same output on any number. Each thread builds its own
//! market, so memory grows with the threads.

use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use trainworld_sim::demand::{
    api::DemandApi,
    days::{day_rate, AVERAGE, SATURDAY, SUNDAY, WEEKDAY},
    everyday::EverydayApi,
    intercity::{self, CountryParts, ElsewhereSplit, IntercityApi, MarketPacks, PlaceTripBands, SCOPES},
    lengths::{N_SURVEY_BANDS, SURVEY_BAND_NAMES},
    pack,
    purpose::{everyday as everyday_purpose, KINDS, WORK},
};

type Bands = [f64; N_SURVEY_BANDS];

/// One (kind, part, scope)'s trips by band: every counted leg sits in exactly one cell, so every
/// printed figure is a sum of cells.
struct Cell {
    kind: &'static str,
    part: &'static str,
    scope: usize,
    bands: Bands,
}

/// A figure each view prints: its name, its table label, and the cells it sums.
type Figure = (String, String, Box<dyn Fn(&Cell) -> bool>);

fn figures() -> Vec<Figure> {
    let fig = |name: &str, label: &str, f: Box<dyn Fn(&Cell) -> bool>| -> Figure { (name.to_string(), label.to_string(), f) };
    let mut out = vec![
        fig("commute", "commute", Box::new(|c| c.kind == "commute")),
        fig("commute_local", "  local", Box::new(|c| c.kind == "commute" && c.part == "local")),
        fig("commute_cross", "  cross", Box::new(|c| c.kind == "commute" && c.part == "cross")),
        fig("everyday", "everyday", Box::new(|c| c.kind != "commute" && c.kind != "long")),
    ];
    for &name in &KINDS {
        out.push(fig(name, &format!("  {name}"), Box::new(move |c| c.kind == name)));
    }
    out.push(fig("long", "long", Box::new(|c| c.kind == "long")));
    out.push(fig("total", "total", Box::new(|_| true)));
    out
}

/// The scopes each pack is shown in: one of `SCOPES`, or both (`None`).
fn views() -> Vec<(&'static str, Option<usize>)> {
    SCOPES.iter().enumerate().map(|(s, &n)| (n, Some(s))).chain([("both", None)]).collect()
}

#[derive(Default)]
struct PackCounts {
    id: String,
    place: Option<usize>,
    country: String,
    pop: f64,
    cells: Vec<Cell>,
    /// Long trips to unzoned world cells (no band) by scope (`SCOPES`), from `--country-parts`.
    elsewhere: [f64; 2],
    /// The residuals of the countries whose places draw more than the field sends there (<= 0), and
    /// what the split leaves of the game's elsewhere (all of it without parts): only in "both", each
    /// summed on its own so neither cancels the other.
    elsewhere_short: f64,
    elsewhere_unknown: f64,
    elsewhere_by: BTreeMap<String, f64>,
    short_by: BTreeMap<String, f64>,
    /// a pack's departures by its row and by its zones, with parts (stderr)
    dep: Option<[f64; 2]>,
    // layer reference totals (legs/day) for stderr verification
    layer_commute_local: f64,
    layer_everyday_local: f64,
}

impl PackCounts {
    fn add(&mut self, kind: &'static str, part: &'static str, scope: usize, bands: &Bands) {
        match self.cells.iter_mut().find(|c| c.kind == kind && c.part == part && c.scope == scope) {
            Some(c) => (0..N_SURVEY_BANDS).for_each(|b| c.bands[b] += bands[b]),
            None => self.cells.push(Cell { kind, part, scope, bands: *bands }),
        }
    }
    fn add_market(&mut self, t: &PlaceTripBands, split: Option<&ElsewhereSplit>) {
        for s in 0..SCOPES.len() {
            self.add("commute", "cross", s, &t.commute[s]);
            for (k, &name) in KINDS.iter().enumerate() {
                self.add(name, "cross", s, &t.everyday[s][k]);
            }
            self.add("long", "market", s, &t.long[s]);
        }
        let Some(sp) = split else {
            self.elsewhere_unknown += t.elsewhere;
            return;
        };
        let by = sp.scoped();
        (0..SCOPES.len()).for_each(|s| self.elsewhere[s] += by[s]);
        self.elsewhere_short += sp.short;
        self.elsewhere_unknown += sp.unknown;
        for (c, v) in &sp.by_country {
            *self.elsewhere_by.entry(c.clone()).or_default() += v;
        }
        for (c, v) in &sp.short_by {
            *self.short_by.entry(c.clone()).or_default() += v;
        }
        self.dep = Some([sp.row_dep, sp.zones_dep]);
    }
    /// The elsewhere a view shows as its own line: its scope's, or both's domestic and international
    /// (short and unknown have lines of their own).
    fn elsewhere_in(&self, scope: Option<usize>) -> f64 {
        scope.map_or(self.elsewhere.iter().sum(), |s| self.elsewhere[s])
    }
    fn sum(&self, f: impl Fn(&Cell) -> bool) -> Bands {
        let mut out = [0.0; N_SURVEY_BANDS];
        for c in self.cells.iter().filter(|c| f(c)) {
            (0..N_SURVEY_BANDS).for_each(|b| out[b] += c.bands[b]);
        }
        out
    }
    fn in_view(scope: Option<usize>, f: &dyn Fn(&Cell) -> bool) -> impl Fn(&Cell) -> bool + '_ {
        move |c| f(c) && scope.map_or(true, |s| c.scope == s)
    }
    /// The unbanded trips a figure adds in a view: elsewhere, in long and total (both's is the
    /// game's whole elsewhere, short and unknown included).
    fn unbanded(&self, name: &str, scope: Option<usize>) -> f64 {
        if name != "long" && name != "total" {
            0.0
        } else if scope.is_none() {
            self.elsewhere_in(None) + self.elsewhere_short + self.elsewhere_unknown
        } else {
            self.elsewhere_in(scope)
        }
    }
    fn per(&self, x: f64) -> f64 {
        if self.pop > 0.0 {
            x / self.pop
        } else {
            0.0
        }
    }
    fn add_from(&mut self, other: &PackCounts) {
        self.pop += other.pop;
        for c in &other.cells {
            self.add(c.kind, c.part, c.scope, &c.bands);
        }
        (0..SCOPES.len()).for_each(|s| self.elsewhere[s] += other.elsewhere[s]);
        self.elsewhere_short += other.elsewhere_short;
        self.elsewhere_unknown += other.elsewhere_unknown;
        for (mine, theirs) in [(&mut self.elsewhere_by, &other.elsewhere_by), (&mut self.short_by, &other.short_by)] {
            for (c, v) in theirs {
                *mine.entry(c.clone()).or_default() += v;
            }
        }
        self.layer_commute_local += other.layer_commute_local;
        self.layer_everyday_local += other.layer_everyday_local;
    }
    fn to_json(&self) -> Value {
        let mut doc = json!({
            "id": self.id,
            "place": self.place,
            "country": self.country,
            "pop": self.pop.round(),
        });
        for (view, scope) in views() {
            let mut by_kind = serde_json::Map::new();
            let mut sums = serde_json::Map::new();
            for (name, _, f) in figures() {
                let v = self.sum(Self::in_view(scope, &*f));
                by_kind.insert(name.clone(), json!(v.iter().map(|&x| self.per(x)).collect::<Vec<_>>()));
                sums.insert(name.clone(), json!(self.per(v.iter().sum::<f64>() + self.unbanded(&name, scope))));
            }
            sums.insert("elsewhere".to_string(), json!(self.per(self.elsewhere_in(scope))));
            if scope.is_none() {
                sums.insert("elsewhere_short".to_string(), json!(self.per(self.elsewhere_short)));
                sums.insert("elsewhere_unknown".to_string(), json!(self.per(self.elsewhere_unknown)));
            }
            doc[view] = json!({ "per_resident": by_kind, "totals_per_resident": sums });
        }
        let per_country = |m: &BTreeMap<String, f64>| -> Value { m.iter().map(|(c, &v)| (c.clone(), json!(self.per(v)))).collect::<serde_json::Map<_, _>>().into() };
        doc["elsewhere_by_country"] = per_country(&self.elsewhere_by);
        doc["elsewhere_short_by_country"] = per_country(&self.short_by);
        doc
    }
    fn print_csv_rows(&self) {
        let place_s = self.place.map_or_else(String::new, |p| p.to_string());
        let row = |kind: &str, part: &str, scope: &str, band: &str, trips: f64| {
            println!("{},{place_s},{},{:.0},{kind},{part},{scope},{band},{trips:.3},{:.6}", self.id, self.country, self.pop, self.per(trips));
        };
        for c in &self.cells {
            for (b, &trips) in c.bands.iter().enumerate() {
                row(c.kind, c.part, SCOPES[c.scope], SURVEY_BAND_NAMES[b], trips);
            }
        }
        for (s, &scope) in SCOPES.iter().enumerate() {
            row("long", "elsewhere", scope, "none", self.elsewhere[s]);
        }
        row("long", "elsewhere", "short", "none", self.elsewhere_short);
        row("long", "elsewhere", "unknown", "none", self.elsewhere_unknown);
    }
    fn print_table(&self, day_name: &str) {
        for (view, scope) in views() {
            println!("{} {view} (pop {:.0}, day {day_name}; one-way trips/resident/day):", self.id, self.pop);
            print!("{:<15}", "kind");
            for name in SURVEY_BAND_NAMES {
                print!(" {:>8}", name);
            }
            println!(" {:>8}", "sum");
            for (name, label, f) in figures() {
                if name == "total" {
                    let mut lines = vec![("  elsewhere", self.elsewhere_in(scope))];
                    if scope.is_none() {
                        lines.extend([("  short", self.elsewhere_short), ("  unknown", self.elsewhere_unknown)]);
                    }
                    for (label, v) in lines {
                        println!("{:<15}{:>w$} {:>8.4}", label, "", self.per(v), w = 9 * N_SURVEY_BANDS);
                    }
                }
                print!("{:<15}", label);
                for x in self.sum(Self::in_view(scope, &*f)) {
                    print!(" {:>8.4}", self.per(x));
                }
                println!(" {:>8.4}", self.per(self.sum(Self::in_view(scope, &*f)).iter().sum::<f64>() + self.unbanded(&name, scope)));
            }
        }
    }
    fn print_stderr_check(&self) {
        let total = |f: &dyn Fn(&Cell) -> bool| -> f64 { self.sum(f).iter().sum() };
        let (cl, cc) = (total(&|c| c.kind == "commute" && c.part == "local"), total(&|c| c.kind == "commute" && c.part == "cross"));
        let el = total(&|c| c.kind != "commute" && c.kind != "long" && c.part == "local");
        let ec = total(&|c| c.kind != "commute" && c.kind != "long" && c.part == "cross");
        let (lg, intl) = (total(&|c| c.kind == "long"), total(&|c| c.scope == 1));
        let dep = self.dep.map_or_else(String::new, |[row, zones]| format!("; departures by row {row:.0}, by zones {zones:.0}"));
        eprintln!(
            "{}: pop {:.0}; commute local {:.0} (layer {:.0}), cross {:.0}; everyday local {:.0} (layer {:.0}), cross {:.0}; long {:.0} (elsewhere domestic {:.0}, international {:.0}, short {:.0}, unknown {:.0}{dep}); international {:.0}",
            self.id, self.pop, cl, self.layer_commute_local, cc, el, self.layer_everyday_local, ec, lg, self.elsewhere[0], self.elsewhere[1], self.elsewhere_short, self.elsewhere_unknown, intl
        );
    }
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

fn build_market(game_dir: &str, packs_dir: &str, ids: &[String], attractions: &[[f64; 3]]) -> Result<MarketCtx, String> {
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
    let world = intercity::world_json(&reg, &rows_by_id, attractions)?;
    let mut packs = MarketPacks::new(&world)?;
    for p in need {
        let nid = place_to_id.get(&p).ok_or_else(|| format!("place {p} has no pack id in registry"))?;
        let mp = format!("{packs_dir}/{nid}.market.json");
        let text = std::fs::read_to_string(&mp).map_err(|e| format!("missing market file {mp}: {e}"))?;
        packs.add(&text, &[])?;
    }
    let api = packs.market()?;
    Ok(MarketCtx { api, id_to_place, id_to_country })
}

/// T-5998: a place's elsewhere by destination country, from its pack's parts file at `path`.
fn elsewhere_split(api: &IntercityApi, place: usize, day: usize, path: &str) -> Result<ElsewhereSplit, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e} (make it with python pipeline/country_parts.py)"))?;
    let parts: CountryParts = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
    api.place_elsewhere_split(place, day, &parts)
}

fn count_local(id: &str, path: &str, day: usize, attractions_ll: &[[f64; 3]]) -> Result<PackCounts, String> {
    let (h, b) = pack::load_raw(path)?;
    let hv: Value = serde_json::from_str(&h).map_err(|e| e.to_string())?;
    let d = DemandApi::new(&h, &b)?;
    let mut out = PackCounts {
        id: id.to_owned(),
        country: hv["country"].as_str().unwrap_or("").to_owned(),
        pop: d.total_pop(),
        layer_commute_local: 2.0 * d.info()[2] * day_rate(day, WORK) as f64,
        ..Default::default()
    };
    // a pack's own commutes and outings stay in its one country
    out.add("commute", "local", 0, &d.commute_lengths(day));
    if h.contains("\"errand_jobs\"") {
        let attr = if attractions_ll.is_empty() {
            vec![]
        } else {
            let (lon0, lat0) = (hv["origin"]["lon"].as_f64().ok_or("no origin.lon")?, hv["origin"]["lat"].as_f64().ok_or("no origin.lat")?);
            pack::project_attractions(attractions_ll, lon0, lat0, f64::INFINITY)
        };
        let e = EverydayApi::beside_with(&d, &h, &b, &attr)?;
        for (k, bands) in e.outing_lengths(day).iter().enumerate() {
            out.add(KINDS[k], "local", 0, bands);
        }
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

/// `count(market, k)` for packs `0..n` on `threads` threads taking packs as they free up. Each thread
/// makes its own market with `market()` at its first pack (the market is not `Sync`; every thread's
/// is built from the same files) and counts each pack whole; the results come back in pack order,
/// so the output is the same on any number of threads.
fn count_all<M>(n: usize, threads: usize, market: &(dyn Fn() -> M + Sync), count: &(dyn Fn(&M, usize) -> PackCounts + Sync)) -> Vec<PackCounts> {
    let next = &AtomicUsize::new(0);
    let work = move || {
        let mut own: Option<M> = None;
        let mut got = vec![];
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break got;
            }
            got.push((k, count(own.get_or_insert_with(market), k)));
        }
    };
    let mut counted = std::thread::scope(|s| {
        let workers: Vec<_> = (1..threads.clamp(1, n.max(1))).map(|_| s.spawn(work)).collect();
        let mut counted = work();
        for w in workers {
            counted.extend(w.join().expect("a counting thread panicked"));
        }
        counted
    });
    counted.sort_by_key(|&(k, _)| k);
    counted.into_iter().map(|(_, c)| c).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut root = concat!(env!("CARGO_MANIFEST_DIR"), "/..").to_string();
    let mut packs_dir: Option<String> = None;
    let mut day_arg = "average".to_string();
    let mut fmt = "table";
    let mut no_market = false;
    let mut parts_dir: Option<String> = None;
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
            "--country-parts" => parts_dir = Some(next(&args, &mut i, "--country-parts")),
            a if a.starts_with("--") => {
                eprintln!("error: unknown argument {a}");
                std::process::exit(2);
            }
            a => inputs.push(a.to_string()),
        }
        i += 1;
    }
    if inputs.is_empty() || (no_market && parts_dir.is_some()) {
        eprintln!("usage: trip_bands [--root DIR] [--packs-dir DIR] [--day average|weekday|saturday|sunday] [--csv | --json] [--no-market | --country-parts DIR] PACK [PACK ...]");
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
    let market = || {
        (!no_market).then(|| {
            build_market(&game_dir, &packs_dir, &ids, &attractions).unwrap_or_else(|e| {
                eprintln!("error: market: {e}");
                std::process::exit(1);
            })
        })
    };
    let count = |market: &Option<MarketCtx>, k: usize| {
        let (id, path) = &specs[k];
        let mut counts = count_local(id, path, day, &attractions).unwrap_or_else(|e| panic!("{path}: {e}"));
        if let Some(mctx) = market {
            let place = *mctx.id_to_place.get(id).unwrap();
            counts.place = Some(place);
            if counts.country.is_empty() {
                if let Some(cc) = mctx.id_to_country.get(id) {
                    counts.country = cc.clone();
                }
            }
            let split = parts_dir.as_ref().map(|dir| elsewhere_split(&mctx.api, place, day, &format!("{dir}/{id}.json")).unwrap_or_else(|e| {
                eprintln!("error: {id}: {e}");
                std::process::exit(1);
            }));
            counts.add_market(&mctx.api.place_trip_bands(place, day), split.as_ref());
        }
        counts
    };
    let threads = std::env::var("OMP_NUM_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let results = count_all(specs.len(), threads, &market, &count);
    for r in &results {
        r.print_stderr_check();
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
            println!("pack,place,country,residents,kind,part,scope,band,trips,per_resident");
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

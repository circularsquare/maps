//! T-117: the regional market of longer trips and commutes between zones, on the common rail graph.
//!
//! T-377 (T-362 stage 3, docs/regional.md 5.1): one world market. Every registered zone is a
//! *place*; its part of the market is its own pack (`data/packs/<id>.market.json`, written by
//! pipeline/market_zones.py): its 600 m sites in its own frame, its 6 km zones and each zone's two
//! normalisers against the world field (ground and tail, notes/T-376.md). The registry carries a
//! row per place (the zones' sums, its centre, country, income and landmass, and the trips to each
//! place under `near_km`), so any pair of places has its trips with no pack open. A market here is
//! a *composition*: the world rows plus the packs of the places a worker has open; pairs are built
//! only between 6 km zones some station of its network serves, on one track component, on one
//! landmass or with air between them. T-378: air is a third mode between far places each with an
//! airport, by place (the same whatever the network); it is not built, has no capacity and loads
//! nothing.
//!
//! A pack in the old single-pack form (`sites` with a market column: the tests' fixtures) opens as
//! a closed world over its own zones with the ground curve alone.
use super::{
    api::{fare_x_usd, same_bits, FareInputs, scale_triples, DemandApi, Service, FARE_MIN_PER_USD, PEAK_HOUR_FACTOR, TO_HOME, TO_WORK},
    clock::now_ms,
    days::{lean_sign, load_factor, share_out, share_ret, tour_tilt, WEEKDAY},
    everyday::KIND_COUNT,
    kernel::*,
    network::PERIODS,
    pack::City,
    purpose::{count_crossing, everyday as everyday_purpose, kinds_crossing, Cross, LONGER, OUTWARD, RETURN, WORK},
};
use crate::shared::{
    frame::{Frame, EARTH_R},
    PERIOD_HOURS,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::cell::RefCell;
use std::rc::Rc;
use wasm_bindgen::prelude::*;

mod drives;
pub(crate) mod market_trip;
use drives::{Drive, Drives};

pub const SHARES: [f32; PERIODS] = super::purpose::LONGER_ROW.out;

/// T-377: the market's rule (pipeline/longhaul.json, notes/T-376.md), as the registry's
/// `market.rule` carries it. Departures a weekday per resident: ground `r x s`, tail
/// `rt x s x u^tho / u_mean_us`, each shared by its own normaliser; `s` the origin's income
/// factor (`inc^eps`), `u` its r5 cell's people over `u_ref_people`.
#[derive(Deserialize, Serialize, Clone, Debug)]
struct Rule {
    #[serde(rename = "R")]
    r: f64,
    #[serde(rename = "A")]
    a: f64,
    onset_km: [f64; 2],
    d0_km: f64,
    eps: f64,
    #[serde(rename = "G")]
    g: f64,
    #[serde(rename = "D1_km")]
    d1_km: f64,
    #[serde(rename = "TH")]
    th: f64,
    eps_t: f64,
    #[serde(rename = "THo")]
    tho: f64,
    tail_onset_km: [f64; 2],
    border_eps: f64,
    u_mean_us: f64,
    u_ref_people: f64,
    border: f64,
    #[serde(rename = "Rt")]
    rt: f64,
    near_km: f64,
    min_trips: f64,
    /// T-6732 (pipeline/market_pull.json): a resort destination place's far-part attraction times
    /// `exp(gamma x px)`, `px` its resort excess (its row's); `gamma` is `pull_gamma` within its
    /// country, `pull_gamma_x` across a border; none for residents of `pull_off`. Absent: none.
    #[serde(default)]
    pull_gamma: f64,
    #[serde(default)]
    pull_gamma_x: f64,
    #[serde(default)]
    pull_off: Vec<String>,
    /// T-6732: domestic long-trip levels `[kR, kT]` multiplying ground and far parts of domestic
    /// trips only (absent: `[1, 1]`, no scaling). Flattened from `pipeline/longhaul.json` by
    /// `market_zones.assign_places`.
    #[serde(default = "default_domestic")]
    domestic: [f64; 2],
    #[serde(default)]
    domestic_by_country: BTreeMap<String, [f64; 2]>,
    /// Countries in the open-border area (pipeline/longhaul.json); pairs of two member countries
    /// take at least `open_area_border`. Defaults from `pipeline/longhaul.json` so an older
    /// `registry.market.rule` that predates these fields keeps the 0.5 open-area floor.
    #[serde(default = "default_open_area")]
    open_area: Vec<String>,
    #[serde(default = "default_open_area_border")]
    open_area_border: f64,
    /// Optional per-country-pair ("A|B", alphabetical) long-trip border floors, overriding
    /// `open_area_border` when present.
    #[serde(default = "default_border_floors")]
    border_floors: BTreeMap<String, f64>,
}
#[derive(Deserialize)]
struct LonghaulDefaults {
    open_area: Vec<String>,
    open_area_border: f64,
    #[serde(default)]
    border_floors: BTreeMap<String, f64>,
}
fn longhaul_defaults() -> &'static LonghaulDefaults {
    static DEFAULTS: std::sync::OnceLock<LonghaulDefaults> = std::sync::OnceLock::new();
    DEFAULTS.get_or_init(|| serde_json::from_str(include_str!("../../../pipeline/longhaul.json")).expect("valid pipeline/longhaul.json"))
}
fn default_open_area() -> Vec<String> {
    longhaul_defaults().open_area.clone()
}
fn default_open_area_border() -> f64 {
    longhaul_defaults().open_area_border
}
fn default_border_floors() -> BTreeMap<String, f64> {
    longhaul_defaults().border_floors.clone()
}
fn default_domestic() -> [f64; 2] {
    [1., 1.]
}
impl Rule {
    /// A closed world's rule (the old single pack): the ground curve at the pack's trip rate, no
    /// tail, no border, one income.
    fn closed(rate: f64) -> Rule {
        Rule {
            r: rate,
            a: DECAY_A,
            onset_km: [ONSET_KM as f64, 2. * ONSET_KM as f64],
            d0_km: ONSET_KM as f64,
            eps: 0.,
            g: 0.7,
            d1_km: 171.,
            th: 0.,
            eps_t: 0.,
            tho: 0.,
            tail_onset_km: [300., 700.],
            border_eps: 0.,
            u_mean_us: 1.,
            u_ref_people: 1e5,
            border: 1.,
            rt: 0.,
            near_km: NEAR_KM,
            min_trips: MIN_TRIPS,
            pull_gamma: 0.,
            pull_gamma_x: 0.,
            pull_off: vec![],
            domestic: [1., 1.],
            domestic_by_country: BTreeMap::new(),
            open_area: vec![],
            open_area_border: 0.,
            border_floors: BTreeMap::new(),
        }
    }
    fn ok(&self) -> bool {
        let v = [self.r, self.a, self.d0_km, self.eps, self.g, self.d1_km, self.th, self.eps_t, self.tho, self.border_eps, self.u_mean_us, self.u_ref_people, self.border, self.rt, self.near_km, self.min_trips, self.pull_gamma, self.pull_gamma_x, self.open_area_border];
        v.iter()
            .chain(&self.onset_km)
            .chain(&self.tail_onset_km)
            .chain(&self.domestic)
            .chain(self.domestic_by_country.values().flatten())
            .chain(self.border_floors.values())
            .all(|x| x.is_finite() && *x >= 0.)
            && self.onset_km[1] > self.onset_km[0]
            && self.tail_onset_km[0] > 0.
            && self.tail_onset_km[1] > self.tail_onset_km[0]
            && self.u_mean_us > 0.
            && self.u_ref_people > 0.
    }
    /// T-6732: the domestic `[kR, kT]` levels for a resident of country `c`.
    #[inline(always)]
    fn domestic_of(&self, c: &str) -> [f64; 2] {
        self.domestic_by_country.get(c).copied().unwrap_or(self.domestic)
    }
    /// T-6732: the resort factor's gamma for a far trip from a resident of country `a` to a place in `b`; 0: none.
    fn pull_gamma_of(&self, a: &str, b: &str) -> f64 {
        if self.pull_off.iter().any(|c| c == a) {
            0.
        } else if a == b {
            self.pull_gamma
        } else {
            self.pull_gamma_x
        }
    }
    /// T-6732: the tail's share at `d` km: smoothstep `3x^2 - 2x^3` in log distance over `tail_onset_km`.
    #[inline(always)]
    fn tail_on(&self, d: f64) -> f64 {
        let [t0, t1] = self.tail_onset_km;
        if d <= t0 {
            0.
        } else if d >= t1 {
            1.
        } else {
            let x = (d / t0).ln() / (t1 / t0).ln();
            x * x * (3. - 2. * x)
        }
    }
    /// The ground curve at `d` km: the onset times `max(d, d0)^-A`, 0 under the onset. T-1603: where
    /// a tail runs it takes over across its own onset window, so the ground fades over it and is 0
    /// from its second bound.
    #[inline(always)]
    fn ground(&self, d: f64) -> f64 {
        let on = ((d - self.onset_km[0]) / (self.onset_km[1] - self.onset_km[0])).clamp(0., 1.);
        if on == 0. {
            return 0.;
        }
        let keep = if self.rt == 0. { 1. } else { 1. - self.tail_on(d) };
        if keep == 0. {
            0.
        } else {
            on * keep / d.max(self.d0_km).powf(self.a)
        }
    }
    /// The long-haul tail at `d` km: its onset times `max(d, D1)^-G`; 0 under the onset.
    #[inline(always)]
    fn tail(&self, d: f64) -> f64 {
        let on = self.tail_on(d);
        if on == 0. || self.rt == 0. {
            0.
        } else {
            on / d.max(self.d1_km).powf(self.g)
        }
    }
}
/// Per-country-pair long-trip border floor from `Rule`: `border_floors["A|B"]` when present,
/// else `open_area_border` when both countries belong to `open_area`, else 0.
fn pair_floor(rule: &Rule, a: &str, b: &str) -> f64 {
    if !rule.border_floors.is_empty() {
        let key = if a < b { format!("{a}|{b}") } else { format!("{b}|{a}") };
        if let Some(&f) = rule.border_floors.get(&key) {
            return f;
        }
    }
    if rule.open_area.iter().any(|c| c == a) && rule.open_area.iter().any(|c| c == b) {
        rule.open_area_border
    } else {
        0.
    }
}
/// The border factor from a place in country `a` with income `inc` to one in country `b`.
fn border_factor(rule: &Rule, a: &str, inc: f64, b: &str) -> f64 {
    let general = rule.border * inc.powf(rule.border_eps);
    if a == b {
        1.
    } else {
        pair_floor(rule, a, b).max(general)
    }
}
/// T-276: the onset, where the market takes over from the local layer's outings (0 at
/// `ONSET_KM`, 1 at twice it; everyday.rs tapers its outings by the complement).
pub const ONSET_KM: f32 = 25.;
/// T-276: the ground curve's power, fitted to NHTS 2017 (that fit script went in T-5976; its targets are
/// pipeline/survey_targets.json).
const DECAY_A: f64 = 2.37;
/// Pairs with fewer trips a day each way are dropped, both directions together.
const MIN_TRIPS: f64 = 0.01;
/// T-362 decision 6: places whose centres are nearer than this pair 6 km zone to 6 km zone;
/// farther ones place to place, spread inside each end.
const NEAR_KM: f64 = 250.;

/// A frame as the registry and the packs write it: `kind` "equirect" or "lcc", origin in degrees.
#[derive(Deserialize, Clone)]
struct PackFrame {
    kind: String,
    lon: f64,
    lat: f64,
}
fn make_frame(f: &PackFrame) -> Result<Frame, String> {
    if !f.lon.is_finite() || !f.lat.is_finite() || f.lat.abs() >= 90. {
        return Err("invalid market frame origin".into());
    }
    match f.kind.as_str() {
        "equirect" => Ok(Frame::equirect(f.lon, f.lat)),
        "lcc" => Ok(Frame::lcc(f.lon, f.lat)),
        k => Err(format!("unknown market frame {k:?}")),
    }
}

/// The old single pack: sites `[x, y, people, jobs, market]` in one frame (or one plane).
#[derive(Deserialize)]
struct LegacyPack {
    #[serde(default = "default_zone_m")]
    zone_m: f64,
    #[serde(default = "default_trip_rate")]
    trip_rate: f64,
    #[serde(default = "legacy_markets")]
    markets: Vec<String>,
    sites: Vec<[f64; 5]>,
    #[serde(default)]
    frame: Option<PackFrame>,
    #[serde(default)]
    site_park: Vec<f32>,
    #[serde(default)]
    commute_home: Vec<u32>,
    #[serde(default)]
    commute_work: Vec<u32>,
    #[serde(default)]
    commute_trips: Vec<f32>,
}
fn legacy_markets() -> Vec<String> {
    ["New York", "Philadelphia", "Trenton / Mercer County"].map(str::to_owned).to_vec()
}
fn default_zone_m() -> f64 {
    6000.
}
fn default_trip_rate() -> f64 {
    0.015
}
/// A place's part of the market (`data/packs/<id>.market.json`, pipeline/market_zones.py) as the
/// file has it; `ZoneIn` keeps it in less room.
#[derive(Deserialize, Default)]
struct ZoneRaw {
    place: usize,
    #[serde(default)]
    zone: String,
    frame: Option<PackFrame>,
    #[serde(default = "default_zone_m")]
    zone_m: f64,
    #[serde(default)]
    country: String,
    #[serde(default = "one")]
    inc: f64,
    #[serde(default)]
    road: i64,
    /// its 6 km zones' squares, and their ground and tail normalisers
    zones: Vec<[i32; 2]>,
    #[serde(default)]
    zone_ng: Vec<f64>,
    #[serde(default)]
    zone_nt: Vec<f64>,
    /// `[x, y, people, jobs, zone]`, x and y in `frame`
    sites: Vec<[f64; 5]>,
    #[serde(default)]
    site_park: Vec<f32>,
    /// people of each site's H3 r5 cell (the tail's density)
    #[serde(default)]
    cell_pop: Vec<f64>,
    /// T-3240: the place's pull excess (`Rule`'s pull)
    #[serde(default)]
    px: f64,
    /// T-7797: its nearby normaliser over the same sum with no border weights, over 0 and at most 1 (0: a
    /// file written before it)
    #[serde(default)]
    near_open: f64,
    /// T-3280: each 6 km zone's resort-town attraction in people (none where the pack holds no resort town)
    #[serde(default)]
    zone_tw: Vec<f64>,
    /// T-6048: the beta (market_tourism.json's) `zone_tw` was made with, which turns it back into visits a
    /// year; 0 in files written before it, whose resort towns then count as touristy no more than before
    #[serde(default)]
    tw_beta: f64,
    /// commutes from this place: home zone, work place, work zone (that place's own), commuters a day
    #[serde(default)]
    commute_home: Vec<u32>,
    #[serde(default)]
    commute_place: Vec<u32>,
    #[serde(default)]
    commute_work: Vec<u32>,
    #[serde(default)]
    commute_trips: Vec<f32>,
    /// T-1175: everyday outings from homes here across a zone line: home zone, activity place,
    /// activity zone (that place's own), purpose (`everyday` kind), outings a day and the share
    /// of them walking the whole way with no rail
    #[serde(default)]
    everyday_home: Vec<u32>,
    #[serde(default)]
    everyday_place: Vec<u32>,
    #[serde(default)]
    everyday_zone: Vec<u32>,
    #[serde(default)]
    everyday_kind: Vec<u8>,
    #[serde(default)]
    everyday_trips: Vec<f32>,
    #[serde(default)]
    everyday_walk: Vec<f32>,
    /// T-378: the airports its people fly from (longitude, latitude), and for each the places it
    /// has direct flights to (pipeline/market_zones.py)
    #[serde(default)]
    airports: Vec<[f64; 2]>,
    #[serde(default)]
    air_direct: Vec<Vec<u32>>,
    /// T-2213: each 6 km zone's land parts (part, share), most first, and the pack's parts
    #[serde(default)]
    zone_parts: Vec<Vec<(u32, f64)>>,
    #[serde(default)]
    parts: Option<PartsRaw>,
    /// T-2213: each site's part
    #[serde(default)]
    site_part: Vec<u32>,
}
/// T-2213: a pack's land parts (`parts` in its zone file): people, whether the part reaches the
/// grid's edge (joined beyond it to the rest of its world landmass), its world landmass.
#[derive(Deserialize, Default)]
struct PartsRaw {
    #[serde(default)]
    people: Vec<f64>,
    #[serde(default)]
    open: Vec<u8>,
    #[serde(default)]
    landmass: Vec<i64>,
}
/// T-2216: a zone on its pack's main part (the most people): its place's landmass (`road`).
const MAIN_LAND: i64 = i64::MIN;
/// T-2216 stage 2: each part's land. The pack's main part (most people) `MAIN_LAND`; another part
/// reaching the grid's edge, or on another world landmass than the main part's, that landmass; else
/// (an island the world's landmasses fold into the main one's, as Salamis into Greece's) its own
/// number, `local_land` of the part. None without a valid parts table.
fn part_lands(parts: Option<&PartsRaw>) -> Option<Vec<i64>> {
    let pt = parts.filter(|p| !p.people.is_empty() && p.open.len() == p.people.len() && p.landmass.len() == p.people.len())?;
    let main = (0..pt.people.len()).fold(0, |b, k| if pt.people[k] > pt.people[b] { k } else { b });
    Some((0..pt.people.len()).map(|p| if p == main { MAIN_LAND } else if pt.open[p] != 0 || pt.landmass[p] != pt.landmass[main] { pt.landmass[p] } else { local_land(p) }).collect())
}
/// Each zone's land (`Zone::land`): its main part's (`zone_parts[z][0]`, `part_lands`).
fn zone_lands(zone_parts: &[Vec<(u32, f64)>], lands: Option<&[i64]>, nz: usize) -> Vec<i64> {
    let Some(lands) = lands else { return vec![MAIN_LAND; nz] };
    (0..nz).map(|z| zone_parts.get(z).and_then(|v| v.first()).and_then(|&(p, _)| lands.get(p as usize).copied()).unwrap_or(MAIN_LAND)).collect()
}
/// A part's own land number within its pack; `Zone::land` makes it its place's.
fn local_land(part: usize) -> i64 {
    -1 - part as i64
}
fn one() -> f64 {
    1.
}
/// A column of numbers kept as 4 bytes each when every one is exact so (a float32, or whole
/// thousandths, as the packs write people and jobs), else as they came (T-1559).
enum Col {
    F32(Vec<f32>),
    Milli(Vec<u32>),
    F64(Vec<f64>),
}
impl Col {
    fn of(v: Vec<f64>) -> Col {
        if v.iter().all(|&x| (x as f32) as f64 == x) {
            return Col::F32(v.iter().map(|&x| x as f32).collect());
        }
        let milli = |x: f64| {
            let k = (x * 1000.).round();
            (x.is_sign_positive() && k <= u32::MAX as f64 && k / 1000. == x).then_some(k as u32)
        };
        if let Some(k) = v.iter().map(|&x| milli(x)).collect::<Option<Vec<u32>>>() {
            return Col::Milli(k);
        }
        Col::F64(v)
    }
    fn len(&self) -> usize {
        match self {
            Col::F32(v) => v.len(),
            Col::Milli(v) => v.len(),
            Col::F64(v) => v.len(),
        }
    }
    /// The number, as the file gave it; `None` past the end.
    #[inline]
    fn at(&self, i: usize) -> Option<f64> {
        match self {
            Col::F32(v) => v.get(i).map(|&x| x as f64),
            Col::Milli(v) => v.get(i).map(|&k| k as f64 / 1000.),
            Col::F64(v) => v.get(i).copied(),
        }
    }
    fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.len()).map(|i| self.at(i).unwrap())
    }
}
/// A column of indices kept in 2 bytes each when they fit (T-1559).
enum Ix {
    U16(Vec<u16>),
    U32(Vec<u32>),
}
impl Ix {
    fn of(v: Vec<u32>) -> Ix {
        if v.iter().all(|&x| x <= u16::MAX as u32) {
            Ix::U16(v.iter().map(|&x| x as u16).collect())
        } else {
            Ix::U32(v)
        }
    }
    fn len(&self) -> usize {
        match self {
            Ix::U16(v) => v.len(),
            Ix::U32(v) => v.len(),
        }
    }
    #[inline]
    fn at(&self, i: usize) -> u32 {
        match self {
            Ix::U16(v) => v[i] as u32,
            Ix::U32(v) => v[i],
        }
    }
}
/// A place's sites: `[x, y, people, jobs, zone]` of the file, x and y as the float32 the
/// composition reads, the zone as its index (`u32::MAX` where the file's is not one).
struct Sites {
    x: Vec<f32>,
    y: Vec<f32>,
    pop: Col,
    jobs: Col,
    zone: Ix,
}
impl Sites {
    fn len(&self) -> usize {
        self.x.len()
    }
    /// Site `i`: x, y, people, jobs, zone.
    #[inline]
    fn at(&self, i: usize) -> (f32, f32, f64, f64, u32) {
        (self.x[i], self.y[i], self.pop.at(i).unwrap(), self.jobs.at(i).unwrap(), self.zone.at(i))
    }
}
/// A place's part of the market as the composition reads it: `ZoneRaw`, its long arrays in 2 or 4
/// bytes an entry (T-1559). Everything read from them is the number the file gave, to the bit.
#[derive(Deserialize)]
#[serde(from = "ZoneRaw")]
struct ZoneIn {
    place: usize,
    zone: String,
    frame: Option<PackFrame>,
    zone_m: f64,
    country: String,
    inc: f64,
    road: i64,
    zones: Vec<[i32; 2]>,
    zone_ng: Vec<f64>,
    zone_nt: Vec<f64>,
    sites: Sites,
    site_park: Vec<f32>,
    cell_pop: Col,
    px: f64,
    near_open: f64,
    zone_tw: Vec<f64>,
    tw_beta: f64,
    commute_home: Ix,
    commute_place: Ix,
    commute_work: Ix,
    commute_trips: Vec<f32>,
    everyday_home: Ix,
    everyday_place: Ix,
    everyday_zone: Ix,
    everyday_kind: Vec<u8>,
    everyday_trips: Vec<f32>,
    everyday_walk: Vec<f32>,
    airports: Vec<[f64; 2]>,
    air_direct: Vec<Vec<u32>>,
    /// T-2216: each zone's land (`zone_lands`), the parts' own numbers not yet its place's
    zone_land: Vec<i64>,
    /// T-2216: each site's land as `zone_land`; empty when every site is on the main part
    site_land: Vec<i64>,
}
/// A vector with no spare room (parsing grows each by doubling).
fn tight<T>(mut v: Vec<T>) -> Vec<T> {
    v.shrink_to_fit();
    v
}
impl From<ZoneRaw> for ZoneIn {
    fn from(z: ZoneRaw) -> ZoneIn {
        let site_zone = |v: f64| if v >= 0. && v.fract() == 0. && v < u32::MAX as f64 { v as u32 } else { u32::MAX };
        let sites = Sites {
            x: z.sites.iter().map(|s| s[0] as f32).collect(),
            y: z.sites.iter().map(|s| s[1] as f32).collect(),
            pop: Col::of(z.sites.iter().map(|s| s[2]).collect()),
            jobs: Col::of(z.sites.iter().map(|s| s[3]).collect()),
            zone: Ix::of(z.sites.iter().map(|s| site_zone(s[4])).collect()),
        };
        let lands = part_lands(z.parts.as_ref());
        let zone_land = zone_lands(&z.zone_parts, lands.as_deref(), z.zones.len());
        let site_land = match &lands {
            Some(l) if z.site_part.len() == z.sites.len() && z.site_part.iter().any(|&p| l.get(p as usize).is_some_and(|&x| x != MAIN_LAND)) => {
                z.site_part.iter().map(|&p| l.get(p as usize).copied().unwrap_or(MAIN_LAND)).collect()
            }
            _ => vec![],
        };
        ZoneIn {
            place: z.place,
            zone: z.zone,
            frame: z.frame,
            zone_m: z.zone_m,
            country: z.country,
            inc: z.inc,
            road: z.road,
            zones: tight(z.zones),
            zone_ng: z.zone_ng,
            zone_nt: z.zone_nt,
            sites,
            site_park: tight(z.site_park),
            cell_pop: Col::of(z.cell_pop),
            px: z.px,
            near_open: z.near_open,
            zone_tw: z.zone_tw,
            tw_beta: z.tw_beta,
            commute_home: Ix::of(z.commute_home),
            commute_place: Ix::of(z.commute_place),
            commute_work: Ix::of(z.commute_work),
            commute_trips: tight(z.commute_trips),
            everyday_home: Ix::of(z.everyday_home),
            everyday_place: Ix::of(z.everyday_place),
            everyday_zone: Ix::of(z.everyday_zone),
            everyday_kind: tight(z.everyday_kind),
            everyday_trips: tight(z.everyday_trips),
            everyday_walk: tight(z.everyday_walk),
            airports: z.airports,
            air_direct: z.air_direct,
            zone_land,
            site_land,
        }
    }
}
/// A place's market row (app/src/game/market-rows.json, T-776), written by `bin/market_pack.rs`.
#[derive(Deserialize, Serialize, Clone, Debug, PartialEq)]
pub struct Row {
    place: usize,
    #[serde(default)]
    zone: String,
    lon: f64,
    lat: f64,
    country: String,
    inc: f64,
    road: i64,
    /// people times ground and tail departures over their normalisers (`sum O/N`), attraction for
    /// each (ground, tail), people, 6 km zones
    g: f64,
    t: f64,
    a: f64,
    ta: f64,
    pop: f64,
    zones: u32,
    /// trips a day each way to each place under `near_km` (itself included)
    #[serde(default)]
    near: Vec<(u32, f64)>,
    /// commuters a day from here to each other place
    #[serde(default)]
    commute: Vec<(u32, f64)>,
    /// T-378: per airport its people fly from, the drive there in minutes (people-weighted over
    /// its zones) and the places it flies to directly; and a car's parking here (perceived
    /// minutes, attraction-weighted)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    air: Vec<(f64, Vec<u32>)>,
    #[serde(default)]
    park: f64,
    /// T-3240: its pull excess (`Rule`'s pull); absent: 0
    #[serde(default, skip_serializing_if = "is_zero")]
    px: f64,
    /// T-7797: its zone file's `near_open`; absent where the file has none
    #[serde(default, skip_serializing_if = "is_zero")]
    near_open: f64,
    /// T-1277: perceived minutes a fare dollar costs people leaving here (the app adds it to the
    /// row from its country's income, game/income.ts); 0 or absent: `FARE_MIN_PER_USD`. Never
    /// written to market-rows.json
    #[serde(default, skip_serializing_if = "is_zero")]
    fw: f64,
    /// T-1521: what a car costs to run a km of road leaving here, US$ (the app adds it from the
    /// country's fuel and tolls, game/income.ts); 0 or absent: `CAR_USD_PER_KM`. Never written to
    /// market-rows.json
    #[serde(default, skip_serializing_if = "is_zero")]
    cu: f64,
    /// T-1431: its people's income groups as the app gives them (game/income.ts, never written to
    /// market-rows.json): per group its share of the longer trips and the factor on `fw` its riders
    /// weigh every mode's money at, up to `GROUPS` pairs; absent: one group at `fw`
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    fg: Vec<f64>,
}
fn is_zero(v: &f64) -> bool {
    *v == 0.
}
/// The world: the output frame (positions the app reads), the rule, the place count and the rows.
#[derive(Deserialize, Clone)]
struct WorldIn {
    frame: PackFrame,
    rule: Rule,
    places: usize,
    #[serde(default)]
    rows: Option<Vec<Row>>,
    /// T-4634: the country pairs closed to long trips ("AM|AZ"; game/cities.ts `CLOSED_BORDERS`), before the
    /// attractions so the corridor file's key (`world_key`) holds them
    #[serde(default)]
    closed: Vec<String>,
    /// T-1374: the world's attractions as the app gives them (attractions.json): longitude,
    /// latitude, visitors a year
    #[serde(default)]
    attractions: Vec<[f64; 3]>,
}
#[derive(Deserialize)]
struct ComposeIn {
    world: WorldIn,
    zones: Vec<ZoneIn>,
}

/// A place: its row's numbers as the pair formula reads them.
#[derive(Clone, Default)]
struct Place {
    has: bool,
    open: bool,
    /// its centre on the unit sphere (ground), and in the output frame
    u: [f64; 3],
    x: f32,
    y: f32,
    lon: f64,
    lat: f64,
    country: u32,
    inc: f64,
    road: i64,
    /// its row's `g`, `t`, `a` and `ta`, read through `pair_rates`
    rate_g: f64,
    rate_t: f64,
    draw_a: f64,
    draw_ta: f64,
    pop: f64,
    zones: u32,
    off: u32,
    zone: String,
    air: Vec<(f64, Vec<u32>)>,
    park: f64,
    /// its row's `fw` (0: `FARE_MIN_PER_USD`)
    fw: f64,
    /// its row's `cu` (0: `CAR_USD_PER_KM`)
    cu: f64,
    /// T-1431: its income groups (share of the longer trips, factor on `fw`), the first `ng`;
    /// none: one group at `fw`
    gr: [(f32, f32); GROUPS],
    ng: u8,
    /// T-1374: how touristy it is (`touristy`), 0 with no pack open
    tour: f32,
    /// T-3240: its pull excess (its row's or pack's)
    px: f64,
    /// T-7797: its row's or pack's `near_open` (0: none)
    near_open: f64,
}
/// T-1431: the most income groups a place's travellers come in.
pub const GROUPS: usize = 3;
const ONE_GROUP: [(f32, f32); 1] = [(1., 1.)];
/// What a zone or place brings to its longer trips with one other: what its people leave at for nearby (`g`)
/// and faraway trips (`t`), and what it draws of each (`a`, `ta`).
#[derive(Clone, Copy, Default)]
struct PairRates {
    g: f64,
    t: f64,
    a: f64,
    ta: f64,
}
impl PairRates {
    /// The stored numbers as a pair takes them, `home`: within one country (`PairRule::home`). Every trip
    /// figure reads them here, so a rate that differs by pair is set in one place; app/src/game/marketRule.ts
    /// `pairRates` is the same.
    #[inline(always)]
    fn of(_home: bool, g: f64, t: f64, a: f64, ta: f64) -> PairRates {
        PairRates { g, t, a, ta }
    }
    fn plus(self, o: PairRates) -> PairRates {
        PairRates { g: self.g + o.g, t: self.t + o.t, a: self.a + o.a, ta: self.ta + o.ta }
    }
    /// The share of `whole`'s nearby trips, leaving and arriving, that these are.
    fn share_in(&self, whole: &PairRates) -> f64 {
        0.5 * (if whole.g > 0. { self.g / whole.g } else { 0. } + if whole.a > 0. { self.a / whole.a } else { 0. })
    }
}
impl Place {
    #[inline(always)]
    fn pair_rates(&self, home: bool) -> PairRates {
        PairRates::of(home, self.rate_g, self.rate_t, self.draw_a, self.draw_ta)
    }
    /// Perceived minutes a dollar costs a rider of average income leaving here.
    fn w(&self) -> f32 {
        if self.fw > 0. { self.fw as f32 } else { FARE_MIN_PER_USD }
    }
    /// What a car costs to run a km of road from here, US$.
    fn car_usd(&self) -> f32 {
        if self.cu > 0. { self.cu as f32 } else { CAR_USD_PER_KM }
    }
    /// Its income groups: each one's share of the longer trips and the factor on `w` its riders
    /// weigh money at.
    fn groups(&self) -> &[(f32, f32)] {
        if self.ng == 0 { &ONE_GROUP } else { &self.gr[..self.ng as usize] }
    }
    /// T-1902: perceived minutes a dollar costs its longer trips' travellers on average (`w` times
    /// the groups' trip weighted factor), what the trip explorer prices the car and plane at.
    fn trip_w(&self) -> f32 {
        self.w() * self.groups().iter().map(|g| g.0 * g.1).sum::<f32>()
    }
}
/// T-1431: a row's `fg` as a place keeps it: the shares made to add up to 1; none for no groups.
fn income_groups(fg: &[f64]) -> Result<([(f32, f32); GROUPS], u8), String> {
    let mut gr = [(0f32, 1f32); GROUPS];
    if fg.is_empty() {
        return Ok((gr, 0));
    }
    let n = fg.len() / 2;
    let sum: f64 = fg.iter().step_by(2).sum();
    if fg.len() % 2 != 0 || n > GROUPS || fg.iter().any(|v| !v.is_finite() || *v < 0.) || fg.iter().skip(1).step_by(2).any(|&f| f <= 0.) || sum <= 0. {
        return Err("invalid market row income groups".into());
    }
    for (k, g) in gr.iter_mut().enumerate().take(n) {
        *g = ((fg[2 * k] / sum) as f32, fg[2 * k + 1] as f32);
    }
    Ok((gr, n as u8))
}
/// A mode's cost in minutes and in dollars, the dollars at the rider's minutes a dollar (T-1431:
/// every mode at the same weight for a given rider).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Cost {
    min: f32,
    usd: f32,
}
impl Cost {
    const NONE: Cost = Cost { min: f32::INFINITY, usd: 0. };
    #[inline(always)]
    fn at(self, w: f32) -> f32 {
        self.min + self.usd * w
    }
    fn plus(self, o: Cost) -> Cost {
        Cost { min: self.min + o.min, usd: self.usd + o.usd }
    }
    fn is_some(self) -> bool {
        self.min.is_finite()
    }
}
/// Per ordered pair of places: the border factor, the tail's income factor, near or not, and
/// the distance between their centres; T-378: whether a car can make the trip, the share of the
/// trips not by rail that fly (over the first place's income groups, T-1431), and the flight by
/// the best pair of airports (`Cost::NONE` with none).
#[derive(Clone, Copy, Default)]
struct PairRule {
    /// Ground and far pair factors: `[kR, kT]` within a country, the border factor `(b, b)` across one.
    bg: f64,
    bt: f64,
    rel: f64,
    /// T-6732: the second place's resort factor on far trips from the first, less 1 (0: none)
    pull: f64,
    /// both places in one country
    home: bool,
    near: bool,
    km: f64,
    car: bool,
    air: f32,
    fl: Cost,
    /// the car's cost for water it is carried over (`crossing_cost`, a ferry)
    cross: Cost,
    /// T-279: the routed drive's minutes and road km over the rule's (`Drive`)
    rt: f32,
    rk: f32,
    /// T-1521: the car's running cost a km of road, US$, the two places' mean (0: `CAR_USD_PER_KM`)
    cu: f32,
}
/// T-1431: the modes but rail of one zone pair for one rider: the reference mode's perceived minutes
/// (the car's, or with no car the plane's), the weight of every mode but rail against it, the
/// share of those trips that fly, and the car's minutes, which set the choice's scale (T-495) even
/// where no car goes.
#[derive(Clone, Copy, Debug)]
struct Alt {
    drive: f32,
    rest: f32,
    air: f32,
    car: f32,
}
impl Alt {
    /// The modes but rail as one cost, perceived minutes: the cost whose `long_weight` is theirs
    /// together (T-1902: what rail is weighed against).
    fn others(&self) -> f64 {
        self.drive as f64 * (self.rest as f64).powf(-1. / LONG_POWER)
    }
}
/// T-5573: how steeply a longer trip (visits, business, leisure) favours its cheapest mode: each of
/// train, car and plane weighs 1 / (its perceived cost)^`LONG_POWER` and takes its weight over the
/// sum, the city trips' rail-or-car curve (`Params::ratio_share`, power 3) for any number of modes.
/// 8 fits the published corridors and a slow line's few riders (notes/T-5573-stage1.md);
/// app/src/game/marketRule.ts holds the same number.
pub(crate) const LONG_POWER: f64 = 8.;
/// T-5573: the weight of a mode costing `c` perceived minutes against one costing `against` (whose
/// weight is 1), `(against / c)^LONG_POWER`, held within e^±80 as the logit it replaced was.
#[inline]
fn long_weight(c: f32, against: f32) -> f64 {
    ((against as f64 / c.max(0.01) as f64).ln() * LONG_POWER).clamp(-80., 80.).exp()
}
thread_local! {
    /// T-2216: tests turn the island rule off on their own thread, to compare the solve without it
    /// (pairs with no car and no plane then never solved, commutes across water on the ratio curve).
    pub(super) static ISLANDS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// T-2216 stage 2: tests turn the zones' own lands off (every zone on its place's landmass, as
    /// stage 1), to compare.
    pub(super) static ZONE_LANDS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// T-2216: whether pairs on two landmasses with no plane are solved by `bound_share` (always, but
/// in a test that turned it off).
#[inline]
fn islands() -> bool {
    !(cfg!(test) && ISLANDS_OFF.with(|c| c.get()))
}
/// T-2216 stage 2: whether a zone off its pack's main land has no car to the rest (always, but in a
/// test that turned it or the island rule off).
#[inline]
fn zone_lands_on() -> bool {
    islands() && !(cfg!(test) && ZONE_LANDS_OFF.with(|c| c.get()))
}
impl PairRule {
    /// A car or a plane to compete with.
    fn has_alt(&self) -> bool {
        self.car || self.fl.is_some()
    }
    /// T-2216: no car and no plane: rail is the only way, its share `Params::bound_share` against
    /// a drive over a bridge that is not there (`alt`'s car), the rest no way at all.
    fn bounded(&self) -> bool {
        !self.has_alt()
    }
    /// A pair the solve may build: any, with a car, a plane or neither (T-2216).
    fn solved(&self) -> bool {
        islands() || self.has_alt()
    }
    /// A longer trip's car over a zone pair of this place pair, `d` km apart, to parking `park`.
    fn car_cost(&self, d: f32, park: f32) -> Cost {
        self.zone_car(d, park, (self.rt, self.rk))
    }
    /// `car_cost` with the zone pair's own routed ratios (`Market::zone_ratios`).
    fn zone_car(&self, d: f32, park: f32, (rt, rk): (f32, f32)) -> Cost {
        routed_car(d, park, rt, rk, if self.cu > 0. { self.cu } else { CAR_USD_PER_KM }).plus(self.cross)
    }
    /// The car the place pair's split is decided on: centre to centre, the two places' mean parking.
    fn split_car(&self, p: &Place, q: &Place) -> Cost {
        self.car_cost(self.km as f32, (0.5 * (p.park + q.park)) as f32)
    }
    /// The modes but rail for a rider weighing a dollar at `w` minutes, over a zone pair whose car
    /// costs `car` (`car_cost`), the split's car being `split` (`split_car`).
    /// The plane is weighed against the place pair's car (`split`), so the stored plane-or-car split
    /// (`flown`) is the same for every zone pair of the two places.
    fn alt(&self, car: Cost, split: Cost, w: f32) -> Alt {
        let car_m = car.at(w);
        match (self.car, self.fl.is_some()) {
            (true, true) => {
                let v = long_weight(self.fl.at(w), split.at(w)) as f32;
                Alt { drive: car_m, rest: 1. + v, air: v / (1. + v), car: car_m }
            }
            (false, true) => Alt { drive: self.fl.at(w), rest: 1., air: 1., car: car_m },
            _ => Alt { drive: car_m, rest: 1., air: 0., car: car_m },
        }
    }
    /// Rail's share of a longer trip whose rail costs `rail` perceived minutes, the other modes `alt`
    /// (`alt`): with no car and no plane `Params::bound_share` (T-2216), else rail's weight over all
    /// the modes' (`long_weight`).
    fn rail_share(&self, alt: &Alt, rail: f32, mp: &Params) -> f64 {
        if self.bounded() {
            return mp.bound_share(rail, alt.car, 0., 1.) as f64;
        }
        let v = long_weight(rail, alt.drive);
        v / (alt.rest as f64 + v)
    }
    /// The share of the trips not by rail from place `p` to `q` that fly, over `p`'s income groups
    /// by their trips (T-1431).
    fn flown(&self, p: &Place, q: &Place) -> f32 {
        let (split, w) = (self.split_car(p, q), p.w());
        p.groups().iter().map(|&(t, f)| t * self.alt(split, split, w * f).air).sum()
    }
    /// The reference mode's perceived minutes between the two places for a rider of average income
    /// from the first (the car's centre to centre, or with no car the plane's).
    fn refm(&self, p: &Place, q: &Place) -> f32 {
        let (split, w) = (self.split_car(p, q), p.w());
        if !self.car && self.fl.is_some() { self.fl.at(w) } else { split.at(w) }
    }
}
/// The ordered pair (i, j)'s rule (`PairRule`) as far as its trips go, its modes left out.
#[inline]
fn pair_trip_rule(places: &[Place], countries: &[String], rule: &Rule, borders: &Borders, ground: bool, i: usize, j: usize) -> PairRule {
    let (p, q) = (&places[i], &places[j]);
    let km = if i == j {
        0.
    } else if ground {
        chord_km(&p.u, &q.u)
    } else {
        ((p.x - q.x).hypot(p.y - q.y) / 1000.) as f64
    };
    let (pc, qc) = (&countries[p.country as usize], &countries[q.country as usize]);
    let home = p.country == q.country;
    let (bg, bt) = if home {
        let [kr, kt] = rule.domestic_of(pc);
        (kr, kt)
    } else {
        let b = borders.long_b(border_factor(rule, pc, p.inc, qc), p.country, q.country);
        (b, b)
    };
    let rel = if p.inc > 0. { (q.inc / p.inc).min(1.).powf(rule.eps_t) } else { 1. };
    let pull = if q.px > 0. { (rule.pull_gamma_of(pc, qc) * q.px).exp_m1() } else { 0. };
    PairRule { bg, bt, rel, pull, home, near: km < rule.near_km, km, ..PairRule::default() }
}
/// The ordered pair (i, j)'s rule (`PairRule`).
#[allow(clippy::too_many_arguments)]
fn pair_rule(places: &[Place], countries: &[String], rule: &Rule, borders: &Borders, ground: bool, drives: &Drives, i: usize, j: usize) -> PairRule {
    let r = pair_trip_rule(places, countries, rule, borders, ground, i, j);
    pair_mode_rule(places, countries, drives, i, j, r.near, r.km, r)
}
/// `pair_rule`'s modes for the ordered pair (i, j), near or not, `km` apart, into `r`: whether a car
/// can go, the flight, the crossings, the routed drive, and the share of the trips not by rail that
/// fly, over i's income groups by their trips (T-1431).
#[inline]
#[allow(clippy::too_many_arguments)]
fn pair_mode_rule(places: &[Place], countries: &[String], drives: &Drives, i: usize, j: usize, near: bool, km: f64, r: PairRule) -> PairRule {
    let (p, q) = (&places[i], &places[j]);
    // (the airports' direct places are sorted)
    let direct = |x: usize, y: usize| p.air[x].1.binary_search(&(j as u32)).is_ok() || q.air[y].1.binary_search(&(i as u32)).is_ok();
    let mut r = pair_ways(places, countries, drives, i, j, near, km, r, direct);
    r.air = r.flown(p, q);
    r
}
/// `pair_mode_rule` but the share that flies: the car, the flight, the crossings, the routed drive
/// and the car's running cost, each the same both ways to the bit (T-1849), so a corridor works
/// them out once for its two ways. `direct(x, y)`: whether i's airport x and j's airport y have a
/// direct flight between them.
#[inline]
#[allow(clippy::too_many_arguments)]
fn pair_ways(places: &[Place], countries: &[String], drives: &Drives, i: usize, j: usize, near: bool, km: f64, mut r: PairRule, direct: impl Fn(usize, usize) -> bool) -> PairRule {
    let (p, q) = (&places[i], &places[j]);
    // T-378: a car within a landmass; a plane between far places each with an airport;
    // both by place, the same whoever builds what (very far pairs coarse, T-362)
    r.car = p.road == q.road;
    // the best pair of airports: the drives to them, and a direct flight or a change (the fare is
    // the same for every pair, so the least minutes)
    r.fl = Cost::NONE;
    if i != j && !near {
        for (kx, (x, _)) in p.air.iter().enumerate() {
            for (ky, (y, _)) in q.air.iter().enumerate() {
                let c = air_cost(km, x + y, direct(kx, ky));
                if c.min < r.fl.min {
                    r.fl = c;
                }
            }
        }
    }
    let d = if r.car { drives.get(i, j) } else { Drive::RULE };
    r.cross = if r.car && i != j { crossing_cost((&countries[p.country as usize], p.lon, p.lat), (&countries[q.country as usize], q.lon, q.lat)).plus(d.ferry_cost()) } else { Cost::default() };
    (r.rt, r.rk) = (d.rt, d.rk);
    r.cu = 0.5 * (p.car_usd() + q.car_usd());
    r
}
struct Zone {
    /// centre in the output frame, and on the unit sphere (zeros in a plane pack)
    x: f32,
    y: f32,
    u: [f64; 3],
    /// people; people plus twice the jobs and the jobs (the shares a site takes of the zone)
    pop: f64,
    w_attr: f64,
    jobs: f64,
    /// people over the normalisers (ground, tail) and attraction (ground, tail), read through `pair_rates`
    rate_g: f64,
    rate_t: f64,
    draw_a: f64,
    draw_ta: f64,
    place: usize,
    /// parking for a car arriving here, perceived minutes (its sites' `site_park`, jobs-weighted)
    park: f32,
    gid: u32,
    /// T-1374: how touristy it is (`touristy`)
    tour: f32,
    /// T-2216 stage 2: its land (`zone_lands`): `MAIN_LAND` (its place's `road`), a world landmass,
    /// or an island of its pack's own (`place_land`); two zones on two lands have no car between them
    land: i64,
    /// T-4721: its streets where its commutes and outings across a zone line start or end
    streets: Streets,
}
impl Zone {
    #[inline(always)]
    fn pair_rates(&self, home: bool) -> PairRates {
        PairRates::of(home, self.rate_g, self.rate_t, self.draw_a, self.draw_ta)
    }
}
/// T-4721: a 6 km zone's streets where its commutes and everyday outings across a zone line start or
/// end, as the local car meets them (`Params::place_min_per_km`: minutes a km on local streets, on
/// main roads): the mean over its sites, each at its 2 km ride zone's homes and jobs per km² of land
/// (`ride_zones`), weighted as the access lists weigh the sites (`set_access`): by people at the home
/// end, by jobs at a commute's work end, by attraction (people plus twice the jobs) at an outing's
/// activity end.
#[derive(Clone, Copy, Default, Debug)]
struct Streets {
    home: (f32, f32),
    work: (f32, f32),
    visit: (f32, f32),
}
/// T-2216: a pack's own island (`local_land`) as a number no other place's island or any world
/// landmass has.
fn place_land(place: usize, local: i64) -> i64 {
    -(1i64 << 40) - ((place as i64) << 16) + local
}
/// One place's sites, in its pack's frame: the access search and the rides work in its plane.
struct Group {
    frame: Option<Frame>,
    /// global site indices `lo..lo + city.len()`
    lo: usize,
    city: City,
    kz: Zones,
    kplace: Vec<(usize, f32, f32)>,
}
/// T-2216 stage 3: how much of each corridor's longer trips (and of each place's own row) is between
/// zones on two lands with no car between them, though the two places have one (`Market::apart`).
#[derive(Default)]
struct Apart {
    /// by corridor, the share of the longer trips
    cross: HashMap<u32, f32>,
    /// by place, the share of its own row's trips between zones, as the book keeps it
    own: HashMap<u32, f32>,
}
/// The market's own data, shared (`Rc`) by every market `beside` it (T-409).
struct Market {
    /// T-2216 stage 3: `apart`, worked out when first asked
    apart: std::cell::OnceCell<Apart>,
    /// T-1431: some place's riders come in income groups (their fares then need `pair_km`)
    grouped: bool,
    rule: Rule,
    /// zone distances on the sphere; false: a plane pack (straight in its plane)
    ground: bool,
    /// stations come as longitude and latitude (`set_network_ll`), else in the pack's plane
    world: bool,
    /// rows from the world (1) or derived at opening (0)
    from_rows: bool,
    anchor: Option<Frame>,
    places: Vec<Place>,
    countries: Vec<String>,
    /// T-1204: the pair rules of the open places (every pair of places was 300 MB a worker)
    rules: Rules,
    /// T-279: the routed drives between places
    drives: Rc<Drives>,
    /// T-4632, T-4634: the factors by country pair beyond the rule's (`borders.rs`)
    borders: Borders,
    near: HashMap<(u32, u32), f64>,
    zones: Vec<Zone>,
    n_gid: usize,
    gid_place: Vec<u32>,
    comp_of_gid: Vec<u32>,
    groups: Vec<Group>,
    cell_zone: Vec<usize>,
    /// T-2216 stage 2: the sites off their pack's main part (global site, index into `land_codes`,
    /// as `Zone::land`), ascending; every other site is on its place's landmass
    site_land: Vec<(u32, u32)>,
    land_codes: Vec<i64>,
    site_key: SiteKeys,
    /// commutes: home zone (here), work zone (global id), commuters a day; by home zone and by
    /// work zone (only those open), CSR
    commutes: Vec<(u32, u32, f32)>,
    c_home: (Vec<u32>, Vec<u32>),
    c_work: (Vec<u32>, Vec<u32>),
    /// T-1175: everyday outings across a zone line, by home zone (here), activity zone (global
    /// id) and purpose
    everyday: Vec<EPair>,
    /// `everyday` indices by home zone and by activity zone (only those open), CSR
    e_home: (Vec<u32>, Vec<u32>),
    e_act: (Vec<u32>, Vec<u32>),
    /// per kind: the pairs' outings a day and the part walking with no rail
    e_base: [(f64, f64); KIND_COUNT],
    /// T-1204: the place pairs' figures no network changes, shared by every composition of a
    /// world with rows (`MarketPacks`)
    cw: Rc<Corridors>,
}
/// Each 600 m square's first site (global index), the squares (x, y, place) in order, searched by
/// bisection on keys worked out from the sites (`Market::site_at`): 4 bytes a square (T-1558).
#[derive(Default)]
struct SiteKeys(Vec<u32>);
impl SiteKeys {
    /// From each site's key in site order; a square's first site is kept.
    fn of(keys: impl Iterator<Item = (i32, i32, usize)>) -> SiteKeys {
        let mut v: Vec<_> = keys.enumerate().map(|(s, (x, y, p))| (x, y, p as u32, s as u32)).collect();
        v.sort_unstable();
        v.dedup_by_key(|e| (e.0, e.1, e.2));
        SiteKeys(v.iter().map(|e| e.3).collect())
    }
}
/// T-1204, T-1558: the pair rules of the open places among themselves (`out`, the open places' k x k
/// table). Any other pair's rule is worked out when asked, which `corridor_modes`, the trip
/// explorer and the rows' near lists do (the corridors' trips, `Market::corridors_of`, work out
/// their factors themselves).
#[derive(Default)]
struct Rules {
    /// per place, its index among the open places, or `u32::MAX`
    slot: Vec<u32>,
    /// the open places, ascending
    open: Vec<usize>,
    out: Vec<PairRule>,
}
/// T-1204: the market's corridors (unordered place pairs a <= b, numbered as a loop over a then
/// b: `Market::corridor`) and their figures that depend on the places alone: their longer trips a
/// day, both ways; the commutes between zones on each, both ways (corridor ascending, those with
/// any); the totals.
struct Corridors {
    /// distinct for each set worked out (`IntercityApi::corridors_id`)
    id: u32,
    commute: Vec<(u32, f64)>,
    commuters: f64,
    daily: f64,
    place_pairs: usize,
    /// each corridor's longer trips, worked out with the totals, or (T-4199: the totals from the market's
    /// corridor file) when first asked for all of them (`Market::table`)
    table: std::cell::OnceCell<Table>,
    /// T-4199: the corridor book (`IntercityApi::table_summary`) as the corridor file holds it
    book: Option<Book>,
    /// T-4199: what one corridor's trips are worked out from, alone (`Market::trips_alone`)
    prep: std::cell::OnceCell<TripPrep>,
    /// T-1849: how many corridors have trips or commutes (`IntercityApi::table_rows`), once counted
    rows: std::cell::OnceCell<usize>,
}
/// Each corridor's longer trips a day both ways: the corridors with any, a bit each of the world's
/// corridors (T-2496: 2 MB where their indices took 31), and their trips in corridor order, as f32
/// (T-2496: 31 MB less, the figures within 1e-7 of the f64 sum; T-2122 made them dense, 8 bytes for
/// each of the world's 12.7M corridors before).
struct Table {
    has_trips: Vec<u64>,
    trips: Vec<f32>,
    /// T-2136: per word of `has_trips`, the corridors with trips before it (`trips_of`), made when first asked
    rank: std::cell::OnceCell<Vec<u32>>,
}

impl Table {
    /// T-2136: corridor `c`'s longer trips a day as `with_trips` gives them, 0 without.
    fn trips_of(&self, c: usize) -> f64 {
        let (k, b) = (c / 64, c % 64);
        let Some(&w) = self.has_trips.get(k) else { return 0. };
        if (w >> b) & 1 == 0 {
            return 0.;
        }
        let rank = self.rank.get_or_init(|| {
            let mut n = 0u32;
            self.has_trips.iter().map(|w| { let r = n; n += w.count_ones(); r }).collect()
        });
        self.trips[(rank[k] + (w & ((1u64 << b) - 1)).count_ones()) as usize] as f64
    }
    /// The corridors with longer trips, ascending, and their trips a day.
    fn with_trips(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.has_trips.iter().enumerate().flat_map(|(k, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                (w != 0).then(|| {
                    let b = w.trailing_zeros() as usize;
                    w &= w - 1;
                    64 * k + b
                })
            })
        }).zip(self.trips.iter().map(|&t| t as f64))
    }
}
impl Corridors {
    /// T-2136: corridor `c`'s commute legs a day as `corridor_rows_commutes` gives them (0 without,
    /// or with no commuters), and whether they make it a table row (`IntercityApi::table_rows`).
    fn commute_of(&self, c: usize) -> (f64, bool) {
        if self.commuters <= 0. {
            return (0., false);
        }
        match self.commute.binary_search_by_key(&(c as u32), |e| e.0) {
            Ok(k) => (self.commute[k].1, self.commute[k].1 > 0.),
            Err(_) => (0., false),
        }
    }
}

/// A longer trips' zone pair, both ways apart: the modes but rail come from its place pair's rule
/// and `car` (`PairRule::alt`, T-378, T-1431).
#[derive(Clone)]
struct Pair {
    a: u32,
    b: u32,
    trips: f64,
    corridor: u32,
    /// the car's cost even where no car can go, which sets the scale (T-495)
    car: Cost,
    /// the station choice's band by the zones' distance (`Params::band`, T-718)
    band: u8,
}
/// What a commute or everyday outing across a zone line chooses by, whoever makes it.
#[derive(Clone)]
struct LineTrip {
    /// the local car's perceived minutes from home, before the purpose's weight on it
    car: f32,
    /// the one walk's perceived minutes, `NO_WALK` where none is offered
    walk: f32,
    /// the station choice's band by the zones' distance (`Params::band`, T-718)
    band: u8,
    /// its zones' centres at least `ride_min_km` apart: the home end may ride (T-373)
    ride: bool,
    /// T-2216: its zones on two lands (`Market::zone_rule`): no car or walk, rail by `Params::bound_share`
    apart: bool,
}
/// T-276: a commute between two zones some station serves: its index in `commutes`.
#[derive(Clone)]
struct CPair {
    c: u32,
    corridor: usize,
    trip: LineTrip,
}
/// T-1175: everyday outings between two zones across a zone line: home zone, activity zone (global
/// id), purpose (`everyday` kind), outings a day, and their share walking with no rail.
#[derive(Clone, Copy)]
struct EPair {
    h: u32,
    a: u32,
    kind: u8,
    trips: f32,
    walk: f32,
}
/// T-1229: the everyday kinds that cross zone lines (`Purpose::cross`), which
/// `IntercityApi::selection` lists by kind.
pub const E_CROSS: [usize; count_crossing(CROSSING)] = kinds_crossing(CROSSING);
const CROSSING: &[Cross] = &[Cross::Homes, Cross::Site, Cross::Airport];
/// T-3500: the kind crossing by the airport's own draw, whose outings across a zone line end at
/// the airport's terminals.
pub const E_AIRPORT: usize = kinds_crossing::<1>(&[Cross::Airport])[0];
/// T-1175: an everyday pair some station serves: its index in `everyday`.
#[derive(Clone)]
struct EPairOn {
    e: u32,
    trip: LineTrip,
}
/// T-276: the commutes between zones are the local layer's commuters, so they choose as it does.
fn commute_params() -> Params {
    Params::default()
}
/// The longer trips' choice (`IntercityApi::base` before any fare is set): the local layer's, with
/// no rail propensity; rail, the car and the plane split by `long_weight` (T-5573). Their car
/// pays no ownership cost (T-528), so neither does a drive to their stations.
fn market_params() -> Params {
    Params { asc_rail: 0., fare_min: 0., car_own_usd_trip: 0., car_own_usd_km: 0., ..Params::default() }
}

mod logsum;
mod costs;
mod market;
mod build;
mod api;
mod pass;
mod setup;
mod exports;
mod mem;
mod selection;
mod corridor_file;
mod borders;
use corridor_file::*;
use borders::*;
use logsum::*;
pub use costs::*;
pub use build::*;
pub use api::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod t2216;
#[cfg(test)]
mod t4199;
#[cfg(test)]
mod t4632;
#[cfg(test)]
mod t4720;
#[cfg(test)]
mod t7789;

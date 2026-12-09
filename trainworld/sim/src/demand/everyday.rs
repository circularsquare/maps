//! Home-based outings. Job counts are attraction weights, never customer capacities.
//! Coarse destination gravity is integrated by deterministic stratified cell samples. Endpoint
//! distances, the 150 m exclusion, walking and regional overlap use the actual sampled cells.
use super::{
    api::{fare_extra_usd, fare_x_usd, put_fares, scale_triples, DemandApi, PEAK_HOUR_FACTOR},
    clock::now_ms,
    days::{day_rate, everyday, load_factor, share_out, share_ret, SATURDAY, SUNDAY, WEEKDAY},
    kernel::*,
    lengths::{add_in, len_bin, scale_to, N_LEN},
    network::PERIODS,
    pack,
    trip::ATTRACTION_REACH_M,
};
use crate::track::params::PERIOD_HOURS;
use wasm_bindgen::prelude::*;

const NONE: u32 = u32::MAX;
pub const MIN_DISTANCE_M: f32 = 150.0;
/// Purpose kinds, in this order everywhere (`info`, `part_loads`, `selection`; the app's
/// `EVERYDAY_KEYS`): errands, social, school, university, airport (T-142), medical (T-142),
/// attractions (T-263).
/// Kinds 0, 1 and 5 are outings per resident; 2 and 3 attendance per enrolled student (samples
/// drawn from the site); 4 the airport's own daily ground trips (`airport_trips`) and 6 each
/// attraction's visits (`beside_with`), their homes and visitors' ends drawn from each origin cell
/// but normalised per site.
/// The defaults of `Params::everyday_rate` and `everyday_decay_m`. A pack's `everyday` block (its
/// country's survey, T-509 stage 4) overrides the rates; the decay lengths are one worldwide set
/// (T-637), which no pack overrides. An attraction's rate multiplies its visits.
pub const RATE: [f32; KIND_COUNT] = [0.3, 0.2, 0.9, 0.8, 1.0, 0.04, 1.0];
/// Attractions: the chance halves every 10 km.
pub const DECAY: [f32; KIND_COUNT] = [1000.0, 1000.0, 1400.0, 3500.0, 20000.0, 2000.0, 14427.0];
pub const KIND_COUNT: usize = 7;
/// T-1092: this share of errand and social outings goes to central destinations: zones weighed
/// by the purpose's attraction times its attraction per km² of land, at this decay length, so the
/// long trips end in dense centres. The rest are drawn at `DECAY`.
pub const CENTRAL_SHARE: f32 = 0.2;
pub const CENTRAL_DECAY_M: f32 = 6000.0;
fn has_central(kind: usize) -> bool {
    kind < 2
}
/// The purposes' names in `set_extra` (`rate_errands`) and the pack's `everyday` block.
pub const KINDS: [&str; KIND_COUNT] = ["errands", "social", "school", "university", "airport", "medical", "attractions"];
pub const SCHOOL: usize = 2;
/// T-3624: a trip to school weighs its car (time, money and parking alike) this many times, in
/// mode choice only: pupils are driven by a parent who makes the drive too, so school leans to
/// walking and transit (Anita, 2026-11-18: about twice; one factor, nothing else). University
/// is its own kind and keeps 1.
pub const SCHOOL_CAR_MUL: f32 = 2.0;
/// The car's weight in purpose `kind`'s mode choice (`SCHOOL_CAR_MUL`).
#[inline]
pub fn car_mul(kind: usize) -> f32 {
    if kind == SCHOOL { SCHOOL_CAR_MUL } else { 1.0 }
}
pub const OUTWARD: [[f32; 5]; KIND_COUNT] = [
    [0.10, 0.55, 0.30, 0.04, 0.01],
    [0.05, 0.35, 0.42, 0.17, 0.01],
    [0.94, 0.04, 0.015, 0.004, 0.001],
    [0.65, 0.27, 0.07, 0.009, 0.001],
    // to the airport: early flights put some trips before 6
    [0.30, 0.35, 0.22, 0.06, 0.07],
    // to appointments, and visitors
    [0.30, 0.55, 0.12, 0.02, 0.01],
    // attractions: social's timing (notes/T-263.md)
    [0.05, 0.35, 0.42, 0.17, 0.01],
];
pub const RETURN: [[f32; 5]; KIND_COUNT] = [
    [0.06, 0.49, 0.36, 0.08, 0.01],
    [0.02, 0.25, 0.43, 0.27, 0.03],
    [0.01, 0.82, 0.15, 0.018, 0.002],
    [0.04, 0.42, 0.42, 0.11, 0.01],
    // from the airport: arrivals run late into the evening
    [0.12, 0.33, 0.28, 0.24, 0.03],
    [0.08, 0.60, 0.25, 0.05, 0.02],
    [0.02, 0.25, 0.43, 0.27, 0.03],
];
const AIRPORT: usize = 4;
pub const ATTRACTION: usize = 6;
/// T-2196, the ferry fans (docs/demand-mode.md): this share of each purpose's trips (`KINDS`) count each
/// minute aboard a ferry at `FAN_RIDE_W` of a minute. T-3892 (Anita, 2026-11-20: "slightly increase ...
/// broaden them to all types, maybe half as much for work or medical or airport"): 15% of every purpose, half
/// the share for airport and medical trips.
pub const FAN_SHARES: [f32; KIND_COUNT] = [0.15, 0.15, 0.15, 0.15, 0.075, 0.075, 0.15];
/// The purposes with few samples a cell (T-142): airports and attractions are a handful of
/// destinations and nobody looks at one cell's medical trips alone (`Sampling::max_few`). Each
/// sample costs the same at opening and in `set_network`.
const FEW: [bool; KIND_COUNT] = [false, false, false, false, true, true, true];

/// A cell's destination samples for a purpose at the fine level (T-397: station boardings within
/// 5% of sixteen with 31% of the slots).
#[cfg(test)]
fn sample_count(kind: usize, trips: f32) -> usize {
    super::lod::Sampling::FINE.count(FEW[kind], site_anchored(kind), trips)
}
/// No airport trip ends this close to a terminal (its own jobs are not its passengers' ends).
pub(crate) const AIRPORT_CLEAR_M: f32 = 1500.0;
/// T-4658: the residents' share of the ends of an airport's ground trips; the rest are visitors', half business jobs and half
/// leisure jobs (hotels, restaurants, attractions). The page counts a far zone's airport trips at the visitors' share
/// (`airport_visitors`).
pub(crate) const AIRPORT_RESIDENTS: f64 = 0.5;
/// The visitors' share of an airport's trip ends, for the page (`AIRPORT_RESIDENTS`).
#[wasm_bindgen]
pub fn airport_visitors() -> f64 {
    1.0 - AIRPORT_RESIDENTS
}
/// T-3502: big airports draw ground trips from farther away. An airport's O&D passengers a year
/// over `AIR_FAR_FROM`, kept between 1 and `AIR_FAR_MAX`, multiply its decay length and its reach
/// (`AIR_REACH_M`, where `local_share` ends), the reach at most `AIR_REACH_MAX_M` and faded over its
/// last `AIR_FADE_M` as `local_share` is. Set on the CAA's 2023 survey of where Heathrow's, Gatwick's,
/// Stansted's and Manchester's passengers start (notes/T-3502.md); the 10-30M ramp is judgement.
pub const AIR_FAR_FROM: f64 = 10_000_000.0;
pub const AIR_FAR_MAX: f32 = 3.0;
pub const AIR_REACH_M: f32 = 80_000.0;
pub const AIR_REACH_MAX_M: f32 = 150_000.0;
pub const AIR_FADE_M: f32 = 40_000.0;
/// O&D passengers a year per ground outing a day: an outing is a boarding (`airport_trips`), two
/// passengers, over the build's 366 days.
pub const AIR_PASSENGERS_PER_OUTING: f64 = 2.0 * 366.0;
/// Terminal cells this close together are one airport's (`cross.rs`'s `TERMINAL_M`).
pub(crate) const AIR_TERMINAL_M: f32 = 4000.0;
/// T-3502: the decay and reach multiplier of an airport whose ground outings a day are `outings`.
pub fn air_far(outings: f64) -> f32 {
    ((outings * AIR_PASSENGERS_PER_OUTING / AIR_FAR_FROM) as f32).clamp(1.0, AIR_FAR_MAX)
}
/// T-3502: the reach, metres, of an airport with multiplier `m` (`air_far`).
pub fn air_reach_m(m: f32) -> f32 {
    (AIR_REACH_M * m).min(AIR_REACH_MAX_M)
}
/// T-3502: the share kept of a pair `d` metres apart whose purpose reaches `reach` metres: all of
/// it up to `AIR_FADE_M` short of the reach, none at it (`local_share` is this at 80 km).
pub(crate) fn fade_to(d: f32, reach: f32) -> f32 {
    let x = ((d - (reach - AIR_FADE_M)) / AIR_FADE_M).clamp(0.0, 1.0);
    1.0 - x * x * (3.0 - 2.0 * x)
}
/// T-3502: the pack's airports' outings of their people outside it (the header's `airport.sites`,
/// tier0's, T-2896): x, y in the pack's frame and outings a day. None in a pack built before.
fn air_sites(header: &str) -> Result<Vec<(f32, f32, f64)>, String> {
    let h: serde_json::Value = serde_json::from_str(header).map_err(|e| e.to_string())?;
    let Some(sites) = h["airport"]["sites"].as_array() else { return Ok(vec![]) };
    let (Some(lon0), Some(lat0)) = (h["origin"]["lon"].as_f64(), h["origin"]["lat"].as_f64()) else { return Ok(vec![]) };
    let fr = crate::track::frame::Frame::equirect(lon0, lat0);
    Ok(sites
        .iter()
        .filter_map(|s| {
            let (lon, lat, out) = (s["lon"].as_f64()?, s["lat"].as_f64()?, s["outside_outings"].as_f64()?);
            let (x, y) = fr.from_lonlat(lon, lat);
            Some((x as f32, y as f32, out))
        })
        .collect())
}
/// T-3502: each cell's airport multiplier (`air_far`; 1 off the terminals). Terminal cells (any
/// `trips`) within `AIR_TERMINAL_M` of one another are one airport, sized by their outings plus the
/// outings its people outside the pack make (`sites`: x, y in the pack's frame, outings a day; each
/// joins the airport of the nearest terminal cell within `AIR_TERMINAL_M`).
pub(crate) fn airport_multipliers(x: &[f32], y: &[f32], trips: &[f32], sites: &[(f32, f32, f64)]) -> Vec<f32> {
    let cells: Vec<usize> = (0..trips.len()).filter(|&c| trips[c] > 0.0).collect();
    let near = |a: usize, b: usize| (x[a] - x[b]).powi(2) + (y[a] - y[b]).powi(2) <= AIR_TERMINAL_M * AIR_TERMINAL_M;
    // one airport per group of terminal cells linked within the distance
    let mut group: Vec<usize> = (0..cells.len()).collect();
    fn root(g: &mut [usize], mut i: usize) -> usize {
        while g[i] != i {
            g[i] = g[g[i]];
            i = g[i];
        }
        i
    }
    for i in 0..cells.len() {
        for j in 0..i {
            if near(cells[i], cells[j]) {
                let (a, b) = (root(&mut group, i), root(&mut group, j));
                group[a.max(b)] = a.min(b);
            }
        }
    }
    let mut outings = vec![0.0f64; cells.len()];
    for i in 0..cells.len() {
        let r = root(&mut group, i);
        outings[r] += trips[cells[i]] as f64;
    }
    for &(sx, sy, out) in sites {
        let nearest = (0..cells.len())
            .map(|i| ((x[cells[i]] - sx).powi(2) + (y[cells[i]] - sy).powi(2), i))
            .filter(|&(d2, _)| d2 <= AIR_TERMINAL_M * AIR_TERMINAL_M)
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, i)) = nearest {
            let r = root(&mut group, i);
            outings[r] += out.max(0.0);
        }
    }
    let mut m = vec![1.0f32; trips.len()];
    for i in 0..cells.len() {
        let r = root(&mut group, i);
        m[cells[i]] = air_far(outings[r]);
    }
    m
}
/// T-196: the share of the social/leisure attraction that is parks (the pack's `park_draw`, OSM
/// parks by area and residents nearby), taken evenly from the population and leisure-jobs halves.
/// ATUS 2023: 7.6% of leisure outings (eating out, socialising, sport and recreation) end
/// outdoors away from home (notes/T-196.md). A pack without parks keeps 0.5 / 0.5 exactly.
const PARK_SHARE: f64 = 0.08;
/// T-1932: an attraction's staff draw no social outings (its visitors come by the attractions
/// purpose): within `STAFF_M` of it, the leisure jobs a cell holds above `STAFF_LUMP`, up to one job
/// per `STAFF_VISITORS` visitors a year, nearest cells first. The lump keeps a museum among a
/// centre's restaurants from emptying them; a theme park's own jobs are such a lump (Disneyland's
/// back-of-house cell 16,345).
const STAFF_M: f32 = 1000.0;
const STAFF_LUMP: f32 = 2000.0;
const STAFF_VISITORS: f32 = 1000.0;

/// The leisure jobs that draw social outings: `leisure` less the staff of the attractions `a`
/// ((x, y, visitors a year) triples), as `STAFF_M` says.
fn social_leisure(commutes: &DemandApi, a: &[f32], leisure: &[f32]) -> Vec<f32> {
    let city = &commutes.city;
    let mut out = leisure.to_vec();
    let lumps: Vec<usize> = (0..out.len()).filter(|&c| out[c] > STAFF_LUMP).collect();
    if lumps.is_empty() {
        return out;
    }
    for t in a.chunks_exact(3) {
        let (x, y, v) = (t[0], t[1], t[2]);
        if !(v > 0.0) {
            continue;
        }
        let mut near: Vec<(f32, usize)> = lumps
            .iter()
            .map(|&c| ((city.x[c] - x).powi(2) + (city.y[c] - y).powi(2), c))
            .filter(|&(d2, _)| d2 <= STAFF_M * STAFF_M)
            .collect();
        near.sort_by(|p, q| p.0.total_cmp(&q.0));
        let mut staff = v / STAFF_VISITORS;
        for (_, c) in near {
            let take = (out[c] - STAFF_LUMP).max(0.0).min(staff);
            out[c] -= take;
            staff -= take;
            if staff <= 0.0 {
                break;
            }
        }
    }
    out
}
/// School and university: samples are drawn from the activity site (homes), the site's
/// enrollment is the budget. Every other kind draws its samples from the home end.
fn site_anchored(kind: usize) -> bool {
    kind == 2 || kind == 3
}

fn unit(mut x: u32) -> f64 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    (x as f64 + 0.5) / 4294967296.0
}

/// A fixed cell's seed for one purpose's samples, from its H3 index: the same in every worker
/// and every load.
fn cell_seed(h3: u64, kind: usize, salt: u32) -> u32 {
    (h3 ^ (h3 >> 32)) as u32 ^ (kind as u32).wrapping_mul(0x9e3779b9) ^ salt.wrapping_mul(0x27d4eb2f)
}

/// T-1874: sample `slot`'s size before its cell's samples are scaled back to their total
/// (`EverydayApi::norm`), uniform 0.5-1.5, so a site's homes or a home's outings are not all
/// one size.
fn spread(seed: u32, slot: usize) -> f32 {
    0.5 + unit(seed ^ 0x5bd1_e995 ^ (slot as u32 + 1).wrapping_mul(0x68e3_1da4)) as f32
}

/// What one purpose's destination sampling reads (T-172: the constructor's loops moved out of
/// line, so the browser optimises them; see `DecayTable::cdf`).
struct Sampler<'a> {
    kind: usize,
    /// `Sampling::salt`
    salt: u32,
    /// each cell's index in this purpose's `live` and `first`, NONE for a cell with no budget
    row: &'a [u32],
    /// this purpose's `first`, less `base` (where its slice starts in `destinations`)
    first: &'a [u32],
    base: usize,
    h3: &'a [u64],
    x: &'a [f32],
    y: &'a [f32],
    /// the zones with any attraction, their mass and each one's cells' running mass
    zones: &'a [usize],
    mass: &'a [f64],
    cell_cdf: &'a [Vec<f64>],
    members: &'a [Vec<usize>],
    /// T-3502: per destination zone, the purpose's reach there (`fade_to`); empty for
    /// `local_share`'s
    reach: &'a [f32],
}

impl Sampler<'_> {
    /// Each cell's stratified destinations for one origin zone, from that zone's `cdf` over
    /// `zones`, into `out` (this purpose's slice of the destinations).
    #[inline(never)]
    fn sample(&self, cells: &[usize], cdf: &[f64], total: f64, out: &mut [u32]) {
        for &c in cells {
            let row = self.row[c];
            if row == NONE {
                continue;
            }
            let at = self.first[row as usize] as usize - self.base;
            let n_k = self.first[row as usize + 1] as usize - self.base - at;
            let seed = cell_seed(self.h3[c], self.kind, self.salt);
            let offset = unit(seed);
            for k in 0..n_k {
                let target = (k as f64 + offset) / n_k as f64 * total;
                // a cdf with central draws runs over `zones` twice, local then central
                let j = cdf.partition_point(|&v| v <= target).min(cdf.len() - 1);
                let z = self.zones[j % self.zones.len()];
                let target = unit(seed.wrapping_add((k as u32 + 1).wrapping_mul(0x85ebca6b))) * self.mass[z];
                let j = self.cell_cdf[z].partition_point(|&v| v <= target).min(self.members[z].len() - 1);
                let d = self.members[z][j];
                let distance = ((self.x[c] - self.x[d]).powi(2) + (self.y[c] - self.y[d]).powi(2)).sqrt();
                let kept = if self.reach.is_empty() { local_share(distance) } else { fade_to(distance, self.reach[z]) };
                // Excluded trips vanish, including from all-mode denominators. No replacement.
                if distance >= MIN_DISTANCE_M && kept > 0.0 {
                    out[at + k] = d as u32;
                }
            }
        }
    }
}

/// `set_network`'s index of the pairs by purpose and subzones (T-398): open addressing over pair
/// numbers, each key read back from its pair, so a slot is 4 bytes; sized from the last network's
/// pair count. Pairs are numbered in first-seen order, so the table changes no result.
struct PairIndex {
    slots: Vec<u32>,
    len: usize,
}

impl PairIndex {
    fn with_capacity(n: usize) -> PairIndex {
        PairIndex { slots: vec![NONE; (n * 4 / 3 + 1).next_power_of_two().max(1 << 12)], len: 0 }
    }
    fn key(kind: u32, u: u32, v: u32) -> u64 {
        (kind as u64) << 58 | (u as u64) << 29 | v as u64
    }
    #[inline]
    fn start(&self, key: u64) -> usize {
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (h ^ h >> 32) as usize & (self.slots.len() - 1)
    }
    /// The number of the pair (kind, u, v), pushing it onto `pairs` if it is new.
    #[inline]
    fn find_or_push(&mut self, pairs: &mut Vec<Pair>, kind: u32, u: u32, v: u32) -> u32 {
        if 4 * (self.len + 1) > 3 * self.slots.len() {
            self.grow(pairs);
        }
        let key = Self::key(kind, u, v);
        let mask = self.slots.len() - 1;
        let mut i = self.start(key);
        loop {
            let at = self.slots[i];
            if at == NONE {
                pairs.push(Pair::new(kind, u, v));
                let n = (pairs.len() - 1) as u32;
                self.slots[i] = n;
                self.len += 1;
                return n;
            }
            let q = &pairs[at as usize];
            if q.uk == kind << 28 | u && q.v == v {
                return at;
            }
            i = (i + 1) & mask;
        }
    }
    fn grow(&mut self, pairs: &[Pair]) {
        self.slots = vec![NONE; 2 * self.slots.len()];
        let mask = self.slots.len() - 1;
        for (n, q) in pairs.iter().enumerate() {
            let mut i = self.start(Self::key(q.kind(), q.u(), q.v));
            while self.slots[i] != NONE {
                i = (i + 1) & mask;
            }
            self.slots[i] = n as u32;
        }
    }
}

/// exp(-d / decay) between two zone centres by their grid offset (T-172). Zones of one square
/// (the same zone, or zones a region border splits, T-162) are 0.52 of a zone apart. With blocks
/// (T-852) a table by `Gravity`'s layout (`kernel::pair_decay`, `kernel::PairKey`).
struct DecayTable {
    span: usize,
    v: Vec<f32>,
    layout: Option<PairKey>,
}

impl DecayTable {
    fn new(z: &Zones, decay: f32) -> DecayTable {
        if z.mixed() {
            return DecayTable { span: 0, v: pair_decay(z, |d_km| (-d_km * 1000.0 / decay).exp()), layout: Some(PairKey::of(z)) };
        }
        let (gx, gy, zone_m) = (&z.gx, &z.gy, z.zone_m);
        let range = |g: &[i32]| g.iter().max().zip(g.iter().min()).map_or(1, |(a, b)| (a - b) as usize + 1);
        let (wx, wy) = (range(gx), range(gy));
        let mut v = vec![0.0; wx * wy];
        for ax in 0..wx {
            for ay in 0..wy {
                let (dx, dy) = (ax as f32 * zone_m, ay as f32 * zone_m);
                let d = if ax == 0 && ay == 0 { 0.52 * zone_m } else { (dx * dx + dy * dy).sqrt() };
                v[ax * wy + ay] = (-d / decay).exp();
            }
        }
        DecayTable { span: wy, v, layout: None }
    }
    /// The listed zones' positions as `cdf` takes them.
    fn places(&self, z: &Zones, zones: &[usize]) -> (Vec<i32>, Vec<i32>) {
        match &self.layout {
            Some(g) => (zones.iter().map(|&k| g.key(z, k)).collect(), vec![]),
            None => (zones.iter().map(|&k| z.gx[k]).collect(), zones.iter().map(|&k| z.gy[k]).collect()),
        }
    }
    /// The running sum of `mass` x decay from zone `o` to each listed zone (`places`), into
    /// `cdf`; returns the total. Kept out of line: a browser optimises a WebAssembly function only
    /// between calls (no on-stack replacement), so this one is fast after the first few origins
    /// while one long loop inside the constructor would stay in the baseline compiler throughout.
    #[inline(never)]
    fn cdf(&self, z: &Zones, o: usize, zx: &[i32], zy: &[i32], mass: &[f64], cdf: &mut Vec<f64>) -> f64 {
        cdf.clear();
        let mut total = 0.0;
        if let Some(g) = &self.layout {
            let base = g.base(z, o);
            for k in 0..zx.len() {
                total += mass[k] * self.v[(base + zx[k]) as usize] as f64;
                cdf.push(total);
            }
            return total;
        }
        let (gx, gy) = (z.gx[o], z.gy[o]);
        for k in 0..zx.len() {
            let o = (zx[k] - gx).unsigned_abs() as usize * self.span + (zy[k] - gy).unsigned_abs() as usize;
            total += mass[k] * self.v[o] as f64;
            cdf.push(total);
        }
        total
    }
}

/// T-3502: `DecayTable::cdf` with each listed zone's own table (`which`, into `tables`, all built
/// on the same zones), for airports whose decay lengths differ.
#[inline(never)]
fn cdf_each(tables: &[DecayTable], which: &[u8], z: &Zones, o: usize, zx: &[i32], zy: &[i32], mass: &[f64], cdf: &mut Vec<f64>) -> f64 {
    cdf.clear();
    let mut total = 0.0;
    for k in 0..zx.len() {
        let t = &tables[which[k] as usize];
        let at = match &t.layout {
            Some(g) => (g.base(z, o) + zx[k]) as usize,
            None => (zx[k] - z.gx[o]).unsigned_abs() as usize * t.span + (zy[k] - z.gy[o]).unsigned_abs() as usize,
        };
        total += mass[k] * t.v[at] as f64;
        cdf.push(total);
    }
    total
}

/// T-1092: `cdf` (the local draw, summing to `local`) becomes the mixture, a share `q` drawn
/// from `central` (summing to `tc`) appended after it, over the same zones; returns its total. A
/// part with nothing in reach leaves the other the whole draw.
fn mix_central(cdf: &mut Vec<f64>, local: f64, central: &[f64], tc: f64, q: f64) -> f64 {
    let (wl, wc) = match (local > 0.0, tc > 0.0) {
        (true, true) => ((1.0 - q) / local, q / tc),
        (true, false) => (1.0 / local, 0.0),
        (false, true) => (0.0, 1.0 / tc),
        (false, false) => return 0.0,
    };
    cdf.iter_mut().for_each(|v| *v *= wl);
    let base = local * wl;
    cdf.extend(central.iter().map(|&v| base + v * wc));
    base + tc * wc
}

/// T-142: each airport cell's daily trips divided by its draw, the decay-weighted origin weight
/// around it (sum over zones of their origin weight x decay to the airport's zone), as the mass
/// origin cells sample airports by. An origin cell then sends `origin x` the sum over airports of
/// mass x decay from its zone, and every airport receives exactly its trips (before the 150 m
/// exclusion and the fade, which apply to every purpose). `decay_m`: the decay length at each
/// site zone (T-3502: an airport's own).
fn airport_draw(z: &Zones, members: &[Vec<usize>], origin: &[f32], trips: &[f32], decay_m: impl Fn(usize) -> f32) -> Vec<f32> {
    let w: Vec<f64> = members.iter().map(|m| m.iter().map(|&c| origin[c] as f64).sum()).collect();
    let zones: Vec<usize> = (0..z.n).filter(|&k| w[k] > 0.0).collect();
    let mut tables: Vec<(f32, DecayTable)> = vec![];
    let zw: Vec<f64> = zones.iter().map(|&k| w[k]).collect();
    let mut places = None;
    let mut draw = vec![None; z.n];
    let mut cdf = Vec::with_capacity(zones.len());
    let mut mass = vec![0.0f32; trips.len()];
    for (c, &t) in trips.iter().enumerate() {
        if t <= 0.0 {
            continue;
        }
        let a = z.cell_zone[c] as usize;
        let decay = decay_m(a);
        let i = tables.iter().position(|e| e.0 == decay).unwrap_or_else(|| {
            tables.push((decay, DecayTable::new(z, decay)));
            tables.len() - 1
        });
        let table = &tables[i].1;
        let (zx, zy) = places.get_or_insert_with(|| table.places(z, &zones));
        let d = *draw[a].get_or_insert_with(|| table.cdf(z, a, zx, zy, &zw, &mut cdf));
        if d > 0.0 {
            mass[c] = (t as f64 / d) as f32;
        }
    }
    mass
}

/// T-263: the attractions (x, y, visitors a year triples) that lie in the pack, each as its index,
/// the nearest cell within `ATTRACTION_REACH_M` and its visits a weekday: a year's visitors over 365
/// days, set on weekdays so the weekend's factors (social's) bring the week back to them.
fn attraction_sites(commutes: &DemandApi, a: &[f32]) -> Vec<(u32, u32, f32)> {
    let city = &commutes.city;
    if a.len() < 3 || city.len() == 0 {
        return vec![];
    }
    let span = |v: &[f32]| v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    let ((x0, x1), (y0, y1)) = (span(&city.x), span(&city.y));
    let p = everyday(ATTRACTION);
    let week = 7.0 / (365.0 * (5.0 + day_rate(SATURDAY, p) + day_rate(SUNDAY, p)));
    let mut out = vec![];
    for (i, t) in a.chunks_exact(3).enumerate() {
        let (x, y, v) = (t[0], t[1], t[2]);
        if !(v > 0.0) || x < x0 - ATTRACTION_REACH_M || x > x1 + ATTRACTION_REACH_M || y < y0 - ATTRACTION_REACH_M || y > y1 + ATTRACTION_REACH_M {
            continue;
        }
        if let Some(c) = commutes.nearest_cell_within(x, y, ATTRACTION_REACH_M) {
            out.push((i as u32, c as u32, v * week));
        }
    }
    out
}

#[cfg(test)]
mod tests;
/// T-1222: the levels of detail against each other.
#[cfg(test)]
mod lod_tests;

/// 0..n in pieces of 16k, for loops over every destination sample (3.2M on New York): each piece
/// is one call of an out-of-line function, so the browser optimises it after the first few
/// pieces (T-172; WebAssembly has no on-stack replacement).
fn chunks(n: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..n).step_by(1 << 14).map(move |a| a..(a + (1 << 14)).min(n))
}
pub(crate) fn local_share(d: f32) -> f32 {
    let x = ((d - 40000.0) / 40000.0).clamp(0.0, 1.0);
    1.0 - x * x * (3.0 - 2.0 * x)
}
#[derive(Clone, Copy)]
struct Pair {
    /// the purpose in the top 4 bits, the home subzone below (T-419: 20 bytes a pair)
    uk: u32,
    v: u32,
    trips: f32,
    walk: f32,
    distance: f32,
}
impl Pair {
    fn new(kind: u32, u: u32, v: u32) -> Pair {
        debug_assert!(kind < 16 && u < 1 << 28);
        Pair { uk: kind << 28 | u, v, trips: 0.0, walk: 0.0, distance: 0.0 }
    }
    fn u(&self) -> u32 {
        self.uk & 0x0fff_ffff
    }
    fn kind(&self) -> u32 {
        self.uk >> 28
    }
}
/// One purpose's share of a period's loads (T-158), per route node. The purposes' parts add up
/// to the period's `loads` (assignment is linear in the trips for fixed strategies); only the
/// display filter reads them, crowding and mode choice always use the total.
#[derive(Clone)]
struct Part {
    seg: Vec<f32>,
    rn_board: Vec<f32>,
    rn_alight: Vec<f32>,
}

impl Part {
    fn of(l: &Loads) -> Part {
        Part { seg: l.seg.clone(), rn_board: l.rn_board.clone(), rn_alight: l.rn_alight.clone() }
    }
}

/// `total += l`, every field.
fn add_loads(total: &mut Loads, l: &Loads) {
    for (a, b) in [
        (&mut total.seg, &l.seg),
        (&mut total.board, &l.board),
        (&mut total.alight, &l.alight),
        (&mut total.rn_board, &l.rn_board),
        (&mut total.rn_alight, &l.rn_alight),
        (&mut total.entry, &l.entry),
        (&mut total.exit, &l.exit),
    ] {
        for (x, y) in a.iter_mut().zip(b) {
            *x += y;
        }
    }
    total.pax_min += l.pax_min;
    total.dropped += l.dropped;
}

/// One lane per purpose kind in the everyday assignment (T-433); `RATE` has six kinds.
const LANES: usize = 8;
type Lanes = [f32; LANES];
const ZERO: Lanes = [0.0; LANES];

#[inline(always)]
fn add_lanes(a: &mut Lanes, b: &Lanes) {
    for k in 0..LANES {
        a[k] += b[k];
    }
}

/// Each purpose's station-pair trips by destination station (T-433): for kind k and destination
/// b, entries `off[k][b]..off[k][b + 1]` of `src[k]` and `trips[k]`, origins ascending. `off[k]` is
/// empty for a kind with no trips.
struct Columns {
    off: Vec<Vec<u32>>,
    src: Vec<Vec<u32>>,
    trips: Vec<Vec<f32>>,
    /// The origin rows of `od` written since the last `pack`.
    rows: Vec<bool>,
}

impl Columns {
    fn new(kinds: usize, s: usize) -> Columns {
        Columns { off: vec![vec![]; kinds], src: vec![vec![]; kinds], trips: vec![vec![]; kinds], rows: vec![false; s] }
    }
    /// Moves one kind's trips out of `od` (`od[a * s + b]`), leaving it zero. Counted, then placed
    /// in arrays of the kind's own exact length, so packing copies nothing: the everyday pass sets
    /// a solving worker's peak (T-3160).
    ///
    /// Both passes test `to_bits() != 0` (integer comparison) rather than `!= 0.0`: on 32-bit ARM
    /// WebAssembly, an auto-vectorised `f32x4.ne` (NEON) flushes subnormals to zero while scalar
    /// `f32.ne` (VFP) keeps them, making the placing pass write past the counted length (T-4390).
    fn pack(&mut self, od: &mut [f32], s: usize, kind: usize) {
        debug_assert!(self.off[kind].is_empty(), "the pairs are stored purpose by purpose");
        let mut off = vec![0u32; s + 1];
        for (a, row) in od.chunks_exact(s).enumerate() {
            if self.rows[a] {
                for (b, v) in row.iter().enumerate() {
                    off[b + 1] += (v.to_bits() != 0) as u32;
                }
            }
        }
        for b in 0..s {
            off[b + 1] += off[b];
        }
        let n = off[s] as usize;
        let (mut src, mut trips) = (vec![0u32; n], vec![0f32; n]);
        let mut at = off.clone();
        for (a, row) in od.chunks_exact_mut(s).enumerate() {
            if !std::mem::take(&mut self.rows[a]) {
                continue;
            }
            for (b, v) in row.iter_mut().enumerate() {
                if v.to_bits() != 0 {
                    let j = at[b] as usize;
                    (src[j], trips[j]) = (a as u32, *v);
                    at[b] += 1;
                    *v = 0.0;
                }
            }
        }
        (self.off[kind], self.src[kind], self.trips[kind]) = (off, src, trips);
    }
}

/// `Loads` with a lane per purpose kind.
struct LaneLoads {
    seg: Vec<Lanes>,
    board: Vec<Lanes>,
    alight: Vec<Lanes>,
    rn_board: Vec<Lanes>,
    rn_alight: Vec<Lanes>,
    entry: Vec<Lanes>,
    exit: Vec<Lanes>,
    pax_min: [f64; LANES],
    dropped: [f64; LANES],
    /// `Loads::rn_fare_x` of every purpose together
    rn_fare_x: Vec<f32>,
    /// `Loads::rn_base_x` of every purpose together
    rn_base_x: Vec<f32>,
}

impl LaneLoads {
    fn zero(s: usize, nr: usize) -> LaneLoads {
        LaneLoads { seg: vec![ZERO; nr], board: vec![ZERO; s], alight: vec![ZERO; s], rn_board: vec![ZERO; nr], rn_alight: vec![ZERO; nr], entry: vec![ZERO; s], exit: vec![ZERO; s], pax_min: [0.0; LANES], dropped: [0.0; LANES], rn_fare_x: vec![0.0; nr], rn_base_x: vec![0.0; nr] }
    }
    fn lane(&self, k: usize) -> Loads {
        let f = |v: &[Lanes]| v.iter().map(|x| x[k]).collect();
        Loads { seg: f(&self.seg), board: f(&self.board), alight: f(&self.alight), rn_board: f(&self.rn_board), rn_alight: f(&self.rn_alight), entry: f(&self.entry), exit: f(&self.exit), pax_min: self.pax_min[k], dropped: self.dropped[k], rn_fare_x: vec![0.0; self.seg.len()], rn_base_x: vec![0.0; self.seg.len()] }
    }
}

trait NodeIx: Copy {
    fn ix(self) -> usize;
}
impl NodeIx for u16 {
    #[inline(always)]
    fn ix(self) -> usize {
        self as usize
    }
}
impl NodeIx for u32 {
    #[inline(always)]
    fn ix(self) -> usize {
        self as usize
    }
}

/// `kernel::assign_with_transfers` for every purpose in one walk of each destination's strategy
/// (T-433): each lane does the kernel's `DestWalk` arithmetic in its order, so lane k is the
/// assignment of kind k's trips alone to the bit (`lanes_match_the_kernel_assignment` checks it;
/// a change to `DestWalk` is made here too). The transfers count every purpose's riders together,
/// their lanes summed before the split onto departures (DECISIONS.md, T-433).
fn assign_lanes(g: &Graph, sk: &Skims, cols: &Columns, ix: &XferIndex, xfer: &mut [f32]) -> LaneLoads {
    let (s, n) = (sk.s, sk.n);
    let mut l = LaneLoads::zero(s, n - s);
    let np = sk.most_change_nodes();
    let mut flow = vec![ZERO; n + np];
    let counting = !(cfg!(test) && XFER_OFF.load(std::sync::atomic::Ordering::Relaxed));
    let mut head = if counting { vec![NONE; s + np] } else { vec![] };
    let mut rec: Vec<(u32, f32, u32)> = vec![];
    let mut use_k: Vec<(u32, f32)> = vec![];
    let mut dep: Vec<(u32, f32)> = vec![];
    let mut km: Vec<f32> = vec![];
    let mut fxq: Vec<f32> = vec![];
    let mut mb: Vec<f32> = vec![];
    let mut zw = ZoneWork::default();
    let bent = !g.fare_curve.flat();
    // T-3578
    let based = !g.rn_base_mul.is_empty();
    let used: Vec<(usize, &[u32], &[u32], &[f32])> = cols.off.iter().enumerate().filter(|(_, o)| !o.is_empty()).map(|(k, o)| (k, &o[..], &cols.src[k][..], &cols.trips[k][..])).collect();
    for dst in 0..s {
        let mut total = ZERO;
        for &(k, off, srcs, trips) in &used {
            for j in off[dst] as usize..off[dst + 1] as usize {
                let (src, v) = (srcs[j] as usize, trips[j]);
                flow[src][k] = v;
                l.entry[src][k] += v;
                total[k] += v;
            }
        }
        add_lanes(&mut l.exit[dst], &total);
        let slot = sk.slot[dst];
        if slot == NONE {
            for k in 0..LANES {
                l.dropped[k] += total[k] as f64;
            }
            note_dropped(dst, total.iter().map(|&x| x as f64).sum());
        }
        if total != ZERO && slot != NONE {
            let slot = slot as usize;
            if counting {
                head.fill(NONE);
                rec.clear();
            }
            // T-3718: as the kernel's `DestAssign::walk`, riders starting with a walk board where it ends
            // (all taken before any is put, so none walks on from a station that walks too)
            let start = &sk.start[slot];
            if !start.is_empty() {
                let took: Vec<Lanes> = start.iter().map(|&(a, _)| std::mem::replace(&mut flow[a as usize], ZERO)).collect();
                for (&(_, b), f) in start.iter().zip(&took) {
                    add_lanes(&mut flow[b as usize], f);
                }
            }
            if bent || based {
                let st = sk.strategy(slot);
                trip_km(g, st, dst, &mut km, &mut dep);
                // T-3758: under fare zones each trip's fare follows its rides
                if !g.fare_curve.zones.is_empty() {
                    let hops = if g.rn_kmw.is_empty() { &g.rn_km } else { &g.rn_kmw };
                    zw.run(g, st, dst, &g.rn_km, &g.rn_kmw, &mut dep);
                    zw.spread(g, st, dst, |src| flow[src].iter().sum(), hops, if counting { g.xfer_fare } else { 0.0 }, &mut dep, &mut l.rn_fare_x);
                } else if bent {
                    board_extra(g, st, dst, |src| flow[src].iter().sum(), &km, &mut dep, &mut fxq, &mut l.rn_fare_x);
                }
                if based {
                    trip_base_mul(g, st, dst, &mut mb, &mut dep);
                    board_base(g, st, dst, |src| flow[src].iter().sum(), &km, &mb, &mut dep, &mut fxq, &mut l.rn_base_x);
                }
            }
            let mut w = LaneWalk { g, s, n, dst, bits: &sk.board[slot][..], cn: &sk.change[slot], sh: &sk.share[slot], flow: &mut flow, l: &mut l, head: &mut head, rec: &mut rec, use_k: &mut use_k, dep: &mut dep, xfer: if counting { Some((ix, &mut *xfer)) } else { None } };
            match (&sk.next[slot], &sk.order[slot]) {
                (NodeIds::Short(next), NodeIds::Short(order)) => w.run(next, order),
                (NodeIds::Long(next), NodeIds::Long(order)) => w.run(next, order),
                _ => unreachable!("a destination's ids in two widths"),
            }
        }
        // the walk leaves zero every node it took flow from; the rest set here
        flow[dst] = ZERO;
        for &(_, off, srcs, _) in &used {
            for j in off[dst] as usize..off[dst + 1] as usize {
                flow[srcs[j] as usize] = ZERO;
            }
        }
        debug_assert!(flow.iter().all(|f| *f == ZERO));
    }
    l
}

struct LaneWalk<'a> {
    g: &'a Graph,
    s: usize,
    n: usize,
    dst: usize,
    bits: &'a [u64],
    cn: &'a ChangeNodes,
    sh: &'a Shares,
    flow: &'a mut [Lanes],
    l: &'a mut LaneLoads,
    head: &'a mut [u32],
    rec: &'a mut Vec<(u32, f32, u32)>,
    use_k: &'a mut Vec<(u32, f32)>,
    dep: &'a mut Vec<(u32, f32)>,
    xfer: Option<(&'a XferIndex, &'a mut [f32])>,
}

impl LaneWalk<'_> {
    #[inline(always)]
    fn run<I: NodeIx>(&mut self, next: &[I], order: &[I]) {
        let LaneWalk { g, s, n, dst, bits, cn, sh, ref mut flow, ref mut l, ref mut head, ref mut rec, ref mut use_k, ref mut dep, ref mut xfer } = *self;
        let end = n + cn.len();
        for &v in order.iter().skip(1).rev() {
            let v = v.ix();
            let f = flow[v];
            if f == ZERO {
                continue;
            }
            flow[v] = ZERO;
            if v < s || v >= n {
                let st = departures(g, bits, cn, sh, v, dep);
                let hx = if v < s { v } else { s + v - n };
                let sum: f32 = dep.iter().map(|x| x.1).sum();
                if sum == 0.0 {
                    continue;
                }
                add_lanes(&mut l.board[st], &f);
                for &(e, a) in dep.iter() {
                    let to = g.adj_to[e as usize] as usize;
                    let share: Lanes = std::array::from_fn(|k| f[k] * a / sum);
                    add_lanes(&mut l.rn_board[to - s], &share);
                    let nx = next[to].ix();
                    if nx >= s && nx < n {
                        add_lanes(&mut flow[to], &share);
                    } else {
                        // as the kernel's DestWalk: a boarding rides a stop first (T-1055)
                        let r = to - s;
                        add_lanes(&mut flow[g.rn_next[r] as usize], &share);
                        add_lanes(&mut l.seg[r], &share);
                        let ride = g.rn_ride[r];
                        for k in 0..LANES {
                            l.pax_min[k] += (share[k] * ride) as f64;
                        }
                    }
                }
                if head.get(hx).is_some_and(|&h| h != NONE) {
                    use_k.clear();
                    for &(e, b) in dep.iter() {
                        if b > 0.0 {
                            use_k.push((e - g.adj_off[st], b / sum));
                        }
                    }
                    let x = &mut xfer.as_mut().unwrap().1;
                    let mut i = head[hx];
                    while i != NONE {
                        let (at, fin, nx) = rec[i as usize];
                        for &(k, share) in use_k.iter() {
                            x[(at + k) as usize] += fin * share;
                        }
                        i = nx;
                    }
                }
            } else {
                let to = next[v].ix();
                if to >= end {
                    continue;
                }
                add_lanes(&mut flow[to], &f);
                if to >= s && to < n {
                    add_lanes(&mut l.seg[v - s], &f);
                    let ride = g.rn_ride[v - s];
                    for k in 0..LANES {
                        l.pax_min[k] += (f[k] * ride) as f64;
                    }
                } else {
                    add_lanes(&mut l.alight[g.rn_station[v - s] as usize], &f);
                    add_lanes(&mut l.rn_alight[v - s], &f);
                    let (st, hx) = if to < s { (to, to) } else { (cn.station(to - n), s + to - n) };
                    if st != dst {
                        if let Some((ix, _)) = xfer.as_ref() {
                            let e = (g.adj_off[v] as usize..g.adj_off[v + 1] as usize).find(|&e| g.adj_to[e] as usize == st).unwrap();
                            rec.push((ix.at[e], f.iter().fold(0.0, |a, &b| a + b), head[hx]));
                            head[hx] = (rec.len() - 1) as u32;
                        }
                    }
                }
            }
        }
    }
}

/// T-2196: the fans' rides on the ferries (`FanCosts`), per purpose kind and port pair: riders, those
/// whose trip starts at the port boarded and those whose trip ends at the port left. Their rides
/// to and from the ports are in the assignment's station pairs; here each ride is put on the ferry's
/// route nodes, and the stations' entries and exits are set right (the rides to and from the ports
/// counted a trip each).
fn add_fan_rides(g: &Graph, fc: &FanCosts, rides: &[[f32; 3]], l: &mut LaneLoads) {
    let s = g.n_st;
    let np = fc.np();
    for (at, &[x, from, to]) in rides.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        let (k, ij) = (at / (np * np), at % (np * np));
        let (p, q) = (fc.ports[ij / np] as usize, fc.ports[ij % np] as usize);
        let (rb, ra) = (fc.ride[ij].0 as usize, fc.ride[ij].1 as usize);
        l.board[p][k] += x;
        l.rn_board[rb][k] += x;
        let mut r = rb;
        while r != ra {
            l.seg[r][k] += x;
            l.pax_min[k] += (x * g.rn_ride[r]) as f64;
            r = g.rn_next[r] as usize - s;
        }
        l.alight[q][k] += x;
        l.rn_alight[ra][k] += x;
        l.entry[p][k] += from;
        l.exit[p][k] = (l.exit[p][k] - (x - from)).max(0.0);
        l.exit[q][k] += to;
        l.entry[q][k] = (l.entry[q][k] - (x - to)).max(0.0);
    }
}

#[cfg(test)]
thread_local! {
    /// Test switch (T-433): every pass also assigns each purpose alone with the kernel and
    /// compares.
    static CHECK_LANES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Lane k of `lanes` against `kernel::assign` of kind k's trips alone, to the bit; the transfers
/// against the kernel's, purpose after purpose, to f32 rounding.
#[cfg(test)]
fn check_lanes(g: &Graph, sk: &Skims, cols: &Columns, ix: &XferIndex, lanes: &LaneLoads, xfer: &[f32]) {
    let s = sk.s;
    let mut want = vec![0.0f32; ix.len];
    for (k, off) in cols.off.iter().enumerate() {
        if off.is_empty() {
            continue;
        }
        let mut od = vec![0.0f32; s * s];
        for b in 0..s {
            for j in off[b] as usize..off[b + 1] as usize {
                od[cols.src[k][j] as usize * s + b] = cols.trips[k][j];
            }
        }
        let r = assign_with_transfers(g, sk, &od, ix, &mut want);
        let got = lanes.lane(k);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (name, a, b) in [("seg", &r.seg, &got.seg), ("board", &r.board, &got.board), ("alight", &r.alight, &got.alight), ("rn_board", &r.rn_board, &got.rn_board), ("rn_alight", &r.rn_alight, &got.rn_alight), ("entry", &r.entry, &got.entry), ("exit", &r.exit, &got.exit)] {
            assert_eq!(bits(a), bits(b), "kind {k}: {name}");
        }
        assert_eq!(r.pax_min.to_bits(), got.pax_min.to_bits(), "kind {k}: pax_min");
    }
    for (a, b) in want.iter().zip(xfer) {
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1e-3), "transfers {a} against {b}");
    }
}

struct Period {
    net: super::network::Network,
    p: Params,
    g: Graph,
    loads: Loads,
    /// per purpose kind, as `totals`
    parts: Vec<Part>,
    probability: Vec<[f32; 2]>,
    round: usize,
    ms: f64,
    fac: Vec<f32>,
    uniform: bool,
    /// `kernel::settled` (T-434)
    seen: Vec<f32>,
    trips: f64,
    rail: f64,
    /// T-1300: `ModeOut::sense`, averaged like the shares
    rail_d: FareSense,
    walk: f64,
    /// And from walking the whole way, by purpose (T-509's walk shares).
    walk_lost: Vec<f64>,
    /// T-2214: the trips no way serves (`EverydayApi::unr_total`), and the rail trips between two
    /// land parts by purpose, averaged like `walk_lost`.
    unr: f64,
    unr_lost: Vec<f64>,
    /// Transfers platform to platform, every purpose together (T-176), averaged like the loads.
    xi: XferIndex,
    xfer: Vec<f32>,
    /// T-1543: the part of the pairs solved (`DemandApi::set_part`), as the commutes' part of the
    /// origins: the pairs dealt round-robin, the trips and the walking with no rail in the first
    /// part, so the parts' figures add up to the whole's.
    part: (u32, u32),
}

#[wasm_bindgen]
pub struct EverydayApi {
    engine: DemandApi,
    destinations: Vec<u32>,
    edge_pair: Vec<u32>,
    pairs: Vec<Pair>,
    /// Each subzone's part of its zone for walks round water (T-700): its busiest one.
    sz_part: Vec<u8>,
    per: Vec<Option<Period>>,
    pub(super) totals: Vec<f64>,
    /// Trips walking the whole way with no rail, by purpose (T-558); the
    /// parameters as at opening (`ep`).
    walks: Vec<f64>,
    /// T-2214: trips between two land parts (`Params::parts`), which nothing but rail serves, by
    /// purpose.
    unrs: Vec<f64>,
    /// The everyday layer's parameters as at opening (`Params::everyday`), and per zone its
    /// streets' and main roads' minutes a km and its parking: the samples' choice with no rail.
    ep: Params,
    wplace: Vec<(f32, f32)>,
    wpark: Vec<(f32, f32, f32)>,
    /// trip kilometres by purpose, for `info` (summed once at opening, T-172)
    km: Vec<f64>,
    /// T-2365: `totals`, `walks` and `unrs` by length (`lengths::LenSums` each), purpose by purpose.
    pub(super) lens: Vec<f64>,
    /// Optional enrollment budgets: school generation samples homes FROM each activity site.
    school_enrollment: Vec<f32>,
    university_enrollment: Vec<f32>,
    /// T-142, airports: each cell's share of the ground trips' home and visitor ends (sums to
    /// 1), and per origin zone the airports' normalised draw from there (`airport_draw`), so a
    /// cell's airport trips are `airport_origin[c] x airport_scale[zone]`. Empty without airports.
    airport_origin: Vec<f32>,
    /// T-4658: the share of each origin cell's airport trips whose home end is a visitor's (jobs and leisure
    /// jobs of the mix, not residents): shown with the terminal as home and the cell as destination
    /// (`modes_flow`, `selection_parts`); 0 where `airport_origin` is. Empty without airports.
    airport_visitor: Vec<f32>,
    airport_scale: Vec<f64>,
    /// T-3502: per zone, an airport's reach there (`fade_to`); empty while every airport's is
    /// `AIR_REACH_M` (`local_share`)
    airport_reach: Vec<f32>,
    /// T-263, attractions, as the airports': visitors' home and lodging ends, and the draw.
    attraction_origin: Vec<f32>,
    attraction_scale: Vec<f64>,
    /// Each attraction given to `beside_with` that lies in this pack: its index there, its cell
    /// and its visits a weekday.
    attractions: Vec<(u32, u32, f32)>,
    /// T-2196: which lines are ferries (`set_ferry`), by `set_network`'s line; empty with none.
    ferry: Vec<bool>,
    /// Where each purpose's samples start in `destinations` (one more entry than purposes),
    /// purpose by purpose.
    start: Vec<usize>,
    /// Per purpose, the cells with a budget for it (ascending), the only ones holding samples
    /// (T-395: about half of all cells x purposes have none).
    live: Vec<Vec<u32>>,
    /// Per purpose, where each `live` cell's samples start in `destinations`, and one more entry
    /// (`Sampling::count` of them, T-397).
    first: Vec<Vec<u32>>,
    /// Per purpose and `live` cell, its drawn samples' count over their `spread` sum: the cell's
    /// samples keep the total equal shares gave them (T-1874).
    norm: Vec<Vec<f32>>,
    /// The last `owner` answer: the sample loops go in order, so the next is that one or close.
    at: std::cell::Cell<(usize, usize)>,
    /// `Params::everyday_rate` as at opening: the samples and totals were drawn with it.
    rate: [f32; KIND_COUNT],
    /// T-1175: per purpose, each zone's share of its outings that stay in the pack (the pack's
    /// `everyday_kept_<purpose>`; the rest cross a zone line in the regional layer), by the zone
    /// of the sample's fixed end. Empty: all of them.
    kept: Vec<Vec<f32>>,
}

impl EverydayApi {
    /// The parameters every period starts from (checks; to change before `set_network`).
    pub fn params_mut(&mut self) -> &mut Params {
        self.engine.params_mut()
    }
    /// Rail trips starting at each demand station (first boarding) in period `q`, every purpose
    /// (checks: T-509's station entries).
    pub fn entries(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|v| v.as_ref()).map_or(vec![], |s| s.loads.entry.clone())
    }
    /// As `DemandApi::transfers` (T-176): every purpose's transfers over the periods held.
    pub fn transfers(&self, sel: &[u8]) -> Vec<f32> {
        let Some(svc) = self.engine.svc.as_ref() else { return vec![] };
        let dsel = svc.in_any(sel);
        let mut out = vec![];
        for st in self.per.iter().flatten() {
            transfer_pairs(&st.g, &st.xi, &st.xfer, &dsel, &mut out);
        }
        svc.out_pairs(out, sel)
    }
    /// `cell_modes` for one purpose kind only (T-158's display filter).
    pub fn cell_modes_of(&self, kind: u32) -> Vec<f32> {
        self.modes_of(Some(kind as usize), WEEKDAY)
    }
}

/// What the trip explorer reads of one everyday trip in a solved period (T-586, trip.rs
/// `EverydayApi::trip`).
pub(crate) struct TripInputs<'a> {
    pub engine: &'a DemandApi,
    pub g: &'a Graph,
    pub p: &'a Params,
    pub round: usize,
    /// The purpose's subzone pair of the two cells, if any sample joins them: its mean distance
    /// (metres) and trips a day, both directions.
    pub pair: Option<(f32, f32)>,
    /// The two cells' share walking the whole way with no rail (`no_rail`).
    pub no_rail: f32,
    /// The purpose's weight on the car (`car_mul`, T-3624).
    pub car_mul: f32,
    /// The walk around water between the subzones' zones (T-275), as the pass weighs it.
    pub walk_factor: f32,
    /// The same between the two cells (T-720: the explorer's own trip).
    pub walk_factor_cells: f32,
}

impl EverydayApi {
    pub(crate) fn engine(&self) -> &DemandApi {
        &self.engine
    }
    /// Purpose `kind` from home cell `c` to activity cell `d` in period `q`; None unless solved.
    pub(crate) fn trip_inputs(&self, kind: usize, q: usize, c: usize, d: usize) -> Option<TripInputs<'_>> {
        let st = self.per.get(q)?.as_ref()?;
        let sz = self.engine.sz.as_ref();
        let (u, v) = sz.map_or((NONE, NONE), |s| (s.cell[c], s.cell[d]));
        let pair = if u == NONE || v == NONE {
            None
        } else {
            self.pairs.iter().find(|x| x.kind() as usize == kind && x.u() == u && x.v == v).map(|x| (x.distance, x.trips))
        };
        let walk_factor = match sz {
            Some(s) if u != NONE && v != NONE => self.walk_factor_sz(s, u as usize, v as usize),
            _ => self.walk_factor(c, d),
        };
        let walk_factor_cells = self.walk_factor(c, d);
        Some(TripInputs { engine: &self.engine, g: &st.g, p: &st.p, round: st.round, pair, no_rail: self.no_rail(kind, c, d, self.distance(c, d)), car_mul: car_mul(kind), walk_factor, walk_factor_cells })
    }
    /// One sample of every subzone pair: its purpose, home and activity cells, and the pair's
    /// rail chance outward in period `q` (trip.rs's check).
    #[cfg(test)]
    pub(crate) fn pair_samples(&self, q: usize) -> Vec<(usize, usize, usize, f32)> {
        let Some(st) = self.per.get(q).and_then(|v| v.as_ref()) else { return vec![] };
        let mut seen = vec![false; self.pairs.len()];
        let mut out = vec![];
        for k in 0..self.edge_pair.len() {
            let pi = self.edge_pair[k];
            if pi == NONE || seen[pi as usize] {
                continue;
            }
            seen[pi as usize] = true;
            if let Some((kind, c, d, _, _)) = self.edge(k) {
                out.push((kind, c, d, st.probability[pi as usize][0]));
            }
        }
        out
    }
}

impl EverydayApi {
    /// Trips, walking trips and trip kilometres by purpose, over destination samples `r` (see
    /// `chunks`).
    #[inline(never)]
    fn add_totals(&mut self, r: std::ops::Range<usize>) {
        for k in r {
            let Some((kind, c, d, share)) = self.ends(k) else { continue };
            let distance = self.distance(c, d);
            let (w, walk) = self.weight(kind, share, c, d, distance);
            self.totals[kind] += w as f64;
            self.walks[kind] += (w * walk) as f64;
            if self.apart(c, d) {
                self.unrs[kind] += w as f64;
            }
            self.km[kind] += distance as f64 * w as f64 / 1000.0;
            let (km, o) = (distance / 1000.0, kind * 6 * N_LEN);
            add_in(km, w as f64, &mut self.lens[o..o + 2 * N_LEN]);
            add_in(km, (w * walk) as f64, &mut self.lens[o + 2 * N_LEN..o + 4 * N_LEN]);
            if self.apart(c, d) {
                add_in(km, w as f64, &mut self.lens[o + 4 * N_LEN..o + 6 * N_LEN]);
            }
        }
    }
    /// T-2214: cells c and d are on two land parts.
    #[inline]
    fn apart(&self, c: usize, d: usize) -> bool {
        self.ep.parts.as_ref().is_some_and(|pp| pp.cell[c] != pp.cell[d])
    }
    /// A sample's share walking the whole way with no rail (T-558, `Params::walk_no_rail`),
    /// against the car each way (parking at the far end, the car times purpose `kind`'s
    /// `car_mul`): the two ways' mean.
    fn no_rail(&self, kind: usize, c: usize, d: usize, distance: f32) -> f32 {
        let p = &self.ep;
        let z = &self.engine.z;
        let (hz, az) = (z.cell_zone[c] as usize, z.cell_zone[d] as usize);
        let cw = p.walk_trip_cost(distance * self.walk_factor(c, d) / 1000.0);
        if cw >= NO_WALK || self.apart(c, d) {
            return 0.0;
        }
        let mut out = 0.0;
        // T-854: the household's car is parked at home, so both ways pay the home end's parking
        let hp = p.home_park_cell(c);
        let cm = car_mul(kind);
        for (u, v) in [(hz, az), (az, hz)] {
            let f = p.drive_factor(u, v);
            let (fixed, paid, free) = self.wpark[v];
            let road = p.car_drive(p.drive_min_f(distance, f, self.wplace[u], self.wplace[v]), distance * 0.001 * f) + fixed + hp;
            out += 0.5 * p.walk_no_rail(road * cm, paid * cm, free, cw);
        }
        out
    }
    /// T-275: the walk goes around water between cells c and d.
    fn walk_factor(&self, c: usize, d: usize) -> f32 {
        self.engine.gr.walk_factor_cells(&self.engine.z, c, d)
    }
    /// The same between subzones u and v, each at its busiest part of its zone (T-700).
    fn walk_factor_sz(&self, sz: &Subzones, u: usize, v: usize) -> f32 {
        let part = |s: usize| self.sz_part.get(s).copied().unwrap_or(0);
        self.engine.gr.wroutes.as_ref().map_or(1.0, |r| r.walk_factor_parts(sz.zone[u] as usize, part(u), sz.zone[v] as usize, part(v))).max(1.0)
    }
    /// `sz_part` for the present subzones.
    fn set_sz_part(&mut self) {
        let (Some(sz), Some(r)) = (self.engine.sz.as_ref(), self.engine.gr.wroutes.as_ref()) else {
            self.sz_part.clear();
            return;
        };
        let pop = self.engine.pop();
        let np = r.parts_max();
        let mut w = vec![0f32; sz.n * np];
        for (c, &s) in sz.cell.iter().enumerate() {
            if s != NONE {
                w[s as usize * np + r.part(c) as usize] += pop[c] + 1e-3;
            }
        }
        self.sz_part = w.chunks_exact(np).map(|v| (0..np).fold(0, |b, p| if v[p] > v[b] { p } else { b }) as u8).collect();
    }
    /// Join destination samples `r` to the subzone pairs they fall in (for `set_network`).
    #[inline(never)]
    fn index_edges(&mut self, r: std::ops::Range<usize>, index: &mut PairIndex) {
        for k in r {
            let Some((kind, c, d, share)) = self.ends(k) else {
                continue;
            };
            let Some(sz) = &self.engine.sz else { return };
            let (u, v) = (sz.cell[c], sz.cell[d]);
            // both ends in a subzone first: the weights cost an exp and a square root
            // the home end walks or rides (T-389), the activity end walks
            if u == NONE || v == NONE || sz.walk(v as usize).is_empty() {
                continue;
            }
            let distance = self.distance(c, d);
            let (w, pw) = self.weight(kind, share, c, d, distance);
            // a pair of weightless samples (a zone keeping none of a purpose, T-1257) would average
            // its distance and walking share as 0/0, NaN in every load it touches
            if !(w > 0.0) {
                continue;
            }
            let i = index.find_or_push(&mut self.pairs, kind as u32, u, v);
            if self.edge_pair.is_empty() {
                self.edge_pair.resize(self.destinations.len(), NONE);
            }
            self.edge_pair[k] = i;
            let pair = &mut self.pairs[i as usize];
            pair.trips += w;
            pair.walk += w * pw;
            pair.distance += w * distance;
        }
    }
    fn distance(&self, c: usize, d: usize) -> f32 {
        let city = &self.engine.city;
        ((city.x[c] - city.x[d]).powi(2) + (city.y[c] - city.y[d]).powi(2)).sqrt()
    }
    /// Destination sample `k`'s purpose, home cell, activity cell and its share of its fixed
    /// cell's trips.
    fn ends(&self, k: usize) -> Option<(usize, usize, usize, f32)> {
        let d = self.destinations[k];
        if d == NONE {
            return None;
        }
        let (kind, i) = self.owner(k);
        let fixed = self.live[kind][i] as usize;
        let at = self.first[kind][i] as usize;
        let per = self.first[kind][i + 1] as usize - at;
        let seed = cell_seed(self.engine.city.h3[fixed], kind, self.engine.lod.sampling.salt);
        let share = spread(seed, k - at) * self.norm[kind][i] / per as f32;
        Some(if site_anchored(kind) { (kind, d as usize, fixed, share) } else { (kind, fixed, d as usize, share) })
    }
    /// Sample `k`'s purpose and its fixed cell's index in `live`.
    fn owner(&self, k: usize) -> (usize, usize) {
        let (mut kind, mut i) = self.at.get();
        if k < self.first[kind][i] as usize {
            (kind, i) = (0, 0);
        }
        while self.start[kind + 1] <= k {
            kind += 1;
            i = 0;
        }
        let f = &self.first[kind];
        if f[i + 1] as usize <= k {
            i += 1;
            if f[i + 1] as usize <= k {
                i = f.partition_point(|&x| x as usize <= k) - 1;
            }
        }
        self.at.set((kind, i));
        (kind, i)
    }
    /// A sample's trips and walking share with no rail, from its ends, their distance and its
    /// share of its fixed cell's trips (`ends`).
    fn weight(&self, kind: usize, share: f32, c: usize, d: usize, distance: f32) -> (f32, f32) {
        let budget = match kind {
            2 => self.school_enrollment[d],
            3 => self.university_enrollment[d],
            AIRPORT => (self.airport_origin[c] as f64 * self.airport_scale[self.engine.z.cell_zone[c] as usize]) as f32,
            ATTRACTION => (self.attraction_origin[c] as f64 * self.attraction_scale[self.engine.z.cell_zone[c] as usize]) as f32,
            _ => self.engine.pop()[c],
        };
        let kept = self.kept.get(kind).filter(|k| !k.is_empty()).map_or(1.0, |k| k[self.engine.z.cell_zone[if site_anchored(kind) { d } else { c }] as usize]);
        let fade = if kind == AIRPORT && !self.airport_reach.is_empty() {
            fade_to(distance, self.airport_reach[self.engine.z.cell_zone[d] as usize])
        } else {
            local_share(distance)
        };
        let weight = budget * self.rate[kind] * share * fade * kept;
        (weight, self.no_rail(kind, c, d, distance))
    }
    fn edge(&self, k: usize) -> Option<(usize, usize, usize, f32, f32)> {
        let (kind, c, d, share) = self.ends(k)?;
        let (w, pw) = self.weight(kind, share, c, d, self.distance(c, d));
        Some((kind, c, d, w, pw))
    }
    /// Also returns the transfers, every purpose together, laid out by `ix` (T-176).
    /// Each pair's rail share both ways, the loads, the purposes' loads, the transfers, the walkers
    /// rail takes by purpose, (T-1300) the rail trips' fare sensitivity (`ModeOut::sense`) and
    /// (T-2214) the rail trips between two land parts by purpose, which no other way serves.
    fn pass(&self, g: &Graph, p: &Params, q: usize, ix: &XferIndex) -> (Vec<[f32; 2]>, Loads, Vec<Part>, Vec<f32>, Vec<f64>, FareSense, Vec<f64>) {
        let mut probability = vec![[0.0; 2]; self.pairs.len()];
        let s = g.n_st;
        let kinds = self.totals.len();
        let mut xfer = vec![0.0; ix.len];
        let mut walk_lost = vec![0.0f64; kinds];
        let mut unr_lost = vec![0.0f64; kinds];
        let mut rail_d = FareSense::default();
        let Some(sz) = &self.engine.sz else {
            let zero = Loads::zero(s, g.n - s);
            return (probability, zero.clone(), vec![Part::of(&zero); kinds], xfer, walk_lost, rail_d, unr_lost);
        };
        // Outward AND homeward destinations: every station either end of a pair can reach (T-142:
        // not every station, so a city with no pairs near the network, open in a worker beside
        // the one being built in, searches nothing; each destination's search is independent,
        // so this changes no result).
        let mut want = vec![false; s];
        // 1 an activity end, 2 a home end (walks and rides: the trip home alights there, T-389)
        let mut used = vec![0u8; sz.n];
        for pair in &self.pairs {
            used[pair.u() as usize] |= 2;
            used[pair.v as usize] |= 1;
        }
        for u in (0..sz.n).filter(|&u| used[u] != 0) {
            let r = if used[u] & 2 != 0 { sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize } else { sz.walk(u) };
            for k in r {
                want[sz.acc_st[k] as usize] = true;
            }
        }
        if !want.contains(&true) {
            let zero = Loads::zero(s, g.n - s);
            return (probability, zero.clone(), vec![Part::of(&zero); kinds], xfer, walk_lost, rail_d, unr_lost);
        }
        let (loads, parts) = with_skims(g, p, &want, |sk| {
            // The station pairs' `station_exp` in the pair's distance band (T-710) are worked out
            // for each pair as it comes, not as one table per band (stations² floats each, the
            // largest part of a solving worker's peak, T-3160): its costs gathered, then the exps
            // in one loop over them
            let ss = s * s;
            // One station-pair matrix, filled by one purpose's pairs (they are
            // stored purpose by purpose) and packed into its columns; then one walk of each
            // destination's strategy assigns every purpose, each kept apart for the display filter
            // (T-158, T-433). Their sum is the total.
            assert!(kinds <= LANES);
            let mut od = vec![0.0; s * s];
            let mut cols = Columns::new(kinds, s);
            let mut od_kind = usize::MAX;
            let mut od_used = false;
            // per band (T-710) and subzone: the cheapest walk and each walk's weight at it; and
            // for a home with rides (T-389), the cheapest of walks and rides and every entry's
            // weight at that
            let bands: Vec<(f32, f32)> = (0..p.n_bands()).map(|b| p.band(b)).collect();
            let na = sz.acc_st.len();
            let mut min = vec![0.0; sz.n];
            let mut min_r = vec![f32::INFINITY; sz.n];
            // `min_r` as the access bound sees it (`Subzones::bound_min`)
            let mut min_rb = vec![f32::INFINITY; sz.n];
            let mut accs = vec![0.0; bands.len() * na];
            let mut acc_rs = vec![0.0; bands.len() * na];
            let lowest = |r: std::ops::Range<usize>| sz.acc_w[r].iter().copied().fold(f32::INFINITY, f32::min);
            for u in 0..sz.n {
                let r = sz.walk(u);
                min[u] = lowest(r.clone());
                let all = sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize;
                if !sz.ride(u).is_empty() {
                    min_r[u] = lowest(all.clone());
                    min_rb[u] = sz.bound_min(&p, u);
                }
                for (b, &(th, _)) in bands.iter().enumerate() {
                    for k in r.clone() {
                        accs[b * na + k] = fast_exp(-th * (sz.acc_w[k] - min[u]));
                    }
                    if !sz.ride(u).is_empty() {
                        for k in all.clone() {
                            acc_rs[b * na + k] = fast_exp(-th * (sz.acc_w[k] - min_r[u]));
                        }
                    }
                }
            }
            let ride_m = p.ride_min_km * 1000.0;
            let rule = p.walk_rule > 0.0 && sk.walk.len() == ss;
            // T-1059: per subzone, the most its trips take before their last station (in metres at
            // walking's pace, T-2265), and the most they walk from one: a pair within its distance
            // on both counts keeps every pair (and per access entry its way to the station, and
            // that plus the most its station takes on)
            let (mut acc_walk, mut acc_from) = (vec![0f32; if rule { na } else { 0 }], vec![0f32; if rule { na } else { 0 }]);
            let (mut rule_from, mut rule_to) = (vec![0f32; if rule { sz.n } else { 0 }], vec![0f32; if rule { sz.n } else { 0 }]);
            if rule {
                for u in 0..sz.n {
                    for k in sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize {
                        acc_walk[k] = walked(sz, p, u, k);
                        acc_from[k] = acc_walk[k] + sk.walk_max[sz.acc_st[k] as usize] as f32;
                        rule_from[u] = rule_from[u].max(acc_from[k]);
                        rule_to[u] = rule_to[u].max(acc_walk[k]);
                    }
                }
            }
            let density = self.engine.z.density();
            let park: Vec<(f32, f32, f32)> = (0..self.engine.z.n).map(|j| p.park_parts(&self.engine.z, j)).collect();
            let (part, parts) = self.engine.part;
            // T-2196: the ferry fans' costs, only while any line is a ferry
            let fan_costs = if self.ferry.is_empty() { None } else { FanCosts::new(g, p, sk, &self.ferry) };
            let fans = fan_costs.as_ref();
            let mut fan_rides = vec![[0f32; 3]; fans.map_or(0, |fc| kinds * fc.np() * fc.np())];
            let mut fan_e: Vec<f32> = vec![];
            // per access entry of a pair's start, a bit per entry at its end the walking rule keeps
            let mut kept_rows: Vec<u32> = vec![];
            let mut pair_c: Vec<f32> = vec![];
            let mut pair_e: Vec<f32> = vec![];
            for (i, pair) in self.pairs.iter().enumerate() {
                if parts > 1 && i as u32 % parts != part {
                    continue;
                }
                if pair.kind() as usize != od_kind {
                    if od_used {
                        cols.pack(&mut od, s, od_kind);
                    }
                    od_kind = pair.kind() as usize;
                    od_used = false;
                }
                // the pair's distance band (T-710)
                let bd = p.band_of_d2(pair.distance * pair.distance);
                let (th, off) = bands[bd];
                let (acc, acc_r) = (&accs[bd * na..(bd + 1) * na], &acc_rs[bd * na..(bd + 1) * na]);
                // the home end: its walks, or on a trip of `ride_min_km` or more its walks and
                // rides (T-389, as the commute's `ride_offered` but on the pair's own distance);
                // the activity end walks
                let h = pair.u() as usize;
                let (hr, hm, hw, hb) = if pair.distance >= ride_m && min_r[h].is_finite() {
                    (sz.acc_off[h] as usize..sz.acc_off[h + 1] as usize, min_r[h], &acc_r, min_rb[h])
                } else {
                    (sz.walk(h), min[h], &acc, min[h])
                };
                let x = pair.v as usize;
                let (xr, xm) = (sz.walk(x), min[x]);
                // T-558: walking the whole way, over the pair's mean distance
                let walk_on = pair.distance * self.walk_factor_sz(sz, h, x);
                let cw = p.walk_trip_cost(walk_on / 1000.0);
                // T-2214: on two land parts rail is the only way, against a car on a bridge that
                // is not there, with no walk to compare with
                let apart = sz.apart(h, x);
                for direction in 0..2 {
                    let ((a, ma, wa), (b, mb, wb)) = if direction == 0 {
                        ((hr.clone(), hm, hw), (xr.clone(), xm, &acc))
                    } else {
                        ((xr.clone(), xm, &acc), (hr.clone(), hm, hw))
                    };
                    if hb + xm > p.pair_walk_max {
                        continue;
                    }
                    let (u, v) = if direction == 0 { (h, x) } else { (x, h) };
                    // T-1059: station pairs taking longer than walking there are no option, looked
                    // up once into a bit per pair for the passes below (T-2307)
                    let check = rule && rule_from[u] + rule_to[v] > walk_on && !apart && p.walk_rule_at(walk_on);
                    // every station pair's weight, and their sum as with the rule off
                    // (and each one's exp, `pair_e`, for the assignment below)
                    pair_c.clear();
                    pair_e.clear();
                    for ka in a.clone() {
                        let ia = sz.acc_st[ka] as usize;
                        let row = &sk.r[ia * s..(ia + 1) * s];
                        // (boarding and alighting at one station is no rail trip: `station_exp`'s zero diagonal)
                        pair_e.extend(b.clone().map(|kb| { let ib = sz.acc_st[kb] as usize; if ib == ia { f32::INFINITY } else { row[ib] } }));
                    }
                    // (every exp taken, then kept or zeroed: with a branch around it the load was 8% slower)
                    for e in pair_e.iter_mut() {
                        let x = fast_exp(-th * (*e - off));
                        *e = if e.is_finite() { x } else { 0.0 };
                    }
                    let mut all_sum = 0.0;
                    let mut es = pair_e.iter();
                    for ka in a.clone() {
                        for kb in b.clone() {
                            let c = wa[ka] * wb[kb] * *es.next().unwrap();
                            all_sum += c;
                            pair_c.push(c);
                        }
                    }
                    kept_rows.clear();
                    kept_rows.resize(a.len(), u32::MAX);
                    debug_assert!(b.len() <= 32);
                    let mut sum = all_sum;
                    if check {
                        // T-2324: the refused pairs' bits first, with no branch on each pair
                        // (refusals are common and come unpredictably), then the sums where any is
                        let mut any = 0u32;
                        for (ka, m) in a.clone().zip(kept_rows.iter_mut()) {
                            if acc_from[ka] + rule_to[v] <= walk_on {
                                continue;
                            }
                            let (x, row) = (acc_walk[ka], &sk.walk[sz.acc_st[ka] as usize * s..][..s]);
                            let mut r = 0u32;
                            for (j, kb) in b.clone().enumerate() {
                                // `walk_ok`, both tests taken
                                let w = row[sz.acc_st[kb] as usize];
                                let ok = (w != u16::MAX) & (x + w as f32 + acc_walk[kb] <= walk_on);
                                r |= (!ok as u32) << j;
                            }
                            *m = !r;
                            any |= r;
                        }
                        if any != 0 {
                            // T-2307: a sliver refused is let be (`WALK_SLIVER`); each sum in the
                            // pairs' order, a 0 added for each pair the other takes
                            let (mut kept, mut bad) = (0.0f32, 0.0f32);
                            for (&m, cs) in kept_rows.iter().zip(pair_c.chunks_exact(b.len())) {
                                for (j, &c) in cs.iter().enumerate() {
                                    let k = (m >> j & 1) as f32;
                                    kept += c * k;
                                    bad += c * (1.0 - k);
                                }
                            }
                            if bad > WALK_SLIVER * all_sum {
                                sum = kept;
                            } else {
                                kept_rows.fill(u32::MAX);
                            }
                        }
                    }
                    let (a0, b0) = (a.start, b.start);
                    let keep = |ka: usize, kb: usize| kept_rows[ka - a0] >> (kb - b0) & 1 != 0;
                    let nb = b.len();
                    let er = |ka: usize, kb: usize| pair_e[(ka - a0) * nb + kb - b0];
                    // T-3888: the walk tier rides where the rule keeps no pair too
                    let t = if apart || all_sum < 1e-30 { 0.0 } else { p.tier_at(cw) };
                    let kept = sum >= 1e-30;
                    if !kept && t == 0.0 {
                        continue;
                    }
                    // T-2196: the fans' sum, where a ferry is the fans' cheaper way between any
                    // of the pair's station pairs; elsewhere they choose as everyone does
                    let fan_share = FAN_SHARES[pair.kind() as usize];
                    let mut fan = fans.filter(|fc| kept && fan_share > 0.0 && a.clone().any(|ka| fc.row[sz.acc_st[ka] as usize]) && b.clone().any(|kb| fc.col[sz.acc_st[kb] as usize]));
                    let mut sum_f = sum;
                    if let Some(fc) = fan {
                        // each station pair's exp of the fans' cost where it is theirs, for the
                        // assignment below
                        let mut any = false;
                        fan_e.clear();
                        for ka in a.clone() {
                            let row = sz.acc_st[ka] as usize * s;
                            for kb in b.clone() {
                                let at = row + sz.acc_st[kb] as usize;
                                let mut e = 0.0;
                                if fc.via[at] != NO_FAN && keep(ka, kb) {
                                    any = true;
                                    e = fast_exp(-th * (fc.cost[at] - off));
                                    sum_f += wa[ka] * wb[kb] * (e - er(ka, kb));
                                }
                                fan_e.push(e);
                            }
                        }
                        if !any {
                            fan = None;
                        }
                    }
                    let (fixed, paid, free) = park[sz.zone[v] as usize];
                    let f = if apart { p.road_detour } else { p.drive_factor(sz.zone[u] as usize, sz.zone[v] as usize) };
                    let road = p.car_drive(
                        p.drive_min_f(pair.distance, f, p.place_min_per_km(density[sz.zone[u] as usize]), p.place_min_per_km(density[sz.zone[v] as usize])),
                        pair.distance * 0.001 * f,
                    ) + fixed
                        + sz.home_park[h];
                    // T-3624: the purpose's weight on the car, before anything reads it
                    let cm = car_mul(pair.kind() as usize);
                    let (road, paid) = (road * cm, paid * cm);
                    let rail = if kept { ma + mb + p.fare_min - fast_ln(sum) / th + off } else { f32::INFINITY };
                    let rail_all = if t > 0.0 { ma + mb + p.fare_min - fast_ln(all_sum) / th + off } else { rail };
                    let bt = p.mode_beta(road);
                    let uw = bt * (road - cw) + p.asc_walk();
                    let choice = |rail: f32| {
                        if apart {
                            return (p.bound_share(rail, road, paid, free), p.bound_share(rail + FARE_D_MIN, road, paid, free));
                        }
                        let util = bt * (road - rail) + p.asc_rail;
                        let pr = p.tier_choice(t, kept, util, uw, bt, paid, free, rail, rail_all, road);
                        let prd = p.tier_choice(t, kept, util - bt * FARE_D_MIN, uw, bt, paid, free, rail + FARE_D_MIN, rail_all + FARE_D_MIN, road);
                        (pr, prd)
                    };
                    // T-3888: the walk tier's part of the rail share, loaded on every pair
                    let pr_t = if t > 0.0 { t * p.ratio_mix(rail_all, road, paid, free) } else { 0.0 };
                    let (pr0, prd0) = choice(rail);
                    // the fans' rail share beside everyone else's
                    let fan_pr = fan.map(|_| choice(ma + mb + p.fare_min - fast_ln(sum_f) / th + off));
                    let (pr, prd) = match fan_pr {
                        None => (pr0, prd0),
                        Some((pf, pdf)) => ((1.0 - fan_share) * pr0 + fan_share * pf, (1.0 - fan_share) * prd0 + fan_share * pdf),
                    };
                    probability[i][direction] = pr;
                    let share = if direction == 0 {
                        OUTWARD[pair.kind() as usize][q]
                    } else {
                        RETURN[pair.kind() as usize][q]
                    };
                    let (dd, km) = ((pair.trips * share * (prd - pr)) as f64 / FARE_D_MIN as f64, pair.distance as f64 / 1000.0);
                    rail_d.d += dd;
                    rail_d.d_km += dd * km;
                    rail_d.km += (pair.trips * share * pr) as f64 * km;
                    // T-558: rail takes its share of the pair's walking with no rail, as the
                    // samples' sums and views have it
                    walk_lost[pair.kind() as usize] += (pair.trips * share * pr * pair.walk) as f64;
                    if apart {
                        unr_lost[pair.kind() as usize] += (pair.trips * share * pr) as f64;
                    }
                    od_used = true;
                    if pr_t > 0.0 {
                        let trips = pair.trips * share * pr_t / all_sum;
                        let mut c = pair_c.iter();
                        for ka in a.clone() {
                            let ia = sz.acc_st[ka] as usize;
                            cols.rows[ia] = true;
                            for kb in b.clone() {
                                od[ia * s + sz.acc_st[kb] as usize] += trips * *c.next().unwrap();
                            }
                        }
                    }
                    if !kept {
                        continue;
                    }
                    let (Some(fc), Some((pf, _))) = (fan, fan_pr) else {
                        let trips = pair.trips * share * (pr - pr_t) / sum;
                        for ka in a.clone() {
                            cols.rows[sz.acc_st[ka] as usize] = true;
                            for kb in b.clone() {
                                if !keep(ka, kb) {
                                    continue;
                                }
                                let ia = sz.acc_st[ka] as usize;
                                let ib = sz.acc_st[kb] as usize;
                                od[ia * s + ib] += trips * wa[ka] * wb[kb] * er(ka, kb);
                            }
                        }
                        continue;
                    };
                    // everyone else's trips by the ordinary costs; the fans' by theirs, those
                    // riding a ferry as the rides to and from its ports, the ride itself apart
                    let trips = pair.trips * share * (1.0 - fan_share) * (pr0 - pr_t) / sum;
                    let trips_f = pair.trips * share * fan_share * (pf - pr_t) / sum_f;
                    let np = fc.np();
                    let mut e = fan_e.iter();
                    for ka in a.clone() {
                        let ia = sz.acc_st[ka] as usize;
                        cols.rows[ia] = true;
                        for kb in b.clone() {
                            let fe = *e.next().unwrap();
                            if !keep(ka, kb) {
                                continue;
                            }
                            let ib = sz.acc_st[kb] as usize;
                            let (at, w) = (ia * s + ib, wa[ka] * wb[kb]);
                            let j = fc.via[at] as usize;
                            if j == NO_FAN as usize {
                                od[at] += (trips + trips_f) * w * er(ka, kb);
                                continue;
                            }
                            od[at] += trips * w * er(ka, kb);
                            let x = trips_f * w * fe;
                            let fi = fc.first[ia * np + j] as usize;
                            let (pp, qq) = (fc.ports[fi] as usize, fc.ports[j] as usize);
                            if ia != pp {
                                od[ia * s + pp] += x;
                            }
                            if ib != qq {
                                od[qq * s + ib] += x;
                                cols.rows[qq] = true;
                            }
                            let ride = &mut fan_rides[(pair.kind() as usize * np + fi) * np + j];
                            ride[0] += x;
                            if ia == pp {
                                ride[1] += x;
                            }
                            if ib == qq {
                                ride[2] += x;
                            }
                        }
                    }
                }
            }
            if od_used {
                cols.pack(&mut od, s, od_kind);
            }
            drop((od, accs, acc_rs));
            let mut lanes = assign_lanes(g, sk, &cols, ix, &mut xfer);
            #[cfg(test)]
            if CHECK_LANES.with(|c| c.get()) {
                check_lanes(g, sk, &cols, ix, &lanes, &xfer);
            }
            if let Some(fc) = fans {
                add_fan_rides(g, fc, &fan_rides, &mut lanes);
            }
            let parts: Vec<Loads> = (0..kinds).map(|k| lanes.lane(k)).collect();
            let mut total = Loads::zero(s, g.n - s);
            for l in &parts {
                add_loads(&mut total, l);
            }
            total.rn_fare_x = lanes.rn_fare_x;
            total.rn_base_x = lanes.rn_base_x;
            (total, parts.iter().map(Part::of).collect::<Vec<_>>())
        });
        (probability, loads, parts, xfer, walk_lost, rail_d, unr_lost)
    }
    /// T-2214: the trips no way serves in period `q`, of `part`: those between two land parts
    /// less what rail takes (`unr_lost`).
    fn unr_total(&self, q: usize, unr_lost: &[f64], part: (u32, u32)) -> f64 {
        let lead = part.0 == 0;
        let u: f64 = (0..self.unrs.len()).map(|k| if lead { self.unrs[k] * (OUTWARD[k][q] + RETURN[k][q]) as f64 } else { 0.0 } - unr_lost.get(k).copied().unwrap_or(0.0)).sum();
        if part.1 > 1 { u } else { u.max(0.0) }
    }
    /// Trips, rail trips and walking trips (less `walk_lost`, the walkers rail takes) in period `q`,
    /// of `part` (`Period::part`).
    fn mode_totals(&self, q: usize, probability: &[[f32; 2]], walk_lost: &[f64], part: (u32, u32)) -> (f64, f64, f64) {
        let mut trips = 0.0;
        let mut walk = 0.0;
        let mut rail = 0.0;
        let lead = part.0 == 0;
        for kind in 0..self.totals.len() {
            let share = (OUTWARD[kind][q] + RETURN[kind][q]) as f64;
            if lead {
                trips += self.totals[kind] * share;
                walk += self.walks[kind] * share - walk_lost[kind];
            } else {
                walk -= walk_lost[kind];
            }
        }
        for (i, pair) in self.pairs.iter().enumerate() {
            let r = pair.trips as f64
                * (OUTWARD[pair.kind() as usize][q] as f64 * probability[i][0] as f64
                    + RETURN[pair.kind() as usize][q] as f64 * probability[i][1] as f64);
            rail += r;
        }
        (trips, rail, if part.1 > 1 { walk } else { walk.max(0.0) })
    }
}

/// T-2496: heap bytes by structure (`demand::mem`).
impl EverydayApi {
    pub(crate) fn mem_into(&self, r: &mut super::mem::Report, at: &str) {
        use super::mem::{self, vb};
        self.engine.mem_into(r, &format!("{at}engine: "), false);
        r.add(format!("{at}samples: destinations"), vb(&self.destinations));
        r.add(format!("{at}samples: pairs (Pair)"), vb(&self.pairs));
        r.add(format!("{at}samples: edge_pair"), vb(&self.edge_pair));
        r.add(format!("{at}samples: live, first, norm, kept"), [&self.live, &self.first].iter().map(|v| vb(*v) + v.iter().map(vb).sum::<usize>()).sum::<usize>() + vb(&self.norm) + self.norm.iter().map(vb).sum::<usize>() + vb(&self.kept) + self.kept.iter().map(vb).sum::<usize>());
        r.add(format!("{at}per cell and zone (sz_part, airports, attractions, enrollment)"), vb(&self.sz_part) + vb(&self.wplace) + vb(&self.wpark) + vb(&self.school_enrollment) + vb(&self.university_enrollment) + vb(&self.airport_origin) + vb(&self.airport_visitor) + vb(&self.airport_scale) + vb(&self.airport_reach) + vb(&self.attraction_origin) + vb(&self.attraction_scale) + vb(&self.attractions));
        let (mut net, mut g, mut l, mut parts, mut rest) = (0, 0, 0, 0, 0);
        for p in self.per.iter().flatten() {
            net += mem::network(&p.net);
            g += mem::graph(&p.g);
            l += mem::loads(&p.loads);
            parts += vb(&p.parts) + p.parts.iter().map(|x| vb(&x.seg) + vb(&x.rn_board) + vb(&x.rn_alight)).sum::<usize>();
            rest += vb(&p.probability) + vb(&p.fac) + vb(&p.seen) + vb(&p.walk_lost) + vb(&p.unr_lost) + mem::xfer(&p.xi) + vb(&p.xfer);
        }
        r.add(format!("{at}periods: network copies"), net);
        r.add(format!("{at}periods: graphs"), g);
        r.add(format!("{at}periods: loads"), l);
        r.add(format!("{at}periods: loads by purpose (parts)"), parts);
        r.add(format!("{at}periods: probability, crowding, transfers"), rest);
    }
    pub fn mem_report(&self) -> String {
        let mut r = super::mem::Report::default();
        self.mem_into(&mut r, "");
        r.text()
    }
}

#[wasm_bindgen]
impl EverydayApi {
    #[wasm_bindgen(constructor)]
    pub fn new(header: &str, bin: &[u8]) -> Result<EverydayApi, String> {
        Self::beside(&DemandApi::new(header, bin)?, header, bin)
    }
    /// The everyday layer of the city whose commutes `commutes` holds (opened from the same
    /// pack), sharing its cells, zones, gravity and routes (T-399).
    pub fn beside(commutes: &DemandApi, header: &str, bin: &[u8]) -> Result<EverydayApi, String> {
        Self::beside_with(commutes, header, bin, &[])
    }
    /// `beside` with attractions (T-263): (x, y, visitors a year) triples in the pack's frame,
    /// each taken where a cell of the pack lies within `ATTRACTION_REACH_M` (`attractions` lists them).
    pub fn beside_with(commutes: &DemandApi, header: &str, bin: &[u8], attractions: &[f32]) -> Result<EverydayApi, String> {
        let n = commutes.city.len();
        let sites = attraction_sites(commutes, attractions);
        let mut attraction_visits = vec![0f32; n];
        for &(_, c, v) in &sites {
            attraction_visits[c as usize] += v;
        }
        let pop =
            pack::cell_weights(header, bin, "pop", n)?.ok_or("missing resident population")?;
        let retail = pack::cell_weights(header, bin, "errand_jobs", n)?
            .ok_or("missing errand attractors")?;
        let leisure = pack::cell_weights(header, bin, "leisure_jobs", n)?
            .ok_or("missing leisure attractors")?;
        let sum = |v: &[f32]| v.iter().map(|&x| x as f64).sum::<f64>();
        let (tp, tl) = (sum(&pop), sum(&leisure));
        if tp <= 0.0 {
            return Err("empty everyday weights".into());
        }
        // T-582: a purpose with no sites in the pack (no retail, no leisure, no school or
        // university, no airport, no medical) is an empty slot, not an error.
        let nonzero = |v: Option<Vec<f32>>| v.filter(|v| sum(v) > 0.0);
        let pair = |a: Option<Vec<f32>>, b: Option<Vec<f32>>, what: &str| -> Result<(Option<Vec<f32>>, Option<Vec<f32>>), String> {
            if a.is_some() != b.is_some() {
                return Err(format!("incomplete {what} inputs"));
            }
            Ok(match (a, b) {
                (Some(a), Some(b)) if sum(&a) > 0.0 && sum(&b) > 0.0 => (Some(a), Some(b)),
                _ => (None, None),
            })
        };
        // T-196: parks, where the pack has them, take PARK_SHARE of the social attraction
        let parks = pack::cell_weights(header, bin, "park_draw", n)?.filter(|v| sum(v) > 0.0);
        let park_share = if parks.is_some() { PARK_SHARE } else { 0.0 };
        let (half_pop, half_leisure) = if tl > 0.0 { (0.5 * (1.0 - park_share), 0.5 * (1.0 - park_share)) } else { (1.0 - park_share, 0.0) };
        let tk = parks.as_ref().map_or(1.0, |p| sum(p));
        let outing_leisure = social_leisure(commutes, attractions, &leisure);
        let ts = sum(&outing_leisure);
        let social: Vec<f32> = (0..n)
            .map(|c| {
                let leisure_part = if ts > 0.0 { half_leisure * outing_leisure[c] as f64 / ts } else { 0.0 };
                let park_part = parks.as_ref().map_or(0.0, |p| park_share * p[c] as f64 / tk);
                (half_pop * pop[c] as f64 / tp + leisure_part + park_part) as f32
            })
            .collect();
        let (children, school_enrollment) = pair(
            pack::cell_weights(header, bin, "school_children", n)?,
            pack::cell_weights(header, bin, "school_enrollment", n)?,
            "school",
        )?;
        let (adults, university_enrollment) = pair(
            pack::cell_weights(header, bin, "university_adults", n)?,
            pack::cell_weights(header, bin, "university_enrollment", n)?,
            "university",
        )?;
        // T-142: airport ground trips per terminal cell and medical visit sizes per cell. A pack
        // without them (or with no airport, Springfield) leaves the purpose empty.
        let airport_trips = nonzero(pack::cell_weights(header, bin, "airport_trips", n)?);
        let medical = nonzero(pack::cell_weights(header, bin, "medical_visits", n)?);
        // Access centroids and road density use real residents/employment, not commuter weights.
        let jobs = pack::cell_weights(header, bin, "jobs", n)?.ok_or("missing jobs")?;
        let engine = commutes.with_weights(pop, jobs);
        let sampling = engine.lod.sampling;
        let (rate, decay) = (engine.base.everyday_rate, engine.base.everyday_decay_m);
        let nz = engine.z.n;
        let mut members = vec![vec![]; nz];
        for c in 0..n {
            members[engine.z.cell_zone[c] as usize].push(c);
        }
        // T-3502: each airport zone's decay and reach multiplier (`air_far`), 1 elsewhere; the
        // reaches only where some airport's goes past `AIR_REACH_M`
        let air_m: Vec<f32> = match &airport_trips {
            Some(trips) => {
                let m = airport_multipliers(&engine.city.x, &engine.city.y, trips, &air_sites(header)?);
                let mut zm = vec![1.0f32; nz];
                for c in 0..n {
                    let k = engine.z.cell_zone[c] as usize;
                    zm[k] = zm[k].max(m[c]);
                }
                zm
            }
            None => vec![],
        };
        let air_decay = |k: usize| decay[AIRPORT] * air_m.get(k).copied().unwrap_or(1.0);
        let airport_reach: Vec<f32> = if air_m.iter().any(|&m| m > 1.0) { air_m.iter().map(|&m| air_reach_m(m)).collect() } else { vec![] };
        // Airports: the home and visitor ends are `AIRPORT_RESIDENTS` residents (half), then equal shares of jobs (business
        // visitors) and leisure jobs (hotels, restaurants, attractions), each normalised.
        // Each airport keeps its own total: its trips are divided by its draw over every origin
        // (`airport_draw`), so an origin cell's sampled destinations pick airports by that
        // normalised mass times the decay, and the cell sends its weight times their sum.
        let (airport_origin, airport_visitor, airport_mass) = match &airport_trips {
            Some(trips) => {
                let tj = sum(engine.jobs()).max(1e-9);
                let each = (1.0 - AIRPORT_RESIDENTS) / 2.0;
                let mut origin: Vec<f32> = (0..n)
                    .map(|c| (AIRPORT_RESIDENTS * engine.pop()[c] as f64 / tp + each * engine.jobs()[c] as f64 / tj + each * leisure[c] as f64 / tl.max(1e-9)) as f32)
                    .collect();
                // the airport's own jobs are not where its passengers come from (a terminal's
                // block holds tens of thousands of airport jobs): no ends within 1.5 km of one
                let sites: Vec<usize> = (0..n).filter(|&c| trips[c] > 0.0).collect();
                for (c, o) in origin.iter_mut().enumerate() {
                    let (x, y) = (engine.city.x[c], engine.city.y[c]);
                    if sites.iter().any(|&a| (engine.city.x[a] - x).powi(2) + (engine.city.y[a] - y).powi(2) < AIRPORT_CLEAR_M * AIRPORT_CLEAR_M) {
                        *o = 0.0;
                    }
                }
                let mass = airport_draw(&engine.z, &members, &origin, trips, air_decay);
                let visitor = (0..n).map(|c| if origin[c] > 0.0 { (1.0 - (AIRPORT_RESIDENTS * engine.pop()[c] as f64 / tp) / origin[c] as f64).clamp(0.0, 1.0) as f32 } else { 0.0 }).collect();
                (origin, visitor, Some(mass))
            }
            None => (vec![], vec![], None),
        };
        // T-263, attractions: visitors' other ends half residents and half leisure jobs (where
        // they eat and stay), each normalised, every attraction keeping its own visits as an
        // airport does. No clearance as round a terminal: an attraction's own leisure jobs are
        // few, and with dozens of attractions in a centre it would take the centre's hotels out.
        let (attraction_origin, attraction_mass) = if sites.is_empty() {
            (vec![], None)
        } else {
            let origin: Vec<f32> = (0..n)
                .map(|c| {
                    let lodging = if tl > 0.0 { 0.5 * leisure[c] as f64 / tl } else { 0.0 };
                    ((if tl > 0.0 { 0.5 } else { 1.0 }) * engine.pop()[c] as f64 / tp + lodging) as f32
                })
                .collect();
            let mass = airport_draw(&engine.z, &members, &origin, &attraction_visits, |_| decay[ATTRACTION]);
            (origin, Some(mass))
        };
        // Purpose indices stay stable: a missing purpose before a present one is an empty slot.
        let zeros = vec![0.0f32; n];
        let optional = [children.as_ref(), adults.as_ref(), airport_mass.as_ref(), medical.as_ref(), attraction_mass.as_ref()];
        let mut weights = vec![&retail, &social];
        if let Some(last) = optional.iter().rposition(|o| o.is_some()) {
            weights.extend(optional[..=last].iter().map(|o| o.unwrap_or(&zeros)));
        }
        let kinds = weights.len();
        let mut airport_scale = vec![0.0f64; if airport_mass.is_some() { nz } else { 0 }];
        let mut attraction_scale = vec![0.0f64; if attraction_mass.is_some() { nz } else { 0 }];
        // trips sent from each cell: residents, or a school's or university's enrollment
        let budget_of = |kind: usize| -> &[f32] {
            match kind {
                2 => school_enrollment.as_deref().unwrap_or(&[]),
                3 => university_enrollment.as_deref().unwrap_or(&[]),
                AIRPORT => &airport_origin,
                ATTRACTION => &attraction_origin,
                _ => engine.pop(),
            }
        };
        let mut start = vec![0usize];
        let mut live: Vec<Vec<u32>> = vec![];
        let mut first: Vec<Vec<u32>> = vec![];
        for kind in 0..kinds {
            let budget = budget_of(kind);
            let mut l: Vec<u32> = (0..n as u32).filter(|&c| budget.get(c as usize).is_some_and(|&b| !(b <= 0.0))).collect();
            l.shrink_to_fit();
            live.push(l);
            let mut f = Vec::with_capacity(live[kind].len() + 1);
            let mut at = start[kind];
            f.push(at as u32);
            for &c in &live[kind] {
                at += sampling.count(FEW[kind], site_anchored(kind), budget[c as usize] * rate[kind]);
                f.push(at as u32);
            }
            first.push(f);
            start.push(at);
        }
        let mut destinations = vec![NONE; start[kinds]];
        let mut row = vec![NONE; n];
        for (kind, weights) in weights.into_iter().enumerate() {
            let mut mass = vec![0.0; nz];
            let mut cell_cdf = vec![vec![]; nz];
            for z in 0..nz {
                for &c in &members[z] {
                    mass[z] += weights[c] as f64;
                    cell_cdf[z].push(mass[z]);
                }
            }
            let zones: Vec<usize> = (0..nz).filter(|&z| mass[z] > 0.0).collect();
            // T-172: zone centres sit on the zone grid, so the decay between two zones depends
            // only on their grid offset: one table per purpose instead of a square root and an
            // exp for every zone pair (5 s for New York's four purposes, now a fraction of that).
            let zmass: Vec<f64> = zones.iter().map(|&z| mass[z]).collect();
            let table = DecayTable::new(&engine.z, decay[kind]);
            let (zx, zy) = table.places(&engine.z, &zones);
            // T-3502: with a big airport, each airport zone's own decay (one table per length)
            let far = kind == AIRPORT && !airport_reach.is_empty();
            let mut each: (Vec<DecayTable>, Vec<u8>) = (vec![], vec![]);
            if far {
                let mut lengths: Vec<f32> = vec![];
                for &k in &zones {
                    let d = air_decay(k);
                    let i = lengths.iter().position(|&e| e == d).unwrap_or_else(|| {
                        lengths.push(d);
                        each.0.push(DecayTable::new(&engine.z, d));
                        lengths.len() - 1
                    });
                    each.1.push(i as u8);
                }
            }
            let q = if has_central(kind) { engine.base.everyday_central_share.clamp(0.0, 1.0) as f64 } else { 0.0 };
            let mut central = (q > 0.0).then(|| {
                let z = &engine.z;
                let land = |k: usize| (z.ncell[k].max(1) as f32 * CELL_KM2).min(z.square_km2(k)) as f64;
                let cmass: Vec<f64> = zones.iter().map(|&k| mass[k] * mass[k] / land(k)).collect();
                (DecayTable::new(z, engine.base.everyday_central_m), cmass, Vec::with_capacity(zones.len()))
            });
            let budget = budget_of(kind);
            row.fill(NONE);
            for (i, &c) in live[kind].iter().enumerate() {
                row[c as usize] = i as u32;
            }
            let s = Sampler {
                salt: sampling.salt,
                kind,
                row: &row,
                first: &first[kind],
                base: start[kind],
                h3: &engine.city.h3,
                x: &engine.city.x,
                y: &engine.city.y,
                zones: &zones,
                mass: &mass,
                cell_cdf: &cell_cdf,
                members: &members,
                reach: if far { &airport_reach } else { &[] },
            };
            let out = &mut destinations[start[kind]..start[kind + 1]];
            let mut cdf = Vec::with_capacity(zones.len());
            for oz in 0..nz {
                // a zone with nothing to send needs no destinations
                if !members[oz].iter().any(|&c| budget.get(c).copied().unwrap_or(0.0) > 0.0) {
                    continue;
                }
                let mut total = if far { cdf_each(&each.0, &each.1, &engine.z, oz, &zx, &zy, &zmass, &mut cdf) } else { table.cdf(&engine.z, oz, &zx, &zy, &zmass, &mut cdf) };
                if let Some((ctable, cmass, ccdf)) = central.as_mut() {
                    let tc = ctable.cdf(&engine.z, oz, &zx, &zy, cmass, ccdf);
                    total = mix_central(&mut cdf, total, ccdf, tc, q);
                }
                match kind {
                    AIRPORT => airport_scale[oz] = total,
                    ATTRACTION => attraction_scale[oz] = total,
                    _ => {}
                }
                if total > 0.0 {
                    s.sample(&members[oz], &cdf, total, out);
                }
            }
        }
        let norm: Vec<Vec<f32>> = (0..kinds)
            .map(|kind| {
                (0..live[kind].len())
                    .map(|i| {
                        let at = first[kind][i] as usize;
                        let seed = cell_seed(engine.city.h3[live[kind][i] as usize], kind, sampling.salt);
                        let (mut n, mut sum) = (0.0f64, 0.0f64);
                        for k in at..first[kind][i + 1] as usize {
                            if destinations[k] != NONE {
                                n += 1.0;
                                sum += spread(seed, k - at) as f64;
                            }
                        }
                        if sum > 0.0 { (n / sum) as f32 } else { 1.0 }
                    })
                    .collect()
            })
            .collect();
        let kept = (0..kinds)
            .map(|k| pack::zone_shares(header, bin, &format!("everyday_kept_{}", KINDS[k]), nz).map(Option::unwrap_or_default))
            .collect::<Result<Vec<_>, _>>()?;
        let ep = engine.base.everyday();
        let wplace = engine.z.density().iter().map(|&d| ep.place_min_per_km(d)).collect();
        let wpark = (0..engine.z.n).map(|j| ep.park_parts(&engine.z, j)).collect();
        let mut api = EverydayApi {
            engine,
            ep,
            wplace,
            wpark,
            destinations,
            edge_pair: vec![],
            pairs: vec![],
            sz_part: vec![],
            per: (0..PERIODS).map(|_| None).collect(),
            totals: vec![0.0; kinds],
            walks: vec![0.0; kinds],
            unrs: vec![0.0; kinds],
            km: vec![0.0; kinds],
            lens: vec![0.0; kinds * 6 * N_LEN],
            school_enrollment: school_enrollment.unwrap_or_default(),
            university_enrollment: university_enrollment.unwrap_or_default(),
            airport_origin,
            airport_visitor,
            airport_scale,
            airport_reach,
            attraction_origin,
            attraction_scale,
            attractions: sites,
            ferry: vec![],
            start,
            live,
            first,
            norm,
            at: std::cell::Cell::new((0, 0)),
            rate,
            kept,
        };
        for r in chunks(api.destinations.len()) {
            api.add_totals(r);
        }
        Ok(api)
    }
    /// Outings retained, walking fraction, and mean distance by purpose.
    pub fn info(&self) -> Vec<f64> {
        let distance = &self.km;
        (0..self.totals.len())
            .flat_map(|k| {
                [
                    self.totals[k],
                    self.walks[k] / self.totals[k].max(1e-9),
                    distance[k] / self.totals[k].max(1e-9),
                ]
            })
            .collect()
    }
    pub fn purpose_count(&self) -> u32 {
        self.totals.len() as u32
    }
    /// The level its samples were drawn at: its commutes' (`DemandApi::at_level`, T-1222).
    pub fn level(&self) -> u32 {
        self.engine.lod.level
    }
    /// The attractions `beside_with` placed in the pack (T-263): per attraction its index in the
    /// list given, its cell and its visits a weekday.
    pub fn attractions(&self) -> Vec<f32> {
        self.attractions.iter().flat_map(|&(i, c, v)| [i as f32, c as f32, v]).collect()
    }
    /// The station complexes of the networks `set_network` is given from now on (T-161), as
    /// `DemandApi::set_complexes`.
    pub fn set_complexes(&mut self, complex: &[u32]) {
        self.engine.set_complexes(complex);
    }
    /// `DemandApi::set_upgrades` (T-1281).
    pub fn set_upgrades(&mut self, ups: &[u8]) {
        self.engine.set_upgrades(ups);
    }
    /// `DemandApi::set_passages` (T-1281).
    pub fn set_passages(&mut self, pairs: &[u32]) {
        self.engine.set_passages(pairs);
    }
    /// `DemandApi::set_apart` (T-4048).
    pub fn set_apart(&mut self, pairs: &[u32]) {
        self.engine.set_apart(pairs);
    }
    /// `DemandApi::set_span` (T-842).
    pub fn set_span(&mut self, span: &[f32]) {
        self.engine.set_span(span);
    }
    /// `DemandApi::set_gaps` (T-4514).
    pub fn set_gaps(&mut self, gaps: &[f32]) {
        self.engine.set_gaps(gaps);
    }
    /// `DemandApi::set_islands` (T-3978).
    pub fn set_islands(&mut self, islands: &[u32]) {
        self.engine.set_islands(islands);
    }
    /// `DemandApi::set_bus` (T-1464).
    pub fn set_bus(&mut self, catch_n: &[u32], catch_xy: &[f32]) {
        self.engine.set_bus(catch_n, catch_xy);
    }
    /// `DemandApi::set_back_stops` (T-3348).
    pub fn set_back_stops(&mut self, back: &[u32]) {
        self.engine.set_back_stops(back);
    }
    /// `DemandApi::set_stairs` (T-3888).
    pub fn set_stairs(&mut self, ferry_lines: &[u8], street_stops: &[u8]) {
        self.engine.set_stairs(ferry_lines, street_stops);
    }
    /// `DemandApi::set_tram_lines` (T-2926, T-3909).
    pub fn set_tram_lines(&mut self, flags: &[u8]) {
        self.engine.set_tram_lines(flags);
    }
    pub fn set_network(
        &mut self,
        xy: &[f32],
        line_n: &[u32],
        stops: &[u32],
        times: &[f32],
        tph: &[f32],
        cars: &[f32],
    ) -> Result<f64, String> {
        let t = now_ms();
        self.engine
            .set_network(xy, line_n, stops, times, tph, cars)?;
        // T-124: as the engine, the periods whose inputs did not change are kept
        let svc = self.engine.svc.as_ref().unwrap();
        for (q, v) in self.per.iter_mut().enumerate() {
            match v {
                Some(st) if self.engine.same >> q & 1 == 1 => st.net = DemandApi::period_net(svc, q),
                _ => *v = None,
            }
        }
        if self.engine.layout_same {
            return Ok(now_ms() - t);
        }
        // T-398: the pair list keeps its room for the next network; the samples' pairs are
        // written in place, and only once a sample has a pair (none read as `NONE`)
        let last = self.pairs.len();
        self.pairs.clear();
        self.edge_pair.clear();
        if self.engine.sz.is_none() {
            return Ok(now_ms() - t);
        }
        self.set_sz_part();
        // about one pair in eight samples on New York's first network
        let mut index = PairIndex::with_capacity(if last > 0 { last } else { self.destinations.len() / 8 });
        for r in chunks(self.destinations.len()) {
            self.index_edges(r, &mut index);
        }
        for p in &mut self.pairs {
            p.walk = (p.walk / p.trips).clamp(0.0, 1.0);
            p.distance /= p.trips;
        }
        Ok(now_ms() - t)
    }
    pub fn set_fares(&mut self, base: f32, per_km: f32, hop_km: &[f32]) -> Result<(), String> {
        self.engine.set_fares(base, per_km, hop_km)?;
        if self.engine.same == 0 {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    /// T-1626: `DemandApi::set_fare_mul`.
    pub fn set_fare_mul(&mut self, mul: &[f32]) -> Result<(), String> {
        self.engine.set_fare_mul(mul)?;
        if self.engine.same == 0 {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    /// T-3578: `DemandApi::set_base_mul`.
    pub fn set_base_mul(&mut self, mul: &[f32]) -> Result<(), String> {
        self.engine.set_base_mul(mul)?;
        if self.engine.same == 0 {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    /// T-3740: `DemandApi::set_fare_zones`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_fare_zones(&mut self, st: &[u32], off: &[u32], usd: &[f32], dist: &[u8], pass_off: &[u32], pass: &[u32]) -> Result<(), String> {
        self.engine.set_fare_zones(st, off, usd, dist, pass_off, pass)?;
        if self.engine.same == 0 {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    /// T-2196: which lines are ferries, a byte a line in `set_network`'s order (1 a ferry), after
    /// it; empty with none. Their fans ride them (`FAN_SHARES`).
    pub fn set_ferry(&mut self, lines: &[u8]) -> Result<(), String> {
        let nl = self.engine.svc.as_ref().map_or(0, |s| s.line_off.len() - 1);
        if !lines.is_empty() && lines.len() != nl {
            return Err(format!("{} ferry flags for {nl} lines", lines.len()));
        }
        let ferry: Vec<bool> = if lines.iter().any(|&v| v != 0) { lines.iter().map(|&v| v != 0).collect() } else { vec![] };
        if ferry != self.ferry {
            self.ferry = ferry;
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    /// T-1277: `DemandApi::set_fare_weight`. T-3512: it comes before `set_network`, so the engine's
    /// `same` is still the last network's mask here; only a new weight drops the periods.
    pub fn set_fare_weight(&mut self, w: f32) -> Result<(), String> {
        let was = self.engine.base.fare_w.to_bits();
        self.engine.set_fare_weight(w)?;
        if self.engine.base.fare_w.to_bits() != was {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    pub fn set_fare_curve(&mut self, knots: &[f32]) -> Result<(), String> {
        self.engine.set_fare_curve(knots)?;
        if self.engine.same == 0 {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    /// T-1801: `DemandApi::set_transfer_fare`.
    pub fn set_transfer_fare(&mut self, usd: f32) -> Result<(), String> {
        self.engine.set_transfer_fare(usd)?;
        if self.engine.same == 0 {
            self.per.iter_mut().for_each(|v| *v = None);
        }
        Ok(())
    }
    pub fn solve(&mut self, q: usize) -> bool {
        if q >= PERIODS {
            return false;
        }
        let Some(svc) = &self.engine.svc else {
            return false;
        };
        let t = now_ms();
        let (h0, h1) = PERIOD_HOURS[q];
        let p = Params {
            period: q,
            period_share: 1.0,
            period_hours: (h1 - h0) as f32,
            peak_hour_factor: PEAK_HOUR_FACTOR[q],
            ..self.engine.base.everyday()
        };
        let net = DemandApi::period_net(svc, q);
        let mut g = build_graph(&net, &p);
        put_fares(&mut g, &self.engine.fare_curve, &self.engine.fare_zones, &self.engine.fare_km, &self.engine.fare_mul, &self.engine.base_mul, self.engine.base.fare_min, self.engine.fare_per_km, self.engine.base.fare_w);
        let fac = vec![1.0; g.rn_ride.len()];
        set_crowding(&mut g, &fac);
        let xi = xfer_index(&g);
        let (probability, loads, parts, xfer, walk_lost, rail_d, unr_lost) = self.pass(&g, &p, q, &xi);
        let part = self.engine.part;
        let (trips, rail, walk) = self.mode_totals(q, &probability, &walk_lost, part);
        let unr = self.unr_total(q, &unr_lost, part);
        self.per[q] = Some(Period {
            part,
            rail_d,
            walk_lost,
            unr,
            unr_lost,
            net,
            p,
            g,
            loads,
            parts,
            probability,
            round: 0,
            ms: now_ms() - t,
            fac,
            uniform: true,
            seen: vec![],
            trips,
            rail,
            walk,
            xi,
            xfer,
        });
        true
    }
    /// T-1538: `DemandApi::estimate`: period `to` from `from`'s free-flow solve, each purpose's
    /// figures scaled by its trips in the two periods, the pairs' mode shares kept.
    pub fn estimate(&mut self, from: usize, to: usize) -> bool {
        let Some(svc) = &self.engine.svc else {
            return false;
        };
        let Some(Some(src)) = self.per.get(from) else {
            return false;
        };
        if to >= PERIODS || to == from || src.round != 0 {
            return false;
        }
        let (h0, h1) = PERIOD_HOURS[to];
        let p = Params {
            period: to,
            period_share: 1.0,
            period_hours: (h1 - h0) as f32,
            peak_hour_factor: PEAK_HOUR_FACTOR[to],
            ..self.engine.base.everyday()
        };
        let net = DemandApi::period_net(svc, to);
        let mut g = build_graph(&net, &p);
        if g.rn_ride.len() != src.g.rn_ride.len() || g.n != src.g.n {
            return false;
        }
        put_fares(&mut g, &self.engine.fare_curve, &self.engine.fare_zones, &self.engine.fare_km, &self.engine.fare_mul, &self.engine.base_mul, self.engine.base.fare_min, self.engine.fare_per_km, self.engine.base.fare_w);
        let fac = vec![1.0; g.rn_ride.len()];
        set_crowding(&mut g, &fac);
        let xi = xfer_index(&g);
        // per purpose kind, its trips in `to` over those in `from`
        let kinds = self.totals.len();
        let ratio: Vec<f32> = (0..kinds)
            .map(|k| {
                let (a, b) = (OUTWARD[k][from] + RETURN[k][from], OUTWARD[k][to] + RETURN[k][to]);
                if a > 0.0 { b / a } else { 0.0 }
            })
            .collect();
        let probability = src.probability.clone();
        let walk_lost: Vec<f64> = src.walk_lost.iter().zip(&ratio).map(|(w, &r)| w * r as f64).collect();
        let (trips, rail, walk) = self.mode_totals(to, &probability, &walk_lost, src.part);
        let unr_lost: Vec<f64> = src.unr_lost.iter().zip(&ratio).map(|(w, &r)| w * r as f64).collect();
        let unr = self.unr_total(to, &unr_lost, src.part);
        let k = if src.rail > 0.0 { (rail / src.rail) as f32 } else { 0.0 };
        let parts: Vec<Part> = src.parts.iter().zip(&ratio).map(|(pt, &r)| Part { seg: pt.seg.iter().map(|x| x * r).collect(), rn_board: pt.rn_board.iter().map(|x| x * r).collect(), rn_alight: pt.rn_alight.iter().map(|x| x * r).collect() }).collect();
        let mut loads = src.loads.scaled(k);
        for (v, f) in [(&mut loads.seg, 0), (&mut loads.rn_board, 1), (&mut loads.rn_alight, 2)] {
            v.iter_mut().for_each(|x| *x = 0.0);
            for pt in &parts {
                let src = [&pt.seg, &pt.rn_board, &pt.rn_alight][f];
                for (x, y) in v.iter_mut().zip(src) {
                    *x += y;
                }
            }
        }
        let xfer = if xi.len == src.xi.len { src.xfer.iter().map(|x| x * k).collect() } else { vec![0.0; xi.len] };
        let mut rail_d = src.rail_d;
        rail_d.scale(k as f64);
        let part = src.part;
        self.per[to] = Some(Period { rail_d, walk_lost, unr, unr_lost, net, p, g, loads, parts, probability, round: 0, ms: 0.0, fac, uniform: true, seen: vec![], trips, rail, walk, xi, xfer, part });
        true
    }
    /// T-1543: `DemandApi::set_part`, over the pairs.
    pub fn set_part(&mut self, k: u32, n: u32) {
        self.engine.set_part(k, n);
    }
    /// T-1543: `DemandApi::forget_period`.
    pub fn forget_period(&mut self, q: usize) {
        if let Some(p) = self.per.get_mut(q) {
            *p = None;
        }
    }
    pub fn crowd_with_external(&mut self, q: usize, total: &[f32]) -> bool {
        // T-4094: the page's totals, on the snapshot's route nodes
        let t = self.engine.svc.as_ref().and_then(|s| s.fold.as_ref()).map(|f| f.in_total(total));
        let total = t.as_deref().unwrap_or(total);
        let Some(Some(st)) = self.per.get(q) else {
            return false;
        };
        // the crowding and the waits for full trains (T-188) from every population's loads
        let Some((fac, left)) = round_costs(&st.g, &st.net, &st.p, total) else {
            return false;
        };
        let t = now_ms();
        let mut st = self.per[q].take().unwrap();
        st.round += 1;
        if !settled(&mut st.seen, &total[..st.g.rn_line.len()]) && (!st.uniform || fac != st.fac || left != st.g.rn_left) {
            st.uniform = false;
            st.fac = fac;
            set_crowding(&mut st.g, &st.fac);
            st.g.rn_left = left.into();
            let (probability, loads, parts, xfer, walk_lost, rail_d, unr_lost) = self.pass(&st.g, &st.p, q, &st.xi);
            for (old, new) in st.walk_lost.iter_mut().zip(&walk_lost) {
                *old += (new - *old) / (st.round as f64 + 1.0);
            }
            for (old, new) in st.unr_lost.iter_mut().zip(&unr_lost) {
                *old += (new - *old) / (st.round as f64 + 1.0);
            }
            st.rail_d.toward(rail_d, 1.0 / (st.round as f64 + 1.0));
            for (old, new) in st.probability.iter_mut().zip(&probability) {
                msa(old, new, st.round);
            }
            msa(&mut st.xfer, &xfer, st.round);
            msa(&mut st.loads.seg, &loads.seg, st.round);
            msa(&mut st.loads.rn_board, &loads.rn_board, st.round);
            msa(&mut st.loads.rn_alight, &loads.rn_alight, st.round);
            msa(&mut st.loads.entry, &loads.entry, st.round);
            msa(&mut st.loads.exit, &loads.exit, st.round);
            msa(&mut st.loads.rn_fare_x, &loads.rn_fare_x, st.round);
            msa(&mut st.loads.rn_base_x, &loads.rn_base_x, st.round);
            // the same averaging, so the purposes still add up to the total
            for (old, new) in st.parts.iter_mut().zip(&parts) {
                msa(&mut old.seg, &new.seg, st.round);
                msa(&mut old.rn_board, &new.rn_board, st.round);
                msa(&mut old.rn_alight, &new.rn_alight, st.round);
            }
            let (trips, rail, walk) = self.mode_totals(q, &st.probability, &st.walk_lost, st.part);
            st.trips = trips;
            st.rail = rail;
            st.walk = walk;
            st.unr = self.unr_total(q, &st.unr_lost, st.part);
        }
        st.ms = now_ms() - t;
        self.per[q] = Some(st);
        true
    }
    /// `DemandApi::cap_with_external` (T-1070): each pair's rail share falls by the share of the
    /// entries at the end it sets out from that still fit, those stations weighed as its access
    /// costs weigh them.
    pub fn cap_with_external(&mut self, q: usize, total: &[f32]) -> bool {
        let t = self.engine.svc.as_ref().and_then(|s| s.fold.as_ref()).map(|f| f.in_total(total));
        let total = t.as_deref().unwrap_or(total);
        let Some(Some(st)) = self.per.get(q) else { return false };
        let Some(fit) = capacity_fit(&st.g, &st.net, &st.p, total) else { return false };
        if !fit.any || self.engine.sz.is_none() {
            return true;
        }
        let mut st = self.per[q].take().unwrap();
        let sz = self.engine.sz.as_ref().unwrap();
        let (keep, all) = cap_loads(&st.g, &fit, &st.xi, &mut st.loads, &mut st.xfer);
        for part in st.parts.iter_mut() {
            cap_part(&fit, &mut part.seg, &mut part.rn_board, &mut part.rn_alight);
        }
        let p = &st.p;
        let ride_m = p.ride_min_km * 1000.0;
        let kept_at = |r: std::ops::Range<usize>, th: f32| {
            let lo = sz.acc_w[r.clone()].iter().copied().fold(f32::INFINITY, f32::min);
            let (mut w, mut k) = (0f32, 0f32);
            for i in r {
                let e = fast_exp(-th * (sz.acc_w[i] - lo));
                w += e;
                k += e * keep[sz.acc_st[i] as usize];
            }
            if w > 0.0 { k / w } else { 1.0 }
        };
        // per band, subzone and its walks alone or with its rides, worked out once
        let mut memo = vec![f32::NAN; 2 * p.n_bands() * sz.n];
        let mut kept = |u: usize, rides: bool, b: usize| {
            let i = (2 * b + rides as usize) * sz.n + u;
            if memo[i].is_nan() {
                let r = if rides { sz.acc_off[u] as usize..sz.acc_off[u + 1] as usize } else { sz.walk(u) };
                memo[i] = kept_at(r, p.band(b).0);
            }
            memo[i]
        };
        let kinds = self.totals.len();
        let (mut lost0, mut lost1) = (vec![0f64; kinds], vec![0f64; kinds]);
        // T-2214: those turned away between two land parts stay home, no way serving them
        let (mut unr0, mut unr1) = (vec![0f64; kinds], vec![0f64; kinds]);
        for (i, pair) in self.pairs.iter().enumerate() {
            let pr = &mut st.probability[i];
            if pr[0] == 0.0 && pr[1] == 0.0 {
                continue;
            }
            let b = p.band_of_d2(pair.distance * pair.distance);
            let h = pair.u() as usize;
            let k = pair.kind() as usize;
            let before = OUTWARD[k][q] * pr[0] + RETURN[k][q] * pr[1];
            pr[0] *= kept(h, pair.distance >= ride_m && !sz.ride(h).is_empty(), b);
            pr[1] *= kept(pair.v as usize, false, b);
            let after = OUTWARD[k][q] * pr[0] + RETURN[k][q] * pr[1];
            lost0[k] += (pair.trips * before * pair.walk) as f64;
            lost1[k] += (pair.trips * after * pair.walk) as f64;
            if sz.apart(h, pair.v as usize) {
                unr0[k] += (pair.trips * before) as f64;
                unr1[k] += (pair.trips * after) as f64;
            }
        }
        for k in 0..kinds {
            if lost0[k] > 0.0 {
                st.walk_lost[k] *= lost1[k] / lost0[k];
            }
            if unr0[k] > 0.0 {
                st.unr_lost[k] *= unr1[k] / unr0[k];
            }
        }
        // the pairs' shares by where they set out, their sum the entries kept
        let (_, rail, _) = self.mode_totals(q, &st.probability, &st.walk_lost, st.part);
        if rail > 0.0 {
            let f = (st.rail * all / rail) as f32;
            for pr in st.probability.iter_mut() {
                pr[0] = (pr[0] * f).min(1.0);
                pr[1] = (pr[1] * f).min(1.0);
            }
            st.walk_lost.iter_mut().for_each(|v| *v *= f as f64);
            st.unr_lost.iter_mut().for_each(|v| *v *= f as f64);
        }
        let (trips, rail, walk) = self.mode_totals(q, &st.probability, &st.walk_lost, st.part);
        if st.rail > 0.0 {
            st.rail_d.scale(rail / st.rail);
        }
        st.trips = trips;
        st.rail = rail;
        st.walk = walk;
        st.unr = self.unr_total(q, &st.unr_lost, st.part);
        self.per[q] = Some(st);
        true
    }
    /// As `DemandApi::summary`, without the crowding figures (0); its 14th number the trips no way
    /// serves (T-2214).
    pub fn summary(&self, q: usize) -> Vec<f64> {
        self.per
            .get(q)
            .and_then(|v| v.as_ref())
            .map_or(vec![], |s| {
                vec![
                    s.round as f64,
                    s.trips,
                    s.rail,
                    s.walk,
                    s.ms,
                    // a part's pairs (T-1543): those dealt to it
                    ((self.pairs.len() as u32 + s.part.1 - 1 - s.part.0) / s.part.1) as f64,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    s.rail_d.d,
                    s.rail_d.d_km,
                    s.rail_d.km,
                    s.unr,
                ]
            })
    }
    /// T-3923: as `DemandApi::dropped`.
    pub fn dropped(&self, q: usize) -> f64 {
        self.per.get(q).and_then(|v| v.as_ref()).map_or(0.0, |s| s.loads.dropped)
    }
    pub fn seg(&self, q: usize) -> Vec<f32> {
        self.per
            .get(q)
            .and_then(|v| v.as_ref())
            .map_or(vec![], |s| self.engine.svc().out_load(s.loads.seg.clone()))
    }
    pub fn board(&self, q: usize) -> Vec<f32> {
        self.per
            .get(q)
            .and_then(|v| v.as_ref())
            .map_or(vec![], |s| self.engine.svc().out_split(s.loads.rn_board.clone()))
    }
    pub fn alight(&self, q: usize) -> Vec<f32> {
        self.per
            .get(q)
            .and_then(|v| v.as_ref())
            .map_or(vec![], |s| self.engine.svc().out_split(s.loads.rn_alight.clone()))
    }
    /// As `DemandApi::base_extra`.
    pub fn base_extra(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|v| v.as_ref()).map_or(vec![], |s| self.engine.svc().out_split(fare_x_usd(&s.loads.rn_base_x, s.p.fare_w)))
    }
    /// As `DemandApi::fare_extra`.
    pub fn fare_extra(&self, q: usize) -> Vec<f32> {
        self.per.get(q).and_then(|v| v.as_ref()).map_or(vec![], |s| self.engine.svc().out_split(fare_extra_usd(&s.loads.rn_fare_x, &s.p, &s.g, &s.xi, &s.xfer)))
    }
    pub fn load_of_crush(&self, q: usize) -> Vec<f32> {
        let Some(Some(st)) = self.per.get(q) else {
            return vec![];
        };
        self.engine.svc().out_load(
            (0..st.loads.seg.len())
                .map(|r| {
                    let l = st.g.rn_line[r] as usize;
                    let cap = 60.0 / st.net.line_headway_min[l][q] * st.net.line_crush[l];
                    if cap > 0.0 {
                        st.loads.seg[r] / st.p.period_hours * st.p.peak_hour_factor / cap
                    } else {
                        0.0
                    }
                })
                .collect(),
        )
    }
    pub fn solved_mask(&self) -> u32 {
        (0..5)
            .filter(|&q| self.per[q].is_some())
            .fold(0, |m, q| m | 1 << q)
    }
    /// Each purpose's share of `seg`, `board` and `alight` (T-158): for each purpose kind in
    /// `info` order, three blocks of one value per route node (riders on the segment, boarding,
    /// alighting). They add up to the three totals. Empty before the period is solved.
    pub fn part_loads(&self, q: usize) -> Vec<f32> {
        let Some(Some(st)) = self.per.get(q) else {
            return vec![];
        };
        let mut out = Vec::with_capacity(st.parts.len() * 3 * st.loads.seg.len());
        for part in &st.parts {
            out.extend_from_slice(&part.seg);
            out.extend_from_slice(&part.rn_board);
            out.extend_from_slice(&part.rn_alight);
        }
        self.engine.svc().out_loads3(out)
    }
    /// Six mode-major cell blocks, home and activity ends, trip legs over solved periods.
    pub fn cell_modes(&self) -> Vec<f32> {
        self.modes_of(None, WEEKDAY)
    }
    /// `cell_modes` on a kind of day (T-260, `days.rs`): that day's trips and period shares.
    pub fn cell_modes_day(&self, day: u32) -> Vec<f32> {
        self.modes_of(None, day as usize)
    }
    /// `cell_modes_of` on a kind of day.
    pub fn cell_modes_of_day(&self, kind: u32, day: u32) -> Vec<f32> {
        self.modes_of(Some(kind as usize), day as usize)
    }
    /// Each purpose kind's trips, rail trips and walked trips in period `q` (a weekday's), three
    /// numbers a kind in `info` order; the kinds add up to `summary`'s (T-260: the weekend's
    /// mode split is worked out from them). Empty before the period is solved.
    pub fn kind_totals(&self, q: usize) -> Vec<f64> {
        let Some(Some(st)) = self.per.get(q) else {
            return vec![];
        };
        let nk = self.totals.len();
        let mut out = vec![0.0; 3 * nk];
        for kind in 0..nk {
            let share = (OUTWARD[kind][q] + RETURN[kind][q]) as f64;
            // a part's (T-1543) as `mode_totals` has it
            if st.part.1 > 1 {
                let lead = st.part.0 == 0;
                out[3 * kind] = if lead { self.totals[kind] * share } else { 0.0 };
                out[3 * kind + 2] = if lead { self.walks[kind] * share } else { 0.0 } - st.walk_lost[kind];
                continue;
            }
            out[3 * kind] = self.totals[kind] * share;
            out[3 * kind + 2] = (self.walks[kind] * share - st.walk_lost[kind]).max(0.0);
        }
        for (i, pair) in self.pairs.iter().enumerate() {
            let pr = st.probability[i];
            out[3 * pair.kind() as usize + 1] += pair.trips as f64
                * (OUTWARD[pair.kind() as usize][q] as f64 * pr[0] as f64 + RETURN[pair.kind() as usize][q] as f64 * pr[1] as f64);
        }
        out
    }
    /// T-2365: as `DemandApi::trip_lengths_day`, every purpose by its own load factor. A sample
    /// counts at its own distance; the rail of a subzone pair at the pair's mean distance, and the
    /// walkers it takes (and the trips between land parts) there too, scaled to the period's.
    pub fn trip_lengths_day(&self, day: u32, mask: u32) -> Vec<f64> {
        let nk = self.totals.len();
        let n2 = 2 * N_LEN;
        let mut out = vec![0f64; 8 * N_LEN];
        let sz = self.engine.sz.as_ref();
        let parted = sz.is_some_and(|s| !s.part.is_empty());
        let (mut wl, mut ul) = (vec![0f64; nk * n2], vec![0f64; nk * n2]);
        for q in 0..PERIODS {
            if mask >> q & 1 == 0 {
                continue;
            }
            let Some(st) = self.per.get(q).and_then(|v| v.as_ref()) else { continue };
            let f: Vec<f64> = (0..nk).map(|k| load_factor(day as usize, everyday(k), q) as f64).collect();
            wl.fill(0.0);
            ul.fill(0.0);
            for (i, pair) in self.pairs.iter().enumerate() {
                let pr = st.probability[i];
                let k = pair.kind() as usize;
                let r = pair.trips as f64 * (OUTWARD[k][q] as f64 * pr[0] as f64 + RETURN[k][q] as f64 * pr[1] as f64);
                if !(r > 0.0) {
                    continue;
                }
                let km = pair.distance / 1000.0;
                let b = len_bin(km);
                out[N_LEN + b] += f[k] * r;
                out[5 * N_LEN + b] += f[k] * r * km as f64;
                add_in(km, r * pair.walk as f64, &mut wl[k * n2..(k + 1) * n2]);
                if parted && sz.unwrap().apart(pair.u() as usize, pair.v as usize) {
                    add_in(km, r, &mut ul[k * n2..(k + 1) * n2]);
                }
            }
            for k in 0..nk {
                scale_to(&mut wl[k * n2..(k + 1) * n2], st.walk_lost[k]);
                scale_to(&mut ul[k * n2..(k + 1) * n2], st.unr_lost.get(k).copied().unwrap_or(0.0));
                let lead = if st.part.0 == 0 { (OUTWARD[k][q] + RETURN[k][q]) as f64 } else { 0.0 };
                let o = k * 6 * N_LEN;
                for x in 0..2 {
                    for b in 0..N_LEN {
                        let i = x * N_LEN + b;
                        out[4 * x * N_LEN + b] += f[k] * lead * self.lens[o + i];
                        out[(4 * x + 2) * N_LEN + b] += f[k] * (lead * self.lens[o + n2 + i] - wl[k * n2 + i]);
                        out[(4 * x + 3) * N_LEN + b] += f[k] * (lead * self.lens[o + 2 * n2 + i] - ul[k * n2 + i]);
                    }
                }
            }
        }
        out
    }
    /// T-2790: `trip_lengths_day`'s trips block kept per purpose: one block of `N_LEN` per purpose,
    /// in `RATE`'s order, adding up to that block bin by bin. Read off the sums made once per zone,
    /// so it costs the same in any zone.
    pub fn trip_lengths_kinds_day(&self, day: u32, mask: u32) -> Vec<f64> {
        let nk = self.totals.len();
        let mut out = vec![0f64; nk * N_LEN];
        for q in 0..PERIODS {
            if mask >> q & 1 == 0 {
                continue;
            }
            let Some(st) = self.per.get(q).and_then(|v| v.as_ref()) else { continue };
            if st.part.0 != 0 {
                continue;
            }
            for k in 0..nk {
                let w = load_factor(day as usize, everyday(k), q) as f64 * (OUTWARD[k][q] + RETURN[k][q]) as f64;
                for b in 0..N_LEN {
                    out[k * N_LEN + b] += w * self.lens[k * 6 * N_LEN + b];
                }
            }
        }
        out
    }
    /// Riders in period `q` boarding at each route node after changing lines, every purpose (T-1530).
    pub fn transfers_in(&self, q: usize) -> Vec<f32> {
        let Some(Some(st)) = self.per.get(q) else { return vec![] };
        self.engine.svc().out_split(transfers_in(&st.g, &st.xi, &st.xfer))
    }
    /// `transfers` on a kind of day (T-260). The purposes' transfers are kept together, so each
    /// period's are scaled by its rail riders' mean load factor that day.
    pub fn transfers_day(&self, sel: &[u8], day: u32) -> Vec<f32> {
        let Some(svc) = self.engine.svc.as_ref() else { return vec![] };
        let dsel = svc.in_any(sel);
        let mut out = vec![];
        for (q, st) in self.per.iter().enumerate() {
            let Some(st) = st else { continue };
            let at = out.len();
            transfer_pairs(&st.g, &st.xi, &st.xfer, &dsel, &mut out);
            if day as usize != WEEKDAY {
                let k = self.kind_totals(q);
                let (mut rail, mut weighted) = (0.0, 0.0);
                for kind in 0..k.len() / 3 {
                    rail += k[3 * kind + 1];
                    weighted += k[3 * kind + 1] * load_factor(day as usize, everyday(kind), q) as f64;
                }
                scale_triples(&mut out[at..], if rail > 0.0 { (weighted / rail) as f32 } else { 0.0 });
            }
        }
        svc.out_pairs(out, sel)
    }
}

#[wasm_bindgen]
impl EverydayApi {
    /// `cell_modes_day` over the periods in `mask` (bit q = period q) whether solved or not, no
    /// rail where a period has no solve (T-325): a zone no station reaches, held by the
    /// auxiliary worker alone, answers for each solving worker's periods in turn, so its bubbles
    /// add up exactly as a solve's would.
    pub fn cell_modes_mask_day(&self, mask: u32, day: u32) -> Vec<f32> {
        self.modes_in(None, day as usize, Some(mask))
    }
    /// `cell_modes_of_day` over the periods in `mask`, as `cell_modes_mask_day`.
    pub fn cell_modes_of_mask_day(&self, kind: u32, mask: u32, day: u32) -> Vec<f32> {
        self.modes_in(Some(kind as usize), day as usize, Some(mask))
    }
    /// `cell_modes_of_day` with the none blocks after (as `cell_unreach_day`'s), the airport's terminals alone at
    /// the activity end (T-4658): what finds them, with no visitor ends counted the other way round.
    pub fn cell_modes_of_day_terminals(&self, kind: u32, day: u32) -> Vec<f32> {
        self.modes_flow(Some(kind as usize), day as usize, None, false)
    }
    /// `cell_modes_of_day_terminals` over the periods in `mask`, as `cell_modes_of_mask_day`.
    pub fn cell_modes_of_mask_day_terminals(&self, kind: u32, mask: u32, day: u32) -> Vec<f32> {
        self.modes_flow(Some(kind as usize), day as usize, Some(mask), false)
    }
}

impl EverydayApi {
    /// Trips walked the whole way in period `q` by purpose (T-509: survey walk shares), as
    /// `kind_totals` has them.
    pub fn kind_walks_all(&self, q: usize) -> Vec<f64> {
        let Some(Some(st)) = self.per.get(q) else {
            return vec![];
        };
        (0..self.totals.len())
            .map(|k| (self.walks[k] * (OUTWARD[k][q] + RETURN[k][q]) as f64 - st.walk_lost[k]).max(0.0))
            .collect()
    }
    /// T-2690: the legs on `day` with no rail of every outing whose two ends are both `inside`
    /// cells, and of those the ones walked: (legs, walked).
    pub fn legs_within(&self, inside: &[bool], day: u32) -> (f64, f64) {
        let day = day as usize;
        let (mut legs, mut walked) = (0f64, 0f64);
        for k in 0..self.destinations.len() {
            let Some((kind, c, d, w, pw)) = self.edge(k) else { continue };
            if !(inside[c] && inside[d]) {
                continue;
            }
            let p = everyday(kind);
            let s: f32 = (0..5).map(|q| share_out(day, p, q) + share_ret(day, p, q)).sum();
            legs += (w * s) as f64;
            walked += (w * s * pw) as f64;
        }
        (legs, walked)
    }
    /// `selection` on a kind of day (T-260): that day's trips and period shares.
    pub fn selection_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        let n = self.engine.city.len();
        let stride = 30 + 4 * n;
        let mut out = vec![0.0; self.totals.len() * stride];
        for (kind, (timing, far, legs, _)) in self.selection_parts(end, cells, day, u32::MAX).into_iter().enumerate() {
            let base = kind * stride;
            out[base..base + 30].copy_from_slice(&timing);
            for (i, &c) in far.iter().enumerate() {
                for m in 0..4 {
                    out[base + 30 + m * n + c as usize] = legs[4 * i + m];
                }
            }
        }
        out
    }
    fn modes_of(&self, only: Option<usize>, day: usize) -> Vec<f32> {
        self.modes_in(only, day, None)
    }
    /// `mask` None: the solved periods, each with its rail. Some: the periods in the mask; a
    /// period's rail only where it has a solve.
    fn modes_in(&self, only: Option<usize>, day: usize, mask: Option<u32>) -> Vec<f32> {
        let mut out = self.modes_all(only, day, mask);
        out.truncate(6 * self.engine.city.len());
        out
    }
    /// Whether a purpose's edges are counted with their visitor ends flipped (T-4658): airport trips only.
    fn flips(&self, kind: usize) -> bool {
        kind == AIRPORT && !self.airport_visitor.is_empty()
    }
    /// `modes_in`'s six blocks, then (T-2214) the trips no way serves at the home end and at the
    /// activity end.
    pub(crate) fn modes_all(&self, only: Option<usize>, day: usize, mask: Option<u32>) -> Vec<f32> {
        self.modes_flow(only, day, mask, true)
    }
    /// `modes_all`; with `visitors` (T-4658) an airport trip's visitor share counts the other way round: the
    /// terminal at the home end and the visitor's cell (a hotel) at the destination end. The totals do not move.
    /// Without, the terminals alone are at the activity end (what finds them).
    pub(crate) fn modes_flow(&self, only: Option<usize>, day: usize, mask: Option<u32>, visitors: bool) -> Vec<f32> {
        let n = self.engine.city.len();
        let mut out = vec![0.0; 8 * n];
        // edges are stored purpose by purpose (`edge`)
        let range = match only {
            Some(kind) if kind < self.totals.len() => self.start[kind]..self.start[kind + 1],
            Some(_) => 0..0,
            None => 0..self.destinations.len(),
        };
        for k in range {
            let Some((kind, c, d, w, pw)) = self.edge(k) else {
                continue;
            };
            let pi = self.edge_pair.get(k).copied().unwrap_or(NONE);
            let mut total = 0.0;
            let mut rail = 0.0;
            let p = everyday(kind);
            for q in 0..5 {
                let held = match mask {
                    Some(m) => m >> q & 1 == 1,
                    None => self.per[q].is_some(),
                };
                // T-1543: a part of the pairs counts its pairs' samples, the first part those of none
                let own = match &self.per[q] {
                    Some(st) if st.part.1 > 1 => if pi == NONE { st.part.0 == 0 } else { pi % st.part.1 == st.part.0 },
                    _ => true,
                };
                if held && own {
                    let (o, r) = (share_out(day, p, q), share_ret(day, p, q));
                    total += w * (o + r);
                    if let (true, Some(st)) = (pi != NONE, &self.per[q]) {
                        let pr = st.probability[pi as usize];
                        rail += w * (o * pr[0] + r * pr[1]);
                    }
                }
            }
            // rail takes from walking and the car in proportion (T-558)
            let walk = (total - rail) * pw;
            let drive = (total - walk - rail).max(0.0);
            // T-2214: between two land parts what rail does not take no way serves
            let (drive, unr) = if self.apart(c, d) { (0.0, drive) } else { (drive, 0.0) };
            // the share counted the other way round, as an airport's visitors are
            let f = if visitors && self.flips(kind) { self.airport_visitor[c] } else { 0.0 };
            for (mode, v) in [rail, walk, drive].into_iter().enumerate() {
                out[mode * n + c] += v * (1.0 - f);
                out[(mode + 3) * n + d] += v * (1.0 - f);
                if f > 0.0 {
                    out[mode * n + d] += v * f;
                    out[(mode + 3) * n + c] += v * f;
                }
            }
            if unr > 0.0 {
                out[6 * n + c] += unr * (1.0 - f);
                out[7 * n + d] += unr * (1.0 - f);
                if f > 0.0 {
                    out[6 * n + d] += unr * f;
                    out[7 * n + c] += unr * f;
                }
            }
        }
        out
    }
}

#[wasm_bindgen]
impl EverydayApi {
    /// T-2214: the trips no way serves (between two land parts, not by rail) over the solved
    /// periods on a kind of day, as `cell_modes_day` counts its modes: two cell blocks, at the
    /// home end and at the activity end; with `kind` under `purpose_count`, that purpose's only.
    pub fn cell_unreach_day(&self, kind: i32, day: u32) -> Vec<f32> {
        let n = self.engine.city.len();
        let only = if kind >= 0 { Some(kind as usize) } else { None };
        self.modes_all(only, day as usize, None).split_off(6 * n)
    }
    /// `cell_unreach_day` over the periods in `mask`, as `cell_modes_mask_day` (T-2435): a bare
    /// zone's No route legs per solving worker's periods, adding up as a solve's do.
    pub fn cell_unreach_mask_day(&self, kind: i32, mask: u32, day: u32) -> Vec<f32> {
        let n = self.engine.city.len();
        let only = if kind >= 0 { Some(kind as usize) } else { None };
        self.modes_all(only, day as usize, Some(mask)).split_off(6 * n)
    }
}

#[wasm_bindgen]
impl EverydayApi {
    /// Each enabled purpose: 30 timing values + 4 far-cell mode blocks (rail, walk, drive, no way). All legs; no cut.
    pub fn selection(&self, end: u32, cells: &[u32]) -> Vec<f32> {
        self.selection_day(end, cells, WEEKDAY as u32)
    }
    /// `selection_day` packed for the demand worker (T-285, T-2256): only the far cells some sample of
    /// the selection reaches, the same numbers. Per purpose kind: 30 timing values, `m`, then `m`
    /// far cells (ascending), their rail, walking, driving and no-way legs, then the four legs among
    /// them whose far cell is selected too.
    pub fn selection_sparse_day(&self, end: u32, cells: &[u32], day: u32) -> Vec<f32> {
        self.selection_sparse_mask_day(end, cells, u32::MAX, day)
    }
    /// `selection_sparse_day` over the solved periods in `mask` alone (bit q = period q; T-336),
    /// as `cell_modes_mask_day`: a zone held by the auxiliary worker alone answers for each
    /// solving worker's periods in turn.
    pub fn selection_sparse_mask_day(&self, end: u32, cells: &[u32], mask: u32, day: u32) -> Vec<f32> {
        let mut out = vec![];
        for (timing, far, legs, inside) in self.selection_parts(end, cells, day, mask) {
            out.extend_from_slice(&timing);
            out.push(far.len() as f32);
            out.extend(far.iter().map(|&c| c as f32));
            for m in 0..4 {
                out.extend((0..far.len()).map(|i| legs[4 * i + m]));
            }
            out.extend(inside);
        }
        out
    }
}

impl EverydayApi {
    /// Per purpose kind: the selection's 30 timing values, the far cells its samples reach
    /// (ascending) and their rail, walking, driving and no-way legs (4 per cell; T-2256). T-285: only the
    /// selection's samples are visited and weighed. A purpose whose samples are laid out by the
    /// selected end (homes for outings, sites for schools) reads their ranges directly; at the
    /// other end the sample list is scanned for selected cells, and only those are weighed. The
    /// samples are taken in the order of the whole list, so every sum is the same as visiting all.
    fn selection_parts(&self, end: u32, cells: &[u32], day: u32, mask: u32) -> Vec<([f32; 30], Vec<u32>, Vec<f32>, [f32; 4])> {
        let day = day as usize;
        let n = self.engine.city.len();
        let selected = super::api::chosen_cells(n, cells);
        let sorted: Vec<usize> = (0..n).filter(|&c| selected[c]).collect();
        // a far cell's slot in this kind's lists
        let mut slot = vec![NONE; n];
        let kinds = self.totals.len();
        let mut parts = Vec::with_capacity(kinds);
        for kind in 0..kinds {
            let (a, b) = (self.start[kind], self.start[kind + 1]);
            let mut timing = [0f32; 30];
            let mut far_cells: Vec<u32> = vec![];
            let mut legs: Vec<f32> = vec![];
            // an airport's visitor share (T-4658) is counted with its ends the other way round (`flipped`)
            let mut visit = |k: usize, flipped: bool| {
                let Some((kind, c, d, w, pw)) = self.edge(k) else { return };
                let f = if self.flips(kind) { self.airport_visitor[c] } else { 0.0 };
                let w = w * if flipped { f } else { 1.0 - f };
                let (near, far) = if (end == 0) != flipped { (c, d) } else { (d, c) };
                if !selected[near] || (flipped && !(f > 0.0)) {
                    return;
                }
                let s = if slot[far] == NONE {
                    slot[far] = far_cells.len() as u32;
                    far_cells.push(far as u32);
                    legs.extend([0.0; 4]);
                    far_cells.len() - 1
                } else {
                    slot[far] as usize
                };
                let pi = self.edge_pair.get(k).copied().unwrap_or(NONE);
                let apart = self.apart(c, d);
                for q in 0..5 {
                    if mask >> q & 1 == 0 {
                        continue;
                    }
                    if let Some(st) = &self.per[q] {
                        for direction in 0..2 {
                            let share = if direction == 0 { share_out(day, everyday(kind), q) } else { share_ret(day, everyday(kind), q) };
                            let pr = if pi == NONE { 0.0 } else { st.probability[pi as usize][direction] };
                            let rail = w * share * pr;
                            let walk = (w * share - rail) * pw;
                            let rest = (w * share - walk - rail).max(0.0);
                            let (drive, none) = if apart { (0.0, rest) } else { (rest, 0.0) };
                            for (m, v) in [rail, walk, rest].into_iter().enumerate() {
                                timing[direction * 15 + m * 5 + q] += v;
                            }
                            for (m, v) in [rail, walk, drive, none].into_iter().enumerate() {
                                legs[4 * s + m] += v;
                            }
                        }
                    }
                }
            };
            // the samples' fixed end: the home for outings, the site for site-anchored purposes
            let fixed_is_near = (end == 0) != site_anchored(kind);
            if self.flips(kind) {
                // either end of a sample can be the selected one: every sample is looked at, both ways
                for k in a..b {
                    if self.destinations[k] != NONE {
                        visit(k, false);
                        visit(k, true);
                    }
                }
            } else if fixed_is_near {
                for &c in &sorted {
                    if let Ok(i) = self.live[kind].binary_search(&(c as u32)) {
                        for k in self.first[kind][i] as usize..self.first[kind][i + 1] as usize {
                            visit(k, false);
                        }
                    }
                }
            } else {
                for k in a..b {
                    let d = self.destinations[k];
                    if d != NONE && selected[d as usize] {
                        visit(k, false);
                    }
                }
            }
            // ascending far cells, as the dense layout reads them
            let mut order: Vec<usize> = (0..far_cells.len()).collect();
            order.sort_unstable_by_key(|&i| far_cells[i]);
            let cells_out: Vec<u32> = order.iter().map(|&i| far_cells[i]).collect();
            let legs_out: Vec<f32> = order.iter().flat_map(|&i| [legs[4 * i], legs[4 * i + 1], legs[4 * i + 2], legs[4 * i + 3]]).collect();
            for &c in &far_cells {
                slot[c as usize] = NONE;
            }
            let inside = super::api::inside_legs(&selected, cells_out.iter().copied().zip(legs_out.chunks_exact(4).map(|l| [l[0], l[1], l[2], l[3]])));
            parts.push((timing, cells_out, legs_out, inside));
        }
        parts
    }
}
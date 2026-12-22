//! The demand workers' API (T-026, T-021): one city's local demand on the player's network, solved
//! period by period. Each demand worker owns one `DemandApi` (its own copy of the city) and
//! solves the periods it was given; periods are independent, so a pool runs them side by side
//! (SPEC 4.4, 7; notes/T-026.md).
//!
//! Per worker: `new` (parse the pack, rebuild the zone gravity), then for every network snapshot
//! `set_network` (station access and subzones, shared by all periods), then per period `solve`
//! (the free-flow first estimate) and `crowd` (one crowding round, method of successive
//! averages). Results per period are read with `summary`, `seg`, `board`, `alight` and
//! `load_of_crush`, all per route node: line by line, the stops in order (run 0) and then in
//! reverse (run 1), the same order `kernel::build_graph` makes.
//!
//! Commutes only; the everyday outings are `everyday.rs`, the regional market `intercity.rs`. A
//! period carries its share of the day's trips to work and trips home. Mode choice runs home -> work; the trips home are the same
//! station pairs reversed (riders go back the way they came, which is exact for park-and-ride),
//! so a period's rail matrix is `to_work x OD + to_home x OD^T`, scaled from one solve.

use super::busmerge::{self, Fold};
use super::clock::now_ms;
use super::network::Catch;
use super::days::{day_rate, load_factor, share_out, share_ret, WEEKDAY};
use super::half::HalfTable;
use super::kernel::*;
use super::lengths::{len_kernel, len_zero, scale_to, LenOut, LenSums, MIN_TRIP_KM, N_LEN};
use super::lod::{self, Lod};
use super::network::{Network, PERIODS, TRAM_CARS};
use super::pack::{self, City};
use super::purpose::WORK;
use crate::shared::{PERIOD_HOURS, PERIOD_ROW};
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// Share of the day's trips to work, and home, that start in each period (`purpose::WORK_ROW`).
pub const TO_WORK: [f32; PERIODS] = super::purpose::WORK_ROW.out;
pub const TO_HOME: [f32; PERIODS] = super::purpose::WORK_ROW.ret;
/// Busiest hour of a period against its mean hour (crowding is judged at the busiest hour).
pub const PEAK_HOUR_FACTOR: [f32; PERIODS] = crate::shared::PEAK_HOUR_FACTOR;
/// A 20 m car (T-2186, notes/T-2147.md): its seats; its rated load, 100%, which crowding is
/// counted against (a New York car at its planning guideline, Japan's 定員); and its crush load,
/// 150% of rated, the most it takes (the queue, the wait for room, the boarding account). A Standard bus
/// is 7/24 of a car in all three (`network::BUS_CARS`, T-2919, T-5950).
pub const SEATS_PER_CAR: f32 = crate::shared::SEATS_PER_CAR as f32;
pub const RATED_PER_CAR: f32 = crate::shared::RATED_PER_CAR as f32;
pub const CRUSH_PER_CAR: f32 = crate::shared::CRUSH_PER_CAR as f32;
/// The rail propensity (docs/demand.md 4.3), one worldwide value fitted on six cities' real
/// networks (T-509), 0 since T-636 (the rail share comes from time and money alone); the everyday
/// layer adds `Params::everyday_asc_rail`, 0 as well.
pub const ASC_RAIL: f32 = 0.0;
/// What a country adds to `ASC_RAIL` (ISO 3166-1 alpha-2, the pack's `country`), for its
/// commutes, everyday trips and the regional layer's commutes from its zones; any other country
/// adds 0. Empty since T-636 (Japan's +0.5 went); the hook stays for a later country fit.
pub const COUNTRY_ASC_RAIL: &[(&str, f32)] = &[];
pub fn country_asc_rail(country: &str) -> f32 {
    COUNTRY_ASC_RAIL.iter().find(|(c, _)| *c == country).map_or(0.0, |&(_, v)| v)
}
/// US value of time: $20/hour, or 3 perceived minutes per dollar (T-067).
pub const FARE_MIN_PER_USD: f32 = 3.0;

/// GDP per head at market rates, US$, of a country (ISO alpha-2): the app's own table
/// (game/countryIncome.json `usd`, T-1521), for paid parking by income (T-2278).
pub fn country_gdp_usd(country: &str) -> Option<f32> {
    static TABLE: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| serde_json::from_str(include_str!("../../../app/src/game/countryIncome.json")).unwrap_or(serde_json::Value::Null));
    t["usd"][country].as_f64().map(|v| v as f32)
}

/// `flows` leaves out the far cells holding this share of the selection's commuters, the
/// smallest first (they go to the cut totals), to keep the answer small (T-098).
pub const FLOW_CUT: f64 = 0.01;
/// Upper edges of `DemandApi::commute_walk_bands`'s distance bands, km (the everyday table's).
pub const WALK_BANDS_KM: [f32; 8] = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0];

pub(crate) struct Period {
    pub(crate) net: Network,
    pub(crate) p: Params,
    pub(crate) g: Graph,
    /// Loads averaged over the rounds so far.
    avg: Loads,
    rail: f64,
    /// T-1300: `ModeOut::sense`, averaged like `rail`
    rail_d: FareSense,
    /// T-2365: `ModeOut::len`, averaged like `rail`
    len: LenOut,
    walk: f64,
    /// T-2214: trips no way serves (between two land parts, not by rail), as `walk`.
    unr: f64,
    trips: f64,
    pub(crate) round: usize,
    ms: f64,
    pairs: u64,
    /// Where the rail trips come from and go to, averaged like the loads (T-078's demand views).
    pub(crate) sub: Arc<SubOut>,
    /// The crowding factors the last pass was solved with, and whether every pass so far used
    /// these same ones (free flow is all ones). Then another pass with them would give exactly
    /// the loads already averaged in, so the round is skipped (T-119).
    fac: Vec<f32>,
    uniform: bool,
    /// The segment loads the last crowding round was priced on (`kernel::settled`, T-434).
    seen: Vec<f32>,
    /// Transfers platform to platform (T-176): the slots of `g`, averaged like the loads.
    xi: XferIndex,
    xfer: Vec<f32>,
    /// T-1543: the part of the origins solved (`DemandApi::part`). A part's figures add up with
    /// the other parts' to the whole's: the trips and the walking with no rail are the first
    /// part's alone, and each part's walking is less the walkers its own rail trips take.
    part: (u32, u32),
}

/// A pass's rail trips by place (`kernel::ModeOut`), both directions of the period's commutes
/// counted at their home and work ends.
#[derive(Clone)]
pub(crate) struct SubOut {
    /// Rail trips by home/work subzone, and the walkers rail takes by home/work subzone (`ModeOut`).
    pub(crate) rail_home: Vec<f32>,
    rail_work: Vec<f32>,
    walk_lost_home: Vec<f32>,
    walk_lost_work: Vec<f32>,
    /// T-2214: rail trips between two land parts by home/work subzone (`ModeOut::unr_lost_by_sub`;
    /// empty with no parts).
    unr_lost_home: Vec<f32>,
    unr_lost_work: Vec<f32>,
    /// Per access entry (`Subzones::acc_st`): rail trips using that station from that subzone
    /// at the home end, and at the work end.
    acc_home: Vec<f32>,
    acc_work: Vec<f32>,
    /// Rail trips by (home station, work station) before the trips home are reversed, over the
    /// stations in the subzones' access lists only (`DemandApi::od_st`; every other station's row
    /// and column are zero, and a city a few stations reach would hold a whole network's S x S
    /// otherwise, T-398). Only the station and place views read it, so it is kept at 16 bits a number (T-3160).
    pub(crate) od: HalfTable,
}

impl SubOut {
    fn array_bytes(&self) -> usize {
        use super::mem::vb;
        vb(&self.rail_home) + vb(&self.rail_work) + vb(&self.walk_lost_home) + vb(&self.walk_lost_work)
            + vb(&self.unr_lost_home) + vb(&self.unr_lost_work) + vb(&self.acc_home) + vb(&self.acc_work)
    }
    fn empty() -> SubOut {
        SubOut { rail_home: vec![], rail_work: vec![], walk_lost_home: vec![], walk_lost_work: vec![], unr_lost_home: vec![], unr_lost_work: vec![], acc_home: vec![], acc_work: vec![], od: HalfTable::default() }
    }
    /// Every figure times `k` (T-1538's estimate of one period from another).
    fn scaled(&self, k: f32) -> SubOut {
        let s = |v: &[f32]| v.iter().map(|x| x * k).collect::<Vec<f32>>();
        SubOut { rail_home: s(&self.rail_home), rail_work: s(&self.rail_work), walk_lost_home: s(&self.walk_lost_home), walk_lost_work: s(&self.walk_lost_work), unr_lost_home: s(&self.unr_lost_home), unr_lost_work: s(&self.unr_lost_work), acc_home: s(&self.acc_home), acc_work: s(&self.acc_work), od: HalfTable::build(self.od.len(), |i| self.od.get(i) * k) }
    }
    /// T-2214: the rail trips between two land parts in all.
    fn unr_rail(&self) -> f64 {
        self.unr_lost_home.iter().map(|&x| x as f64).sum()
    }
    /// Subzone `u`'s `unr_lost_home` or `unr_lost_work` (0 with no parts).
    #[inline]
    fn unr_lost(&self, home: bool, u: usize) -> f32 {
        (if home { &self.unr_lost_home } else { &self.unr_lost_work }).get(u).copied().unwrap_or(0.0)
    }
    fn msa(&mut self, new: &SubOut, round: usize) {
        msa(&mut self.rail_home, &new.rail_home, round);
        msa(&mut self.rail_work, &new.rail_work, round);
        msa(&mut self.walk_lost_home, &new.walk_lost_home, round);
        msa(&mut self.walk_lost_work, &new.walk_lost_work, round);
        msa(&mut self.unr_lost_home, &new.unr_lost_home, round);
        msa(&mut self.unr_lost_work, &new.unr_lost_work, round);
        msa(&mut self.acc_home, &new.acc_home, round);
        msa(&mut self.acc_work, &new.acc_work, round);
        self.od.msa(&new.od, round);
    }
}

/// T-558: all-day trips with no rail that walk, by home and by work slot, and (T-2214) those no
/// way serves (`Gravity::no_rail_by_slot`).
fn no_rail_trips(z: &Zones, gr: &Gravity, p: &Params, nr: &NoRail) -> NoRailSlots {
    gr.no_rail_by_slot(z, p, nr)
}

/// T-276: `DemandApi::home_k` and `work_k`. With a joint gravity shipped for these zones, each
/// zone's trips kept in the pack over its weight; otherwise the pack's trips over its total weight
/// (every commute stays in the pack).
fn zone_trip_factors(city: &City, z: &Zones, gr: &Gravity, from_pack: bool) -> (Vec<f32>, Vec<f32>) {
    let (tp, tj) = city.totals();
    match city.gravity.as_ref().filter(|g| from_pack && g.home.len() == z.n && g.work.len() == z.n) {
        Some(g) => (
            (0..z.n).map(|i| if z.pop[i] > 0.0 { (g.home[i] / z.pop[i]) as f32 } else { 0.0 }).collect(),
            (0..z.n).map(|i| if z.jobs[i] > 0.0 { (g.work[i] / z.jobs[i]) as f32 } else { 0.0 }).collect(),
        ),
        None => (vec![(gr.total / tp.max(1e-9)) as f32; z.n], vec![(gr.total / tj.max(1e-9)) as f32; z.n]),
    }
}

struct Shown {
    sig: String,
    mask: u32,
    sub: [Option<Arc<SubOut>>; PERIODS],
    // The live layout serves both versions until a rebuild displaces it.
    layout: Option<Box<ShownLayout>>,
}

struct ShownLayout {
    sz: Option<Subzones>,
    od_st: Vec<u32>,
    od_at: Vec<u32>,
    stations: usize,
}

struct SelectionView<'a> {
    sz: Option<&'a Subzones>,
    od_st: &'a [u32],
    od_at: &'a [u32],
    stations: usize,
    sub: [Option<&'a SubOut>; PERIODS],
}

#[wasm_bindgen]
pub struct DemandApi {
    shown: Option<Shown>,
    /// Shared with the city's everyday layer (`with_weights`, T-399).
    pub(crate) city: Arc<City>,
    /// Total residents of the pack (sum of its `pop` array, not `city.pop` when the pack ships
    /// `commute_home`).
    residents: f64,
    pub(crate) z: Arc<Zones>,
    pub(crate) gr: Arc<Gravity>,
    /// The home and work weights station access and subzones are built on in place of
    /// `city.pop` and `city.jobs` (`with_weights`); None for the commutes.
    weights: Option<(Vec<f32>, Vec<f32>)>,
    pub(crate) base: Params,
    /// What the zone pairs' choice with no rail reads (T-558): the commutes' walking with no
    /// rail, by zone pair, for the totals and the pair loop alike.
    pub(crate) nr: Arc<NoRail>,
    /// All-day home -> work trips that would walk with no rail (`Gravity::no_rail_by_zone`), and
    /// the same by home zone and by work zone.
    /// T-2214: by slot of the pack's land parts (`kernel::Parts`, `DemandApi::slot`; by zone with
    /// none).
    walk_all: f64,
    walk_home_zone: Vec<f64>,
    walk_work_zone: Vec<f64>,
    /// T-2214: all-day home -> work trips between two land parts, which no way but rail serves, in
    /// all and by slot at the home end and at the work end (empty with no parts).
    unr_all: f64,
    unr_home: Vec<f64>,
    unr_work: Vec<f64>,
    /// T-276: per zone, the pack's trips a day per unit of home weight (`city.pop`) and of work
    /// weight (`city.jobs`): `zone_trip_factors`, less the zone's trips under the cut
    /// (`Gravity::drop_short`, T-5980).
    home_k: Vec<f32>,
    work_k: Vec<f32>,
    pub(crate) svc: Option<Service>,
    pub(crate) sz: Option<Subzones>,
    /// The stations a trip can end at (`egress_stations`): the only ones strategies are searched to.
    pub(crate) want: Vec<bool>,
    /// The stations in the subzones' access lists, ascending, and each station's place among them
    /// (`u32::MAX` if absent): the rows and columns of `SubOut::od`.
    od_st: Vec<u32>,
    od_at: Vec<u32>,
    pub(crate) per: Vec<Option<Period>>,
    pub(crate) fare_per_km: f32,
    pub(crate) fare_km: Vec<f32>,
    /// T-1626: each route node's fare multiplier (`set_fare_mul`); empty: all 1.
    pub(crate) fare_mul: Vec<f32>,
    /// T-3578: each route node's base multiplier (`set_base_mul`); empty: all 1.
    pub(crate) base_mul: Vec<f32>,
    /// Per-station base fare multiplier (`set_base_at`); empty: all 1.
    pub(crate) base_at: Vec<f32>,
    /// T-3740: the fare zones of the demand stations (`set_fare_zones`), US$; empty: none.
    pub(crate) fare_zones: FareZones,
    /// The fare curve's knots, km and US$ in pairs (T-883, `set_fare_curve`); empty for the straight line.
    pub(crate) fare_curve: Vec<f32>,
    pub(crate) fare_limit: Option<(f32, f32)>,
    open_ms: f64,
    /// The complex of each station of the next `set_network` (`set_complexes`, T-161).
    complex_in: Vec<u32>,
    /// The upgrades of each station of the next `set_network` (`set_upgrades`, T-1281).
    ups_in: Vec<u8>,
    /// The passages of the next `set_network` (`set_passages`, T-1281).
    passages_in: Vec<u32>,
    /// The separated station pairs of the next `set_network` (`set_apart`, T-4048).
    apart_in: Vec<u32>,
    /// The service span of the next `set_network` (`set_span`, T-842).
    span_in: Vec<f32>,
    /// The shared stretches' gaps of the next `set_network` (`set_gaps`, T-4514).
    gaps_in: Vec<f32>,
    /// The island platform ids of the next `set_network` (`set_islands`, T-3978).
    islands_in: Vec<u32>,
    /// set_bus (T-1464)
    bus_in: (Vec<u32>, Vec<f32>),
    /// Per line of the network `set_network` is given, 1 if it runs on tram track (`set_tram_lines`).
    tram_in: Vec<u8>,
    /// The reverse runs' stops of the next `set_network` (`set_back_stops`, T-3348).
    back_in: Vec<u32>,
    /// T-6632: per line and direction, the packed `2 * line + dir` it carries on into, or `u32::MAX` (`set_runs_on`).
    on_in: Vec<u32>,
    /// The ferry lines and the stops at grade of the next `set_network` (`set_stairs`, T-3888).
    pier_in: (Vec<u8>, Vec<u8>),
    /// T-3892: which lines are ferries (`set_ferry`), by `set_network`'s line; empty with none.
    pub(crate) ferry: Vec<bool>,
    /// T-124: the periods (bit q) whose inputs the last `set_network` and `set_fares` left as they
    /// were, so their results were kept; and whether the layout was, so access was kept.
    pub(crate) same: u32,
    pub(crate) layout_same: bool,
    /// Whether `svc` and the periods were built with the parameters as they stand.
    reusable: bool,
    /// The level the zone was opened at (`at_level`), which its everyday layer samples by.
    pub(crate) lod: Lod,
    /// T-1543 (`set_part`): the part of the origins `solve` covers, part k of n; (0, 1) all.
    pub(crate) part: (u32, u32),
    /// T-2365: the day's commutes by length (`len_base`), worked out on first use.
    len_base: std::cell::OnceCell<LenBase>,
}

/// T-2496: heap bytes by structure (`demand::mem`).
impl DemandApi {
    /// Everything this population holds, under `at`; with `shared` the cells, zones, gravity and
    /// parameters' tables it shares with its everyday layer too (counted once, with the commutes).
    pub(crate) fn mem_into(&self, r: &mut super::mem::Report, at: &str, shared: bool) {
        use super::mem::{self, vb};
        if shared {
            mem::city(&self.city, r, at);
            r.add(format!("{at}zones"), mem::zones(&self.z));
            mem::gravity(&self.gr, r, at);
            r.add(format!("{at}no rail (NoRail)"), self.nr.heap_bytes());
            let b = &self.base;
            r.add(format!("{at}routes (walks, drives)"), b.routes.as_ref().map_or(0, |x| x.heap_bytes()));
            r.add(format!("{at}home density, cordon"), b.home_dens.as_ref().map_or(0, |x| vb(x)) + b.cordon.as_ref().map_or(0, |x| vb(x)));
            r.add(format!("{at}land parts"), b.parts.as_ref().map_or(0, |p| vb(&p.cell) + vb(&p.z_off) + vb(&p.s_part) + vb(&p.s_pop) + vb(&p.s_jobs) + vb(&p.cell_slot) + vb(&p.mixed)));
        }
        r.add(format!("{at}weights"), self.weights.as_ref().map_or(0, |(a, b)| vb(a) + vb(b)));
        r.add(format!("{at}per zone (walk, unr, home_k, work_k)"), vb(&self.walk_home_zone) + vb(&self.walk_work_zone) + vb(&self.unr_home) + vb(&self.unr_work) + vb(&self.home_k) + vb(&self.work_k));
        if let Some(s) = &self.svc {
            r.add(format!("{at}service"), vb(&s.st_x) + vb(&s.st_y) + vb(&s.st_map) + vb(&s.line_off) + vb(&s.stops) + vb(&s.stop_xy) + vb(&s.times) + vb(&s.tph) + vb(&s.cars) + vb(&s.group) + vb(&s.span) + vb(&s.ups) + vb(&s.passages) + vb(&s.catches) + s.catches.iter().map(|c| vb(&c.pts)).sum::<usize>() + vb(&s.st_bus) + vb(&s.st_tram) + vb(&s.back) + vb(&s.on));
        }
        if let Some(s) = &self.sz {
            mem::subzones(s, r, at);
        }
        r.add(format!("{at}stations (want, od_st, od_at), fares, inputs"), vb(&self.want) + vb(&self.od_st) + vb(&self.od_at) + vb(&self.fare_km) + vb(&self.fare_mul) + vb(&self.base_mul) + vb(&self.base_at) + vb(&self.fare_curve) + vb(&self.complex_in) + vb(&self.ups_in) + vb(&self.passages_in) + vb(&self.apart_in) + vb(&self.span_in) + vb(&self.gaps_in) + vb(&self.islands_in) + vb(&self.bus_in.0) + vb(&self.bus_in.1) + vb(&self.tram_in) + vb(&self.back_in) + vb(&self.on_in) + vb(&self.pier_in.0) + vb(&self.pier_in.1));
        let (mut net, mut g, mut avg, mut od, mut sub, mut rest) = (0, 0, 0, 0, 0, 0);
        for p in self.per.iter().flatten() {
            net += mem::network(&p.net);
            g += mem::graph(&p.g);
            avg += mem::loads(&p.avg);
            let s = &p.sub;
            od += s.od.heap_bytes();
            sub += s.array_bytes();
            rest += vb(&p.fac) + vb(&p.seen) + mem::xfer(&p.xi) + vb(&p.xfer) + vb(&p.len.rail) + vb(&p.len.walk) + vb(&p.len.unr);
        }
        if let Some(h) = &self.shown {
            let mut bytes = h.sig.capacity();
            if let Some(l) = &h.layout {
                bytes += vb(&l.od_st) + vb(&l.od_at) + std::mem::size_of::<ShownLayout>();
                if let Some(sz) = &l.sz {
                    mem::subzones(sz, r, &format!("{at}kept final: "));
                }
            }
            for s in h.sub.iter().flatten().filter(|s| Arc::strong_count(s) == 1) {
                bytes += s.od.heap_bytes() + s.array_bytes();
            }
            r.add(format!("{at}kept final's views"), bytes);
        }
        r.add(format!("{at}periods: network copies"), net);
        r.add(format!("{at}periods: graphs"), g);
        r.add(format!("{at}periods: loads"), avg);
        r.add(format!("{at}periods: station OD (sub.od)"), od);
        r.add(format!("{at}periods: by subzone and access entry (sub)"), sub);
        r.add(format!("{at}periods: crowding, transfers, lengths"), rest);
    }
    /// `mem_into` of everything, as text (`bin/demand_mem.rs`).
    pub fn mem_report(&self) -> String {
        let mut r = super::mem::Report::default();
        self.mem_into(&mut r, "", true);
        r.text()
    }
}

/// T-2365: a pack's commutes a day by length with no network: all, walking, and between two land
/// parts (`LenSums` each; `DemandApi::len_base`).
struct LenBase {
    trips: LenSums,
    walk: LenSums,
    unr: LenSums,
}

/// Per period: start hour, end hour, demand level (0 high, 1 medium, 2 low), share of trips to
/// work, share of trips home, peak-hour factor. Six numbers each, from the one definition in
/// `track::params` plus this module's shares.
#[wasm_bindgen]
pub fn demand_periods() -> Vec<f64> {
    (0..PERIODS)
        .flat_map(|q| {
            let (h0, h1) = PERIOD_HOURS[q];
            [h0, h1, PERIOD_ROW[q] as f64, TO_WORK[q] as f64, TO_HOME[q] as f64, PEAK_HOUR_FACTOR[q] as f64]
        })
        .collect()
}

/// Multiply the riders of `transfer_pairs` triples (route node in, out, riders) by `f` (T-260).
pub(crate) fn scale_triples(v: &mut [f32], f: f32) {
    if f == 1.0 {
        return;
    }
    for t in v.chunks_exact_mut(3) {
        t[2] *= f;
    }
}

/// Free the strategy tables the populations on this thread share (`kernel::with_skims`); a worker
/// calls it when it has finished a period's stage (T-119).
#[wasm_bindgen]
pub fn release_skims() {
    clear_skim_cache();
}

mod fares;
mod flows;
pub(super) use flows::{chosen_cells, inside_legs};
mod pass;
mod readers;
mod service;
mod setup;
mod solve;
mod views;
pub(crate) use fares::*;
pub(crate) use service::*;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod bus_tests;
#[cfg(test)]
mod tram_tests;
#[cfg(test)]
mod islands_tests;

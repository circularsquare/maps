//! T-4299: what a state reads of the model's money (the upkeep, the costs, the fleets' needs, each
//! line's upkeep share and each station's upgrade upkeep), kept per record and worked out again only for the records
//! named since the last read (notes/T-4299.md "What names a change"):
//!  - an edge or node: in an applied edit's `Dirty` (undo, redo and owed services too), re-priced outside an edit
//!    (`Network::take_priced`), or at an end of an edge named (a node's junction, kind and one-platform rule read the
//!    edges at it). Spread prices follow nearby pieces and old and current groups. Held sides need a fresh
//!    spread on any edge or node edit because their curves can reach beyond the stored pushes;
//!  - a line: noted by the service (`Service::take_kept`: rebuilt, rescheduled, re-timed, a weekend setting).
//!    Fleet needs follow noted lines and changed line money;
//!    A line made, deleted or brought back is named by its row (`LineK::ok`): an answered edit's service work, which
//!    notes it, comes only after the figures are read;
//!  - the passages and station buildings, set outside the undo history (`ModelChange::Extras`);
//!  - everything: a new model, a load or reload (`Service` noting every line), the water mask changed.
//! The edge and node totals are exact sums (`Fx`), so taking a record's old part off and adding its new one gives
//! what adding every record's part afresh gives: `TrackApi::kept_check` compares the two. The state's first read also
//! compares every line's money numbers (`LineMoney`) and the passages and buildings, a net for a change nothing named:
//! one it catches is a namer missing (`unnamed`, which the check reports). What is still worked out
//! whole on a change is said where it is: the lines' money (a pass over the lines), the flat crossings,
//! passages and station buildings.

use super::*;
use crate::track::compile::MoveEnds;
use crate::track::loops::beside_nodes;
use crate::track::net::{app_entry, with_part, PathEntry, Spreads};
use crate::track::service::LineSvc;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::hash::{Hash, Hasher};

/// An exact sum of US$M figures: each term in whole steps of 2^-64 in an i128, so terms come off and go on in any
/// order to the total a whole sum gives (a term is off by at most 2^-65 US$M).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Fx(i128);
const FX_ONE: f64 = 18_446_744_073_709_551_616.0;
impl Fx {
    fn of(x: f64) -> Fx {
        Fx((x * FX_ONE).round() as i128)
    }
    fn get(self) -> f64 {
        self.0 as f64 / FX_ONE
    }
}
impl std::ops::AddAssign for Fx {
    fn add_assign(&mut self, o: Fx) {
        self.0 += o.0;
    }
}
impl std::ops::SubAssign for Fx {
    fn sub_assign(&mut self, o: Fx) {
        self.0 -= o.0;
    }
}

/// a part of a share going to no line (`line_upkeep_periods`' `[-1, rest]`)
pub(super) const REST: u32 = u32::MAX;

/// An edge's parts, as last worked out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct EdgeK {
    /// its ends while alive
    ends: Option<[u32; 2]>,
    bbox: Option<[f64; 4]>,
    /// its upkeep and its route-km where upkept (`edge_upkeep`)
    up: Fx,
    km: Fx,
    /// its price to the total and the built cost
    cost: [Fx; 2],
}

/// A node's parts, as last worked out.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct NodeK {
    /// 1 an upkept station, 2 an upkept port
    kind: u8,
    /// a station's upkeep (`station_upkeep`) where an upkept station
    station: Fx,
    parts: ([f64; 3], [f64; 3]),
    /// its station, upgrades and junction to the total and the built cost (`Network::node_cost_parts`)
    cost: [Fx; 2],
    /// A member may leave its group before the old owner's price is refreshed.
    owner: Option<u32>,
    /// the piece an anchor station stands on: where the stations beside it are found once it is gone (`loops::on_loop`)
    piece: Option<u32>,
}

/// What a line's money reads of it, compared at every refresh: a change names it.
#[derive(Clone, Debug, Default, PartialEq)]
struct LineMoney {
    /// its service's ok, running, bus, ferry and live-runs bits, and the network's broken bit (bit 8)
    flags: u64,
    cars: u32,
    trains: [u32; SLOTS],
    /// floats as their bits, so a comparison is exact
    round_trip: [u64; SLOTS],
    /// (no price reads this or `round_trip`: they catch a changed run nothing named, which `profile_meta` needs)
    lap_m: u64,
    /// a line in the network: its ok and fleet-kind bits, `trains_of` and `line_tph` (as bits)
    net: Option<(u64, Option<[u32; 5]>, [u32; SLOTS])>,
    /// trains a day, weighting its share of the upkeep (`line_upkeep_periods`)
    weight: f64,
}

/// A line's share units, as last worked out: the edges of its plan and the stations it is counted at. Every live line of
/// the network has its row, its service made or still owed.
#[derive(Clone, Debug, Default, PartialEq)]
struct LineK {
    ok: bool,
    bus: bool,
    edges: Vec<u32>,
    stops: Vec<u32>,
    /// a bus line's road metres (`Network::bus_road_m`), NaN for any other line
    road: f64,
    busway_m: f64,
    /// the share of a bus line's road outside the inactive cities (`inactive::bus_paid`), 1 for any other line
    paid: f64,
    /// the edges its trains run (`capacity::edges_in_use`: an active rail line's (`line_active_rail`) live runs), ascending
    used: Vec<u32>,
    /// its moves through nodes (`capacity::move_conflicts`: node, arriving entry, leaving entry, each naming its part),
    /// ascending
    moves: Vec<(u32, PathEntry, PathEntry)>,
    /// what these were made from (`units_key`)
    key: u64,
}

#[derive(Debug)]
pub(super) struct Kept {
    /// what was named since the last refresh; `all`: everything (a new model, a load);
    /// `extras`: the passages or buildings changed
    edges: Vec<u32>,
    nodes: Vec<u32>,
    extras: bool,
    all: bool,
    /// what the state's full read last found moved with nothing naming it, for `TrackApi::kept_check`
    unnamed: Option<String>,
    /// the water mask the parts were worked out under
    mask: u32,
    e: Vec<EdgeK>,
    n: Vec<NodeK>,
    spreads: Arc<Spreads>,
    held: BTreeSet<u32>,
    money: Vec<LineMoney>,
    l: Vec<LineK>,
    // the edge and node totals
    track: Fx,
    km: Fx,
    stations: Fx,
    count: i64,
    port_count: i64,
    cost: [Fx; 2],
    /// moves on whenever a refresh found anything named: the lines' money is of one model state
    pub(super) gen: u64,
    fleet: [u32; FLEETS],
    /// the shares, for the hours a day of each period they were asked with
    hours: Vec<f64>,
    share: Vec<Fx>,
    rest: Fx,
    unit_e: Vec<Vec<(u32, Fx)>>,
    unit_n: Vec<Vec<(u32, Fx)>>,
    unit_b: Vec<Vec<(u32, Fx)>>,
    /// the lines counted stopping at each station (`upkeep_shares_of`'s stopping), ascending
    stop_at: HashMap<u32, Vec<u32>>,
    pub(super) bus_at: HashMap<u32, Vec<u32>>,
    /// per edge, how many lines' trains run it (`LineK::used`)
    in_use: Vec<u32>,
    /// per node, the moves the lines take through it (`LineK::moves`: arriving and leaving entries, how many lines),
    /// and where two of those cross (`capacity::move_conflicts`' pairs), by node
    node_moves: HashMap<u32, BTreeMap<(PathEntry, PathEntry), u32>>,
    pairs: BTreeMap<u32, Vec<[u32; 5]>>,
    pairs_dirty: Vec<u32>,
    /// T-5801: per line, its live runs' platform spans (`LineSvc::platform_spans`) for `guard_platforms`
    plat_spans: Vec<[Vec<(f64, f64)>; 2]>,
    /// the lines whose weight or share units moved in this refresh: their every edge and stop has its share worked out
    /// again
    weighed: Vec<u32>,

    /// `profile_meta`: per line its profiles' rows (phase count, trip seconds, path length), the slots worked out they
    /// were made for, the rows laid out with each one's first phase, and the first line to lay out again
    meta_rows: Vec<Vec<[f32; 3]>>,
    meta_slots: Vec<usize>,
    meta: Vec<f32>,
    meta_from: Option<usize>,
    /// the list flags the clock worker's rows read, per edge and node (`edge_flags`, `node_flags`), and the records whose
    /// flags or upgrade upkeep moved since `take_flags` (`flags_all`: every one)
    ef: Vec<EdgeFlags>,
    nf: Vec<NodeFlags>,
    flag_edges: Vec<u32>,
    flag_nodes: Vec<u32>,
    flags_all: bool,
    /// what was read last, for this `gen`: the upkeep, the costs and the shares
    out_upkeep: Option<(u64, Vec<f64>)>,
    out_costs: Option<(u64, [f64; 2])>,
    out_shares: Option<(u64, Vec<f64>)>,
    /// each BRT line's part of the lanes' upkeep (`Network::brt_upkeep_m`), as the bus units were worked out with
    lanes: Vec<f64>,
    /// each station's upgrade upkeep a game day (`upgrade_upkeep_by_node`), those over 0, and the stations with a passage's
    /// or building's part, with what the passages and buildings were as last read
    up: BTreeMap<u32, f64>,
    up_of: Vec<f64>,
    extra: Vec<u32>,
    extra_key: u64,
    /// each station building's members as last worked out (`building::members`, a pass over the stations), by its place in
    /// `Network::buildings`: worked out again when the buildings change, or for a station named that is or was a member
    pub(super) members: Vec<Vec<u32>>,
    near: Vec<[u32; 2]>,
    links: Vec<[u32; 2]>,
    apart: Vec<[u32; 2]>,
    /// Lowest station id for the map and dots respectively.
    pub(super) groups: BTreeMap<u32, [u32; 2]>,
    pub(super) complex_epoch: u32,
    empty: Fx,
}

impl Default for Kept {
    fn default() -> Self {
        Kept { edges: vec![], nodes: vec![], extras: false, all: true, unnamed: None, mask: 0, e: vec![], n: vec![], money: vec![], l: vec![], track: Fx::default(), km: Fx::default(), stations: Fx::default(), count: 0, port_count: 0, cost: [Fx::default(); 2], gen: 0, spreads: Arc::default(), held: BTreeSet::new(), fleet: [0; FLEETS], hours: vec![], share: vec![], rest: Fx::default(), unit_e: vec![], unit_n: vec![], unit_b: vec![], stop_at: HashMap::new(), bus_at: HashMap::new(), in_use: vec![], node_moves: HashMap::new(), pairs: BTreeMap::new(), pairs_dirty: vec![], plat_spans: vec![], weighed: vec![], meta_rows: vec![], meta_slots: vec![], meta: vec![], meta_from: Some(0), ef: vec![], nf: vec![], flag_edges: vec![], flag_nodes: vec![], flags_all: true, out_upkeep: None, out_costs: None, out_shares: None, lanes: vec![], up: BTreeMap::new(), up_of: vec![], extra: vec![], extra_key: 0, members: vec![], near: vec![], links: vec![], apart: vec![], groups: BTreeMap::new(), complex_epoch: 0, empty: Fx::default() }
    }
}

fn edge_now(n: &Network, e: usize) -> EdgeK {
    if e >= n.edge_alive.len() || !n.edge_alive[e] {
        return EdgeK::default();
    }
    let (up, km) = match edge_upkeep(n, e) {
        Some(u) => (Fx::of(u), Fx::of(n.edge_len[e] / 1000.0)),
        None => (Fx::default(), Fx::default()),
    };
    let c = n.edge_cost[e];
    // (a constructed piece's tracks still in the blueprint are not in the built cost, as `total_and_built_cost`)
    EdgeK { bbox: n.edge_box(e as u32), ends: Some([n.edge_a[e], n.edge_b[e]]), up, km, cost: [Fx::of(c), if n.edge_built[e] { Fx::of(n.built_edge_cost(e as u32)) } else { Fx::default() }] }
}

fn node_now(n: &Network, i: usize, held: &mut BTreeSet<u32>) -> NodeK {
    held.remove(&(i as u32));
    if i >= n.node_alive.len() || !n.node_alive[i] {
        return NodeK::default();
    }
    let kind = if upkept_station(n, i) { 1 } else if upkept_port(n, i) { 2 } else { 0 };
    let upkeep = if kind == 1 { Fx::of(station_upkeep(n, i)) } else { Fx::default() };
    let v = i as u32;
    let station = n.platform_len(v) > 0;
    let (t, b) = n.node_cost_parts(i);
    let sum = |v: [f64; 3]| {
        let mut s = Fx::default();
        for x in v {
            s += Fx::of(x);
        }
        s
    };
    let owner = (station && n.station_faced(v)).then(|| n.stored_spread_group(v).0);
    if owner.is_some() && n.spread_node(v) == v && n.station_planned(v) {
        held.insert(v);
    }
    NodeK { kind, station: upkeep, parts: (t, b), cost: [sum(t), sum(b)], owner, piece: n.anchor_of(v).map(|a| a.0) }
}

/// what a line's money reads of it, and its weight for the shares at `slot_hours`
fn line_money(w: &TrackWorld, slot_hours: &[f64; SLOTS], l: usize) -> LineMoney {
    let (n, s) = (&w.net, &w.svc.lines[l]);
    let in_net = l < n.line_count();
    let broken = in_net && n.line_broken.get(l).copied().unwrap_or(false);
    LineMoney {
        flags: s.ok as u64
            | (s.running as u64) << 1
            | (s.bus.is_some() as u64) << 2
            | (s.ferry as u64) << 3
            | (s.live_runs() as u64) << 4
            | (broken as u64) << 8
            | (s.built as u64) << 9,
        cars: s.cars,
        trains: s.trains,
        round_trip: s.round_trip.map(f64::to_bits),
        lap_m: s.lap_m().to_bits(),
        net: in_net.then(|| (n.line_ok(l as u32) as u64 | (fleet_kind(n, l) as u64) << 1, n.trains_of(l), n.line_tph[l].map(f32::to_bits))),
        weight: if !s.running || !in_net { 0.0 } else { n.slots().map(|k| n.line_tph[l][k] as f64 * slot_hours[k]).sum() },
    }
}

#[derive(Default)]
struct Ways {
    key: std::cell::OnceCell<u64>,
    grid: std::cell::OnceCell<Arc<crate::track::bus::busway::Busways>>,
}

impl Ways {
    fn key(&self, n: &Network) -> u64 {
        *self.key.get_or_init(|| n.busway_key())
    }
}

fn line_units(n: &Network, s: &LineSvc, l: usize, weight: f64, key: u64, ways: &Ways) -> LineK {
    let ok = l < n.line_count() && n.line_ok(l as u32);
    let bus = ok && n.is_bus(l as u32);
    let (edges, busway_m) = if bus {
        let usage = n.bus_busways(l as u32, || ways.grid.get_or_init(|| n.busways_for_key(ways.key(n))).clone());
        (usage.edges, usage.built_m)
    } else {
        let mut edges: Vec<u32> = if ok { n.line_path(l as u32).iter().map(|&p| crate::track::net::path_edge(p)).collect() } else { vec![] };
        edges.sort_unstable();
        edges.dedup();
        (edges, 0.0)
    };
    let mut stops = vec![];
    if weight > 0.0 && ok {
        stops = n.line_stops(l as u32).to_vec();
        if !s.is_bus() {
            for r in 0..2 {
                stops.extend((0..s.runs[r].stop_idx.len()).filter_map(|k| s.stop_node(r, k)));
            }
        }
        stops.sort_unstable();
        stops.dedup();
    }
    let road = if bus { n.bus_road_m(l as u32) } else { f64::NAN };
    let active = crate::track::capacity::line_active_rail(n, l, s);
    let mut used: Vec<u32> = if active { s.runs.iter().take(s.live_runs()).flat_map(|r| r.segs.iter().filter(|p| n.d_live(p.edge())).map(|&p| n.d_piece(p.edge()))).collect() } else { vec![] };
    used.sort_unstable();
    used.dedup();
    let mut moves = vec![];
    if active {
        for run in s.runs.iter().take(s.live_runs()) {
            for k in 1..run.nodes.len().saturating_sub(1) {
                let (p, q) = (run.segs[k - 1], run.segs[k]);
                // (no junction stands at a cut; as `move_conflicts`, a run on track taken away holds no move)
                if !n.d_inner_to(p) && n.d_live(p.edge()) && n.d_live(q.edge()) {
                    moves.push((run.nodes[k], n.d_path_entry(p), n.d_path_entry(q)));
                }
            }
        }
    }
    moves.sort_unstable();
    moves.dedup();
    LineK { ok, bus, edges, stops, road, busway_m, paid: crate::track::inactive::bus_paid(n, l as u32), used, moves, key }
}

/// T-5801: a line's platform spans per run (`[run 0, run 1]`), empty when not an active running rail line.
fn line_plat_spans(w: &TrackWorld, l: usize) -> [Vec<(f64, f64)>; 2] {
    let (n, svc) = (&w.net, &w.svc.lines);
    let Some(s) = svc.get(l) else { return [vec![], vec![]] };
    if !crate::track::capacity::line_active_rail(n, l, s) {
        return [vec![], vec![]];
    }
    let live = s.live_runs();
    std::array::from_fn(|r| if r < live { s.platform_spans(n, r, s.running) } else { vec![] })
}

/// T-4299: an edge's list flags as the clock worker's rows read them (`off_edges`, `hsr_edges`, `oneway_edges`,
/// `join_edges`, `edge_limits`, `edge_ramps`, `ordinary_tracks`): off, high speed, way, joins, limit, ramp, ordinary tracks;
/// a gone edge's all none
pub(super) fn edge_flags(n: &Network, e: u32) -> EdgeFlags {
    if !n.edge_ok(e) {
        return EdgeFlags::default();
    }
    let i = e as usize;
    [n.edge_off[i] as u32, n.edge_hsr(e) as u32, n.edge_way(e) as u32, n.edge_join_code(e), n.edge_limit[i] as u32, n.edge_ramp[i] as u32, n.edge_recs[i].ordinary_slots()]
}

pub(super) type EdgeFlags = [u32; 7];

/// T-4299: a node's list flags as the rows read them (`off_stations`, `named_stations`, `unbound_stations`,
/// `one_track_stations`, `one_platform_stations`, `station_fares`, `station_upgrades`): off, named, unbound, one track (0,
/// 1, 2: `station_one_code`), one platform, fare zone, upgrades, and the next track beside it left and right
/// (`Network::station_beside`, `beside_cm`); a gone node's `NO_FLAGS`
pub(super) fn node_flags(n: &Network, v: u32) -> NodeFlags {
    if !n.node_ok(v) {
        return NO_FLAGS;
    }
    let station = n.is_station(v);
    let [left, right] = if station { n.as_drawn(Shown::Station(v), |n| n.station_beside(v)) } else { [None; 2] }.map(beside_cm);
    [(n.platform_len(v) > 0 && n.station_off(v)) as u32, (station && n.station_named(v)) as u32, (station && !n.station_own(v).is_empty()) as u32, n.station_one_code(v) as u32, n.one_platform(v) as u32, if station { n.station_fare(v) } else { 0 }, if station { n.station_upgrades(v) as u32 } else { 0 }, left, right]
}

pub(super) type NodeFlags = [u32; 9];
/// An offset has a sign and 0 is a real one, so none is a number no offset has.
const NO_BESIDE: u32 = i32::MIN as u32;
const NO_FLAGS: NodeFlags = [0, 0, 0, 0, 0, 0, 0, NO_BESIDE, NO_BESIDE];

/// An offset beside a station as `node_flags` holds it, whole ground cm.
fn beside_cm(off: Option<f64>) -> u32 {
    off.map_or(NO_BESIDE, |o| (o * 100.0).round() as i32 as u32)
}

fn update_index(index: &mut HashMap<u32, Vec<u32>>, l: u32, changed: &[u32], now: &[u32]) {
    for &id in changed {
        if now.binary_search(&id).is_ok() {
            let v = index.entry(id).or_default();
            if let Err(k) = v.binary_search(&l) {
                v.insert(k, l);
            }
        } else if let Some(v) = index.get_mut(&id) {
            v.retain(|&x| x != l);
            if v.is_empty() {
                index.remove(&id);
            }
        }
    }
}

/// what is in one of two ascending lists and not the other, into `out`
fn symdiff<T: Ord + Copy>(a: &[T], b: &[T], out: &mut Vec<T>) {
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x == y => {
                i += 1;
                j += 1;
            }
            (Some(x), Some(y)) if x < y => {
                out.push(*x);
                i += 1;
            }
            (Some(_), Some(y)) => {
                out.push(*y);
                j += 1;
            }
            (Some(x), None) => {
                out.push(*x);
                i += 1;
            }
            (None, Some(y)) => {
                out.push(*y);
                j += 1;
            }
            (None, None) => break,
        }
    }
}

/// what line `l`'s share units are made from, as one number: they are worked out again only when it moves
fn units_key(n: &Network, s: &LineSvc, l: usize, weight: f64, ways: &Ways) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |x: u64| h = (h.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    let active = crate::track::capacity::line_active_rail(n, l, s);
    add(s.ok as u64 | (s.is_bus() as u64) << 1 | (s.one_way as u64) << 2 | ((weight > 0.0) as u64) << 4 | (active as u64) << 5);
    if l < n.line_count() {
        add(n.line_ok(l as u32) as u64);
        let path = n.line_path(l as u32);
        add(path.len() as u64);
        for &p in path {
            add(p.raw());
        }
        let stops = n.line_stops(l as u32);
        add(stops.len() as u64);
        for &x in stops {
            add(x as u64);
        }
        if let Some(r) = n.line_bus.get(l).and_then(|b| b.as_ref()) {
            add(r.points.len() as u64);
            for p in &r.points {
                add(p[0].to_bits());
                add(p[1].to_bits());
            }
            // A split changes the pieces under an unchanged route.
            if r.kinds.iter().any(|k| k & crate::track::bus::K_BUSWAY != 0) {
                add(ways.key(n));
            }
            for &k in &r.kinds {
                add(k as u64);
            }
        }
    }
    add(s.stops.len() as u64);
    for &x in &s.stops {
        add(x as u64);
    }
    for r in &s.runs {
        add(r.segs.len() as u64);
        for &x in &r.segs {
            add(x.raw() as u64);
        }
        add(r.nodes.len() as u64);
        for &x in &r.nodes {
            add(x as u64);
        }
        add(r.stop_idx.len() as u64);
        for &x in &r.stop_idx {
            add(x as u64);
        }
        for visit in &r.revisits {
            add(visit.row as u64);
            add(visit.idx as u64);
        }
        for &(k, v) in &r.away {
            add(k as u64);
            add(v as u64);
        }
    }
    h
}

/// line `li`'s rows of `profile_meta` but their first phase: per run and slot as many as its fullest slot has profiles,
/// each its phase count, trip seconds and path length, zeros where it has none; no rows for an absent line
fn meta_rows_of(w: &TrackWorld, li: usize) -> Vec<[f32; 3]> {
    let Some(l) = w.svc_geom(li as u32) else { return vec![] };
    let has = |r: usize, k: usize| if w.net.slot_worked(k) { 1 + l.runs[r].vars[k].len() } else { 0 };
    let width = (0..2 * SLOTS).map(|x| has(x / SLOTS, x % SLOTS)).max().unwrap_or(0);
    let mut out = Vec::with_capacity(2 * SLOTS * width);
    for r in 0..2 {
        for k in 0..SLOTS {
            for v in 0..width {
                out.push(if v < has(r, k) {
                    [l.drawn_phases(r, l.prof_of(r, k, v as u8)).len() as f32, l.trip_len_var(&w.net, li as u32, r, k, v as u8) as f32, l.runs[r].len as f32]
                } else {
                    [0.0; 3]
                });
            }
        }
    }
    out
}

pub(super) enum ModelChange<'a> {
    Edit(&'a crate::track::world::Dirty, bool),
    Extras,
    Refused,
}

impl TrackApi {
    pub(super) fn with_trial_reader<T>(&mut self, run: impl FnOnce(&mut TrackWorld, Option<&mut dyn crate::track::world::CostReader>) -> T) -> T {
        // Temporary edits have no Dirty records to refresh the reader from.
        if self.w.has_sketch() || self.dry.is_some() {
            run(&mut self.w, None)
        } else {
            run(&mut self.w, Some(&mut PriceReader::new(&mut self.kept, &mut self.touched)))
        }
    }

    pub(super) fn priced_trial<T>(&mut self, op: Op, inspect: impl FnOnce(&TrackWorld) -> T) -> Result<(EditResult, T), Vec<Issue>> {
        self.with_trial_reader(|w, reader| w.trial_light(op, reader, inspect))
    }

    pub(super) fn trial(&mut self, op: Op) -> Result<EditResult, Vec<Issue>> {
        self.priced_trial(op, |_| ()).map(|(r, ())| r)
    }

    #[cfg(test)]
    pub(crate) fn reset_kept(&mut self) {
        self.kept.everything();
    }

    // Passages and buildings can change the available stand-ins without touching a track record.
    pub(super) fn note_model_change(&mut self, change: ModelChange<'_>) {
        self.w.stop_memo = Default::default();
        self.w.net.hover.forget();
        if !matches!(change, ModelChange::Refused) && matches!(self.crossover_offer, Some(crossovers::OfferState::Detour { .. })) {
            self.clear_crossover_offer();
        }
        match change {
            ModelChange::Edit(d, kept_fresh) => {
                if !d.edges.is_empty() || !d.nodes.is_empty() {
                    self.w.order_table = None;
                }
                self.note_dirty_with(d, kept_fresh);
            }
            ModelChange::Extras => self.kept.extras = true,
            ModelChange::Refused => {}
        }
    }
}

pub(super) struct PriceReader<'a> {
    kept: &'a mut Kept,
    touched: &'a mut super::touched::Touched,
    before: ([Fx; 2], (f64, f64)),
}

impl<'a> PriceReader<'a> {
    pub(super) fn new(kept: &'a mut Kept, touched: &'a mut super::touched::Touched) -> Self {
        Self { kept, touched, before: ([Fx::default(); 2], (0.0, 0.0)) }
    }
}

impl crate::track::world::CostReader for PriceReader<'_> {
    fn node_parts(&self, n: usize) -> ([f64; 3], [f64; 3]) {
        self.kept.n[n].parts
    }

    fn before(&mut self, w: &mut TrackWorld) {
        self.kept.sync(self.touched, w, false);
        self.before = self.kept.exact_costs(w);
    }

    fn after(&mut self, w: &mut TrackWorld, dirty: &crate::track::world::Dirty) -> (f64, f64, f64, f64, f64) {
        self.kept.note(dirty);
        self.kept.sync(self.touched, w, false);
        let (afx, ao) = self.kept.exact_costs(w);
        let (bfx, bo) = self.before;
        // Subtract in the exact i128 sums so a huge network cannot round a small edit's price.
        let built_rise = Fx(afx[1].0 - bfx[1].0).get() + (ao.1 - bo.1);
        (bfx[0].get() + bo.0, bfx[1].get() + bo.1, afx[0].get() + ao.0, afx[1].get() + ao.1, built_rise)
    }

    fn rollback(&mut self, dirty: &crate::track::world::Dirty) {
        self.kept.note(dirty);
    }
}

impl Kept {
    /// What an applied edit touched.
    pub(super) fn note(&mut self, d: &crate::track::world::Dirty) {
        self.note_records(&d.edges, &d.nodes);
    }

    pub(super) fn note_records(&mut self, edges: &[u32], nodes: &[u32]) {
        if self.all {
            return;
        }
        if self.edges.len() + self.nodes.len() > 1 << 18 {
            self.everything();
            return;
        }
        self.edges.extend_from_slice(edges);
        self.nodes.extend_from_slice(nodes);
    }

    pub(super) fn everything(&mut self) {
        self.edges.clear();
        self.nodes.clear();
        self.spreads = Arc::default();
        self.held.clear();
        self.all = true;
    }

    /// what the state's full read found moved that nothing named, since the last call
    pub(super) fn take_unnamed(&mut self) -> Option<String> {
        self.unnamed.take()
    }

    /// Drain re-priced edges to both `touched` and `self`, take noted service lines, and refresh.
    pub(super) fn sync(&mut self, touched: &mut super::touched::Touched, w: &mut TrackWorld, full: bool) {
        super::touched::drain_priced_into(&mut w.net, touched, self);
        let noted = w.svc.take_kept();
        self.refresh(w, noted, full);
    }

    /// Bring every part up to the model: `noted` the lines the service noted (None: every one), `priced` the edges
    /// re-priced outside an edit.
    /// `full`: also every line's money numbers and the passages and buildings compared (a pass over the lines), a net for
    /// a change nothing named; the state's first read (`take_changed_lines`) asks it, every other read takes the named
    /// changes alone, so a change it catches is recorded as a namer missing (`unnamed`).
    pub(super) fn refresh(&mut self, w: &TrackWorld, noted: Option<Vec<u32>>, full: bool) {
        let n = &w.net;
        if noted.is_none() || n.mask_epoch() != self.mask {
            self.all = true;
        }
        if self.all {
            let hours = std::mem::take(&mut self.hours);
            *self = Kept { all: false, mask: n.mask_epoch(), gen: self.gen + 1, complex_epoch: self.complex_epoch + 1, ..Kept::default() };
            self.whole(w, hours);
            return;
        }
        let mut edges = std::mem::take(&mut self.edges);
        let mut nodes = std::mem::take(&mut self.nodes);
        let mut noted = noted.unwrap_or_default();
        noted.extend((0..n.line_count() as u32).filter(|&l| n.line_ok(l) != self.l.get(l as usize).is_some_and(|k| k.ok)));
        noted.sort_unstable();
        noted.dedup();
        let extras = std::mem::take(&mut self.extras);
        let joins = n.links != self.links || n.apart != self.apart;
        if edges.is_empty() && nodes.is_empty() && noted.is_empty() && !extras && !joins {
            if !full {
                return;
            }
            self.unnamed = if let Some(what) = self.money_moved(w) { Some(what) } else if self.extras_moved(n) { Some("the passages or buildings".into()) } else { return };
        }
        self.gen += 1;
        edges.sort_unstable();
        edges.dedup();
        if self.e.len() < n.edge_alive.len() {
            self.e.resize(n.edge_alive.len(), EdgeK::default());
        }
        if self.n.len() < n.node_alive.len() {
            self.n.resize(n.node_alive.len(), NodeK::default());
        }
        // an anchor station reads every piece its platform could reach
        nodes.extend(n.anchors_touching(&edges));
        // the edges' parts, their ends before and after named
        let mut old_boxes = vec![];
        for &e in &edges {
            let (i, now) = (e as usize, edge_now(n, e as usize));
            let Some(was) = self.e.get(i).copied() else { continue };
            if was.bbox != now.bbox {
                old_boxes.extend(was.bbox);
            }
            for k in [was.ends, now.ends].into_iter().flatten() {
                nodes.extend(k);
                // a passing loop station is priced by what lies beyond its piece's ends (`loops::on_loop`): the stations
                // on the pieces beside this one, and at their far ends, read it too
                beside_nodes(n, &k, &[], &mut nodes);
            }
            if now == was {
                continue;
            }
            self.track -= was.up;
            self.km -= was.km;
            self.cost[0] -= was.cost[0];
            self.cost[1] -= was.cost[1];
            self.track += now.up;
            self.km += now.km;
            self.cost[0] += now.cost[0];
            self.cost[1] += now.cost[1];
            self.e[i] = now;
        }
        // the nodes whose list flags may move: a station's say what track lies beside it, which no price reads
        let mut flagged = vec![];
        if !edges.is_empty() || !nodes.is_empty() {
            let mates: Vec<u32> = nodes.iter().filter_map(|&v| n.station_of(v)).flat_map(|s| n.station_nodes(s).iter().copied()).collect();
            nodes.extend(mates);
            nodes.sort_unstable();
            nodes.dedup();
            let mut pieces: BTreeSet<_> = edges.iter().copied().collect();
            for &v in &nodes {
                pieces.extend(self.n.get(v as usize).and_then(|k| k.piece));
                if n.node_ok(v) {
                    pieces.extend(n.node_ports[v as usize].ends().iter().map(|c| c >> 1));
                    pieces.extend(n.anchor_of(v).map(|a| a.0));
                    pieces.extend(n.platform_cover(v).into_iter().map(|c| c.piece));
                }
            }
            let (readers, stations) = n.spread_readers(pieces, old_boxes, &nodes, &self.spreads, &self.held,
                |e| self.e.get(e as usize).and_then(|k| k.bbox),
                |v| self.n.get(v as usize).and_then(|k| k.owner));
            nodes.extend(readers);
            flagged = stations;
            self.spreads = n.spread_all();
        }
        // (the same for a station placed, removed or changed with no edge edited: those beside the node it stood on)
        for v in nodes.clone() {
            let was = self.n.get(v as usize).and_then(|k| k.piece);
            beside_nodes(n, &[v], &[was, n.anchor_of(v).map(|a| a.0)].into_iter().flatten().collect::<Vec<_>>(), &mut nodes);
        }
        nodes.sort_unstable();
        nodes.dedup();
        #[cfg(test)]
        crate::track::scans::count("kept.nodes", nodes.len());
        let mut named_nodes = vec![];
        for &v in &nodes {
            let i = v as usize;
            let Some(was) = self.n.get(i).copied() else { continue };
            let now = node_now(n, i, &mut self.held);
            if now == was {
                continue;
            }
            self.add_node(&was, -1);
            self.add_node(&now, 1);
            self.n[i] = now;
            named_nodes.push(v);
        }
        flagged.extend(&nodes);
        flagged.sort_unstable();
        flagged.dedup();
        self.flags_named(n, &edges, &flagged);
        // the lines whose money moved join the noted ones; the share units of those whose edges or stops moved, before and
        // after, are worked out again
        let (mut unit_edges, mut unit_nodes) = (edges, named_nodes);
        self.lines_moved(w, &mut noted);
        if !noted.is_empty() {
            self.fleet = cars_needed(w);
        }
        let first = unit_edges.len();
        self.lines_noted(w, &noted, &mut unit_edges, &mut unit_nodes);
        self.platforms_noted(w, &noted, &nodes);
        self.meta_noted(w, &noted);
        let mut at = std::mem::take(&mut self.pairs_dirty);
        at.extend(&nodes);
        at.sort_unstable();
        at.dedup();
        self.pairs_at(n, &at);
        // (a station's upgrade upkeep moves with its own record, or a passage's or building's part: `extras`; a station
        // named may join or leave a building)
        // At a junction the platform follows the edge used by the most lines.
        for &e in &unit_edges[first..] {
            if let Some(ends) = self.e.get(e as usize).and_then(|e| e.ends) {
                nodes.extend(ends.into_iter().filter(|&v| n.port_count(v) > 2));
            }
        }
        let mut named = nodes;
        let k = named.len();
        let buildings = self.extras(w, &mut named);
        self.groups_named(n, Some(&named[..k]), joins || buildings);
        unit_nodes.extend(&named[k..]);
        if !self.hours.is_empty() {
            self.shares_named(w, &noted, unit_edges, unit_nodes);
        }
        self.weighed.clear();
    }

    fn groups_named(&mut self, n: &Network, named: Option<&[u32]>, joins: bool) {
        let only = named.map(|ids| ids.iter().copied().filter(|&v| n.is_station(v) || self.groups.contains_key(&v)).collect::<BTreeSet<_>>());
        let stations: Vec<_> = if let Some(ids) = &only {
            if ids.is_empty() && !joins { return; }
            let mut stations: BTreeSet<_> = self.groups.keys().copied().collect();
            for &v in ids {
                if n.is_station(v) { stations.insert(v); } else { stations.remove(&v); }
            }
            stations.into_iter().collect()
        } else {
            (0..n.node_count() as u32).filter(|&v| n.is_station(v)).collect()
        };
        if only.as_ref().is_none_or(|ids| !ids.is_empty()) {
            self.near.retain(|pair| only.as_ref().is_some_and(|ids| pair.iter().all(|v| !ids.contains(v))));
            self.near.extend(n.near_pairs(&stations, only.as_ref()));
        }
        self.links.clone_from(&n.links);
        self.apart.clone_from(&n.apart);
        let cx = n.grouped(&stations, &self.near, Some(&self.members));
        let dots = n.grouped(&stations, &self.near, None);
        let next: BTreeMap<_, _> = stations.into_iter().zip(cx).zip(dots).map(|((v, c), d)| (v, [c, d])).collect();
        if next == self.groups { return; }
        self.complex_epoch += 1;
        // A remaining member may keep its number but lose the station that supplied its name.
        if !self.flags_all {
            let mut moved = BTreeSet::new();
            for (from, to) in [(&self.groups, &next), (&next, &self.groups)] {
                for (v, group) in from {
                    if to.get(v) != Some(group) {
                        moved.extend(group.iter().copied().enumerate());
                    }
                }
            }
            for (v, group) in self.groups.iter().chain(&next) {
                if group.iter().copied().enumerate().any(|key| moved.contains(&key)) { self.flag_nodes.push(*v); }
            }
        }
        self.groups = next;
    }

    pub(super) fn peek_flag_nodes(&self) -> Vec<u32> {
        if self.flags_all { vec![u32::MAX] } else { self.flag_nodes.clone() }
    }

    /// The parts of `w` worked out from nothing (`TrackApi::kept_check`'s twin).
    pub(super) fn from_whole(w: &TrackWorld, hours: Vec<f64>) -> Kept {
        let mut k = Kept { all: false, mask: w.net.mask_epoch(), ..Kept::default() };
        k.whole(w, hours);
        k
    }

    /// Every part worked out from nothing (`refresh` after a load, `from_whole`).
    pub(super) fn whole(&mut self, w: &TrackWorld, hours: Vec<f64>) {
        let n = &w.net;
        self.hours = hours;
        self.e = (0..n.edge_alive.len()).map(|e| edge_now(n, e)).collect();
        self.spreads = n.spread_all();
        self.n = (0..n.node_alive.len()).map(|i| node_now(n, i, &mut self.held)).collect();
        for k in self.e.clone() {
            self.track += k.up;
            self.km += k.km;
            self.cost[0] += k.cost[0];
            self.cost[1] += k.cost[1];
        }
        for k in self.n.clone() {
            self.add_node(&k, 1);
        }
        self.lines_moved(w, &mut vec![]);
        self.fleet = cars_needed(w);
        self.weighed.clear();
        self.lines_all(w);
        self.meta_all(w);
        self.ef = (0..n.edge_alive.len() as u32).map(|e| edge_flags(n, e)).collect();
        self.nf = (0..n.node_alive.len() as u32).map(|v| node_flags(n, v)).collect();
        self.flags_all = true;
        let mut all: Vec<u32> = (0..self.n.len() as u32).collect();
        self.extras(w, &mut all);
        self.groups_named(n, None, true);
        if !self.hours.is_empty() {
            self.units_all(w);
        }
    }

    /// every line's share units and the stations' stopping lines from nothing
    fn lines_all(&mut self, w: &TrackWorld) {
        let (n, ways, none) = (&w.net, Ways::default(), LineSvc::default());
        self.l = (0..n.line_count()).map(|l| {
            let (s, weight) = (w.svc.lines.get(l).unwrap_or(&none), self.weight(l as u32));
            line_units(n, s, l, weight, units_key(n, s, l, weight, &ways), &ways)
        }).collect();
        self.bus_at.clear();
        self.stop_at.clear();
        self.in_use = vec![0; w.net.edge_alive.len()];
        for (l, k) in self.l.iter().enumerate() {
            if k.bus {
                for &e in &k.edges {
                    self.bus_at.entry(e).or_default().push(l as u32);
                }
            }
            for &s in &k.stops {
                self.stop_at.entry(s).or_default().push(l as u32);
            }
            for &e in &k.used {
                if let Some(c) = self.in_use.get_mut(e as usize) {
                    *c += 1;
                }
            }
        }
        self.node_moves.clear();
        for k in &self.l {
            for &(v, p, q) in &k.moves {
                *self.node_moves.entry(v).or_default().entry((p, q)).or_default() += 1;
            }
        }
        self.pairs.clear();
        let nodes: Vec<u32> = self.node_moves.keys().copied().collect();
        self.pairs_at(&w.net, &nodes);
        self.plat_spans = (0..w.svc.lines.len()).map(|l| line_plat_spans(w, l)).collect();
    }

    /// T-5801: recompute kept platform spans for lines in `noted` and rail lines touching any dirty node.
    fn platforms_noted(&mut self, w: &TrackWorld, noted: &[u32], nodes: &[u32]) {
        let n = &w.net;
        let nl = w.svc.lines.len();
        let old = self.plat_spans.len();
        self.plat_spans.resize_with(nl, || [vec![], vec![]]);
        let mut dirty: Vec<u32> = noted.iter().copied().filter(|&l| (l as usize) < nl).collect();
        for l in old..nl {
            dirty.push(l as u32);
        }
        for &v in nodes {
            if n.node_ok(v) {
                for &c in n.node_ports[v as usize].ends() {
                    dirty.extend(n.lines_on_edge(c >> 1).iter().copied().filter(|&l| (l as usize) < nl));
                }
                if let Some((e, _)) = n.anchor_of(v) {
                    dirty.extend(n.lines_on_edge(e).iter().copied().filter(|&l| (l as usize) < nl));
                }
            }
            if let Some(e) = self.n.get(v as usize).and_then(|k| k.piece) {
                dirty.extend(n.lines_on_edge(e).iter().copied().filter(|&l| (l as usize) < nl));
            }
            if let Some(ls) = self.stop_at.get(&v) {
                dirty.extend(ls.iter().copied().filter(|&l| (l as usize) < nl));
            }
        }
        dirty.sort_unstable();
        dirty.dedup();
        for l in dirty {
            self.plat_spans[l as usize] = line_plat_spans(w, l as usize);
        }
    }

    /// the crossing pairs at `nodes` from the moves through them (`capacity::move_conflicts`, node by node)
    fn pairs_at(&mut self, n: &Network, nodes: &[u32]) {
        for &v in nodes {
            let was_busy = self.pairs.contains_key(&v);
            self.pairs.remove(&v);
            let Some(m) = self.node_moves.get(&v) else {
                if was_busy {
                    self.flag_nodes.push(v);
                }
                continue;
            };
            if !n.node_ok(v) || n.port_count(v) < 3 || n.node_flying[v as usize] {
                if was_busy {
                    self.flag_nodes.push(v);
                }
                continue;
            }
            // as `move_conflicts`: each move on its tracks' whole entries, in the order of the app's entries
            let mut moves: Vec<(MoveEnds, PathEntry, PathEntry)> = m.keys().filter(|&&(p, q)| !n.turns_back(p, q)).filter_map(|&(p, q)| {
                let (p, q) = (with_part(p, 0), with_part(q, 0));
                Some((n.path_move(v, p, q)?, p, q))
            }).collect();
            moves.sort_by_key(|m| (app_entry(m.1), app_entry(m.2), m.1, m.2));
            moves.dedup_by(|a, b| (a.1, a.2) == (b.1, b.2));
            let mut out = vec![];
            for a in 0..moves.len() {
                for b in a + 1..moves.len() {
                    let (x, y) = (&moves[a], &moves[b]);
                    if n.moves_cross(v, x.0, y.0) {
                        out.push([v, app_entry(x.1), app_entry(x.2), app_entry(y.1), app_entry(y.2)]);
                    }
                }
            }
            if !out.is_empty() {
                self.pairs.insert(v, out);
            }
            if self.pairs.contains_key(&v) != was_busy {
                self.flag_nodes.push(v);
            }
        }
    }

    /// The list flags of the edges and nodes named, the edges at the nodes named (a join counts by the track beyond an
    /// end, a one-platform station by its tracks); those that moved go in the flags' log.
    fn flags_named(&mut self, n: &Network, edges: &[u32], nodes: &[u32]) {
        if self.ef.len() < n.edge_alive.len() {
            self.ef.resize(n.edge_alive.len(), EdgeFlags::default());
        }
        if self.nf.len() < n.node_alive.len() {
            self.nf.resize(n.node_alive.len(), NO_FLAGS);
        }
        let mut es: Vec<u32> = edges.to_vec();
        for &v in nodes {
            if n.node_ok(v) {
                es.extend(n.node_ports[v as usize].ends().iter().map(|&c| c >> 1));
            }
        }
        es.sort_unstable();
        es.dedup();
        for &e in &es {
            let Some(was) = self.ef.get(e as usize).copied() else { continue };
            let now = edge_flags(n, e);
            if now != was {
                self.ef[e as usize] = now;
                self.flag_edges.push(e);
            }
        }
        for &v in nodes {
            let Some(was) = self.nf.get(v as usize).copied() else { continue };
            let now = node_flags(n, v);
            if now != was {
                self.nf[v as usize] = now;
                self.flag_nodes.push(v);
            }
        }
    }

    /// The records whose list flags or upgrade upkeep moved since the last call: `[edge count, edges..., nodes...]`
    /// ascending, or `[u32::MAX]` for every one.
    pub(super) fn take_flags(&mut self) -> Vec<u32> {
        let (mut e, mut v) = (std::mem::take(&mut self.flag_edges), std::mem::take(&mut self.flag_nodes));
        if std::mem::take(&mut self.flags_all) {
            return vec![u32::MAX];
        }
        e.sort_unstable();
        e.dedup();
        v.sort_unstable();
        v.dedup();
        let mut out = vec![e.len() as u32];
        out.extend(e);
        out.extend(v);
        out
    }

    /// the list flags and upgrade upkeep that differ from `whole`'s (worked out from nothing): "" for none
    pub(super) fn flags_differ(&self, whole: &Kept) -> String {
        let ne = self.ef.len().max(whole.ef.len());
        let e: Vec<usize> = (0..ne).filter(|&i| self.ef.get(i).copied().unwrap_or_default() != whole.ef.get(i).copied().unwrap_or_default()).take(6).collect();
        let nn = self.nf.len().max(whole.nf.len());
        let v: Vec<usize> = (0..nn).filter(|&i| self.nf.get(i).copied().unwrap_or(NO_FLAGS) != whole.nf.get(i).copied().unwrap_or(NO_FLAGS) || self.up_of(i as u32).to_bits() != whole.up_of(i as u32).to_bits()).take(6).collect();
        if e.is_empty() && v.is_empty() { String::new() } else { format!("list flags of edges {e:?} and nodes {v:?}") }
    }

    /// One kept edge-flag column in the format emitted by the WASM list getters (`[id, ...]` or `[id, val, ...]`).
    pub(super) fn edge_flag_list(&self, col: usize, paired: bool) -> Vec<u32> {
        let mut out = vec![];
        for (i, f) in self.ef.iter().enumerate() {
            if f[col] != 0 {
                out.push(i as u32);
                if paired {
                    out.push(f[col]);
                }
            }
        }
        out
    }

    /// One kept node-flag column in the format emitted by the WASM list getters (`[id, ...]` or `[id, val, ...]`).
    pub(super) fn node_flag_list(&self, col: usize, paired: bool) -> Vec<u32> {
        let mut out = vec![];
        for (i, f) in self.nf.iter().enumerate() {
            if f[col] != 0 {
                out.push(i as u32);
                if paired {
                    out.push(f[col]);
                }
            }
        }
        out
    }

    /// A node's list flags as kept, less the tracks beside it, and those (ground m, NaN for none).
    pub(super) fn node_flags_kept(&self, v: u32) -> ([u32; 7], [f64; 2]) {
        let [a, b, c, d, e, f, g, left, right] = self.nf.get(v as usize).copied().unwrap_or(NO_FLAGS);
        ([a, b, c, d, e, f, g], [left, right].map(|x| if x == NO_BESIDE { f64::NAN } else { f64::from(x as i32) / 100.0 }))
    }

    /// Per station with track beside it: node, the next track's offset left and right (m, NaN for none).
    pub(super) fn besides(&self) -> Vec<f64> {
        (0..self.nf.len() as u32).map(|v| (v, self.node_flags_kept(v).1)).filter(|(_, b)| b.iter().any(|x| !x.is_nan())).flat_map(|(v, [l, r])| [f64::from(v), l, r]).collect()
    }

    /// a node's upgrade upkeep a game day as kept (`upgrade_upkeep`'s figure, 0 for none)
    pub(super) fn up_of(&self, v: u32) -> f64 {
        self.up_of.get(v as usize).copied().unwrap_or(0.0)
    }

    fn add_node(&mut self, k: &NodeK, sign: i64) {
        let add = |t: &mut Fx, v: Fx| if sign > 0 { *t += v } else { *t -= v };
        add(&mut self.stations, k.station);
        add(&mut self.cost[0], k.cost[0]);
        add(&mut self.cost[1], k.cost[1]);
        self.count += sign * (k.kind == 1) as i64;
        self.port_count += sign * (k.kind == 2) as i64;
    }

    /// which line's money numbers moved since they were last worked out, if any (a pass over the lines)
    fn money_moved(&self, w: &TrackWorld) -> Option<String> {
        if w.svc.lines.len() != self.money.len() {
            return Some(format!("line count ({}->{})", self.money.len(), w.svc.lines.len()));
        }
        let sh = self.slot_hours(&w.net);
        for l in 0..w.svc.lines.len() {
            let now = line_money(w, &sh, l);
            if now != self.money[l] {
                return Some(format!("line {l}'s money ({:?} -> {now:?})", self.money[l]));
            }
        }
        None
    }

    fn slot_hours(&self, n: &Network) -> [f64; SLOTS] {
        let mut sh = [0.0; SLOTS];
        for (p, &s) in n.period_slot().iter().enumerate() {
            sh[s] += self.hours.get(p).copied().unwrap_or(0.0);
        }
        sh
    }

    /// Every line's money worked out again (a pass over the lines: each one's few numbers) and the lines whose money
    /// numbers moved added to `moved`.
    fn lines_moved(&mut self, w: &TrackWorld, moved: &mut Vec<u32>) {
        let sh = self.slot_hours(&w.net);
        let nl = w.svc.lines.len();
        let now: Vec<LineMoney> = (0..nl).map(|l| line_money(w, &sh, l)).collect();
        for l in 0..nl.max(self.money.len()) {
            if now.get(l) != self.money.get(l) {
                moved.push(l as u32);
            }
            if now.get(l).map(|m| m.weight.to_bits()) != self.money.get(l).map(|m| m.weight.to_bits()) {
                self.weighed.push(l as u32);
            }
        }
        moved.sort_unstable();
        moved.dedup();
        self.money = now;
    }

    fn meta_all(&mut self, w: &TrackWorld) {
        self.meta_rows = (0..w.svc.lines.len()).map(|l| meta_rows_of(w, l)).collect();
        self.meta_slots = w.net.slots().collect();
        self.meta_from = Some(0);
    }

    /// the noted lines' rows of `profile_meta`; every line's when the slots worked out changed
    fn meta_noted(&mut self, w: &TrackWorld, noted: &[u32]) {
        if w.svc.lines.len() != self.meta_rows.len() || !w.net.slots().eq(self.meta_slots.iter().copied()) {
            return self.meta_all(w);
        }
        for &l in noted {
            let l = l as usize;
            if l >= self.meta_rows.len() {
                continue;
            }
            let now = meta_rows_of(w, l);
            if now != self.meta_rows[l] {
                self.meta_rows[l] = now;
                self.meta_from = Some(self.meta_from.map_or(l, |f| f.min(l)));
            }
        }
    }

    /// `profile_meta`: the rows laid out again from the first line whose rows moved (each line's rows and each row's
    /// first phase follow every one before), then a copy
    pub(super) fn meta(&mut self) -> Vec<f32> {
        if let Some(from) = self.meta_from.take() {
            let lines = self.meta_rows.len();
            let mut at = lines + 1 + self.meta_rows[..from].iter().map(Vec::len).sum::<usize>();
            let mut first: usize = self.meta_rows[..from].iter().flatten().map(|r| r[0] as usize).sum();
            self.meta.resize(at * 4, 0.0);
            self.meta[lines * 4..][..4].fill(0.0);
            for (l, rows) in self.meta_rows.iter().enumerate().skip(from) {
                self.meta[l * 4..][..4].copy_from_slice(&[at as f32, (rows.len() / (2 * SLOTS)) as f32, lines as f32, 0.0]);
                for r in rows {
                    self.meta.extend([first as f32, r[0], r[1], r[2]]);
                    first += r[0] as usize;
                }
                at += rows.len();
            }
        }
        self.meta.clone()
    }

    /// the share units of the noted lines: their edges and stops before and after go in `edges` and `nodes`
    fn lines_noted(&mut self, w: &TrackWorld, noted: &[u32], edges: &mut Vec<u32>, nodes: &mut Vec<u32>) {
        let n = &w.net;
        if self.l.len() < n.line_count() {
            self.l.resize(n.line_count(), LineK::default());
        }
        if self.in_use.len() < w.net.edge_alive.len() {
            self.in_use.resize(w.net.edge_alive.len(), 0);
        }
        let (ways, none) = (Ways::default(), LineSvc::default());
        for &l in noted {
            let i = l as usize;
            if i >= self.l.len() {
                continue;
            }
            let weight = self.money.get(i).map_or(0.0, |m| m.weight);
            // (what the units are made from as one number first: a noted line whose path, stops and runs stand is passed by)
            let s = w.svc.lines.get(i).unwrap_or(&none);
            let key = (i < n.line_count()).then(|| units_key(n, s, i, weight, &ways));
            if key == Some(self.l[i].key) && self.l[i].key != 0 {
                continue;
            }
            let now = key.map(|k| line_units(n, s, i, weight, k, &ways)).unwrap_or_default();
            if now == self.l[i] {
                continue;
            }
            let was = std::mem::replace(&mut self.l[i], now);
            let now = &self.l[i];
            // only what came or went moves anything: an edge or stop kept is shared as before (the line's weight the same)
            let mut used = vec![];
            symdiff(&was.used, &now.used, &mut used);
            for &e in &used {
                let c = &mut self.in_use[e as usize];
                if now.used.binary_search(&e).is_ok() { *c += 1 } else { *c = c.saturating_sub(1) }
            }
            let mut moves = vec![];
            symdiff(&was.moves, &now.moves, &mut moves);
            for &(v, p, q) in &moves {
                let m = self.node_moves.entry(v).or_default();
                if now.moves.binary_search(&(v, p, q)).is_ok() {
                    *m.entry((p, q)).or_default() += 1;
                } else if let Some(c) = m.get_mut(&(p, q)) {
                    *c -= 1;
                    if *c == 0 {
                        m.remove(&(p, q));
                    }
                }
                if m.is_empty() {
                    self.node_moves.remove(&v);
                }
                self.pairs_dirty.push(v);
            }
            let start = edges.len();
            symdiff(&was.edges, &now.edges, edges);
            if was.bus || now.bus {
                update_index(&mut self.bus_at, l, &edges[start..], if now.bus { &now.edges } else { &[] });
            }
            edges.extend(&used);
            let start = nodes.len();
            symdiff(&was.stops, &now.stops, nodes);
            update_index(&mut self.stop_at, l, &nodes[start..], &now.stops);
            if was.road.to_bits() != now.road.to_bits() || was.busway_m != now.busway_m {
                self.weighed.push(l);
            }
        }
    }

    /// what the passages and the station buildings were as last read, as one number
    fn extras_key(n: &Network) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        n.links.hash(&mut h);
        for b in n.buildings.iter() {
            match b {
                Some(b) => {
                    1u8.hash(&mut h);
                    for c in &b.corners {
                        c[0].to_bits().hash(&mut h);
                        c[1].to_bits().hash(&mut h);
                    }
                }
                None => 0u8.hash(&mut h),
            }
        }
        h.finish()
    }

    fn extras_moved(&self, n: &Network) -> bool {
        Self::extras_key(n) != self.extra_key
    }

    /// Each station's upgrade upkeep (`upgrade_upkeep_by_node`) where its own upgrades, a passage's half or a building's
    /// share moved; those whose figure moved go in `nodes` (their share units). The passages and buildings are read whole
    /// (a building's members are a pass over the stations) while there are any and something was named.
    fn extras(&mut self, w: &TrackWorld, nodes: &mut Vec<u32>) -> bool {
        let n = &w.net;
        if self.up_of.len() < self.n.len() {
            self.up_of.resize(self.n.len(), 0.0);
        }
        let mut parts: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        let mut empty = 0.0;
        for ([a, b], price) in n.passages() {
            if n.station_built(a) && n.station_built(b) {
                parts.entry(a).or_default().push(price / 2.0);
                parts.entry(b).or_default().push(price / 2.0);
            }
        }
        // the buildings' members: all of them when the buildings changed, else those a station named can join or leave
        let key = Self::extras_key(n);
        let changed = key != self.extra_key || self.members.len() != n.buildings.len();
        if changed {
            self.members = n.buildings.iter().map(|b| b.as_ref().map_or(vec![], |b| crate::track::building::members(n, &b.corners))).collect();
        } else {
            for (k, b) in n.buildings.iter().enumerate() {
                let Some(b) = b else { continue };
                if nodes.iter().any(|&v| self.members[k].binary_search(&v).is_ok() || crate::track::building::member(n, &b.corners, v)) {
                    self.members[k] = crate::track::building::members(n, &b.corners);
                }
            }
        }
        for (k, b) in n.buildings.iter().enumerate() {
            let Some(b) = b else { continue };
            let price = crate::track::upgrades::building_price(crate::track::building::area_m2(n, &b.corners));
            let on: Vec<u32> = self.members[k].iter().copied().filter(|&m| n.station_built(m)).collect();
            if on.is_empty() && !b.corners.first().is_some_and(|c| crate::track::inactive::inactive_at(c[0], c[1])) {
                empty += price;
            }
            for &m in &on {
                parts.entry(m).or_default().push(price / on.len() as f64);
            }
        }
        self.empty = Fx::of(crate::track::upgrades::upkeep(empty));
        self.extra_key = key;
        let mut check: Vec<u32> = std::mem::take(&mut self.extra);
        check.extend(parts.keys());
        check.extend(nodes.iter());
        check.sort_unstable();
        check.dedup();
        for v in check {
            let i = v as usize;
            if i >= self.n.len() {
                continue;
            }
            let mut x = self.n[i].parts.0[1];
            for p in parts.get(&v).map_or(&[][..], |p| &p[..]) {
                x += p;
            }
            let u = crate::track::upgrades::upkeep(x);
            if u.to_bits() != self.up_of[i].to_bits() {
                self.up_of[i] = u;
                nodes.push(v);
                self.flag_nodes.push(v);
            }
            if u > 0.0 { self.up.insert(v, u); } else { self.up.remove(&v); }
        }
        self.extra = parts.into_keys().collect();
        changed
    }

    // ---- the shares (`line_upkeep_periods`)

    fn weight(&self, l: u32) -> f64 {
        self.money.get(l as usize).map_or(0.0, |m| m.weight)
    }

    fn edge_unit(&self, w: &TrackWorld, e: usize) -> Vec<(u32, Fx)> {
        let n = &w.net;
        if e >= n.edge_alive.len() {
            return vec![];
        }
        let mut parts = vec![];
        super::money::edge_shares(n, e, &self.bus_at, |l| self.weight(l), |l, part| parts.push((l, Fx::of(part))));
        parts
    }

    fn node_unit(&self, w: &TrackWorld, i: usize) -> Vec<(u32, Fx)> {
        let n = &w.net;
        let Some(k) = self.n.get(i) else { return vec![] };
        let up = self.up_of.get(i).copied().unwrap_or(0.0);
        let u = up + match k.kind {
            1 => station_upkeep(n, i),
            2 => port_upkeep(),
            _ => return vec![],
        };
        match self.stop_at.get(&(i as u32)) {
            Some(lines) => {
                let total: f64 = lines.iter().map(|&l| self.weight(l)).sum();
                lines.iter().map(|&l| (l, Fx::of(u * self.weight(l) / total))).collect()
            }
            None => vec![(REST, Fx::of(u))],
        }
    }

    fn bus_unit(&self, w: &TrackWorld, l: usize) -> Vec<(u32, Fx)> {
        let Some(k) = self.l.get(l) else { return vec![] };
        let Some(u) = bus_upkeep_with(&w.net, l as u32, k.road, k.busway_m, k.paid, &self.lanes) else { return vec![] };
        if self.weight(l as u32) > 0.0 { vec![(l as u32, Fx::of(u))] } else { vec![(REST, Fx::of(u))] }
    }

    fn put_unit(share: &mut Vec<Fx>, rest: &mut Fx, unit: &[(u32, Fx)], sign: i8) {
        for &(l, x) in unit {
            let t: &mut Fx = if l == REST {
                &mut *rest
            } else {
                if share.len() <= l as usize {
                    share.resize(l as usize + 1, Fx::default());
                }
                &mut share[l as usize]
            };
            if sign > 0 { *t += x } else { *t -= x }
        }
    }

    /// the shares for other hours: the weights, the stations' stopping lines and every unit again
    fn shares_all(&mut self, w: &TrackWorld, hours: Vec<f64>) {
        self.hours = hours;
        let sh = self.slot_hours(&w.net);
        let n = &w.net;
        for (l, m) in self.money.iter_mut().enumerate() {
            m.weight = if l >= n.line_count() || !w.svc.lines.get(l).is_some_and(|s| s.running) { 0.0 } else { n.slots().map(|k| n.line_tph[l][k] as f64 * sh[k]).sum() };
        }
        self.lines_all(w);
        self.units_all(w);
    }

    /// every share unit from nothing
    fn units_all(&mut self, w: &TrackWorld) {
        self.lanes = w.net.brt_upkeep_m();
        self.unit_e = (0..w.net.edge_alive.len()).map(|e| self.edge_unit(w, e)).collect();
        self.unit_n = (0..self.n.len()).map(|i| self.node_unit(w, i)).collect();
        self.unit_b = (0..w.svc.lines.len()).map(|l| self.bus_unit(w, l)).collect();
        let (mut share, mut rest) = (vec![Fx::default(); w.svc.lines.len()], Fx::default());
        for u in self.unit_e.iter().chain(&self.unit_n).chain(&self.unit_b) {
            Self::put_unit(&mut share, &mut rest, u, 1);
        }
        self.share = share;
        self.rest = rest;
    }

    /// the share units of the edges and nodes named (and of the lines' moved: `noted`, their bus units)
    fn shares_named(&mut self, w: &TrackWorld, noted: &[u32], mut edges: Vec<u32>, mut nodes: Vec<u32>) {
        let lanes = w.net.brt_upkeep_m();
        let mut buses: Vec<u32> = noted.to_vec();
        for l in 0..lanes.len().max(self.lanes.len()) {
            if lanes.get(l).copied().unwrap_or(0.0).to_bits() != self.lanes.get(l).copied().unwrap_or(0.0).to_bits() {
                buses.push(l as u32);
            }
        }
        self.lanes = lanes;
        // a line whose weight or units moved: every edge and stop of it (a noted line whose neither moved shares as it did)
        for l in std::mem::take(&mut self.weighed) {
            if let Some(k) = self.l.get(l as usize) {
                edges.extend(&k.edges);
                nodes.extend(&k.stops);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        nodes.sort_unstable();
        nodes.dedup();
        buses.sort_unstable();
        buses.dedup();
        let (mut share, mut rest) = (std::mem::take(&mut self.share), self.rest);
        if share.len() < w.svc.lines.len() {
            share.resize(w.svc.lines.len(), Fx::default());
        }
        if self.unit_e.len() < w.net.edge_alive.len() {
            self.unit_e.resize(w.net.edge_alive.len(), vec![]);
        }
        if self.unit_n.len() < self.n.len() {
            self.unit_n.resize(self.n.len(), vec![]);
        }
        if self.unit_b.len() < w.svc.lines.len() {
            self.unit_b.resize(w.svc.lines.len(), vec![]);
        }
        for e in edges {
            let e = e as usize;
            if e >= self.unit_e.len() {
                continue;
            }
            let now = self.edge_unit(w, e);
            Self::put_unit(&mut share, &mut rest, &self.unit_e[e], -1);
            Self::put_unit(&mut share, &mut rest, &now, 1);
            self.unit_e[e] = now;
        }
        for v in nodes {
            let i = v as usize;
            if i >= self.unit_n.len() {
                continue;
            }
            let now = self.node_unit(w, i);
            Self::put_unit(&mut share, &mut rest, &self.unit_n[i], -1);
            Self::put_unit(&mut share, &mut rest, &now, 1);
            self.unit_n[i] = now;
        }
        for l in buses {
            let l = l as usize;
            if l >= self.unit_b.len() {
                continue;
            }
            let now = self.bus_unit(w, l);
            Self::put_unit(&mut share, &mut rest, &self.unit_b[l], -1);
            Self::put_unit(&mut share, &mut rest, &now, 1);
            self.unit_b[l] = now;
        }
        self.share = share;
        self.rest = rest;
    }

    // ---- what is read

    pub(super) fn upkeep(&mut self, w: &TrackWorld) -> Vec<f64> {
        if let Some((g, v)) = &self.out_upkeep {
            if *g == self.gen {
                return v.clone();
            }
        }
        let v = self.upkeep_now(w);
        self.out_upkeep = Some((self.gen, v.clone()));
        v
    }

    fn upkeep_now(&self, w: &TrackWorld) -> Vec<f64> {
        let n = &w.net;
        // (`up` has a blueprint station's upgrades too)
        let (mut at_stations, mut at_ports) = (self.empty.get(), 0.0);
        for (&v, &u) in &self.up {
            match self.n[v as usize].kind {
                1 => at_stations += u,
                2 => at_ports += u,
                _ => {}
            }
        }
        let ups = at_stations + at_ports;
        let stations = self.stations.get() + at_stations;
        let lanes = n.brt_upkeep_m();
        let (mut bus_km, mut buses) = (0.0, 0.0);
        for l in n.bus_lines() {
            let k = &self.l[l as usize];
            if let Some(u) = bus_upkeep_with(n, l, k.road, k.busway_m, k.paid, &lanes) {
                bus_km += k.road / 1000.0 * k.paid;
                buses += u;
            }
        }
        let track = self.track.get();
        let port_count = self.port_count as f64;
        let ports = port_count * port_upkeep() + at_ports;
        vec![track + stations + buses + ports, track, stations, self.km.get(), self.count as f64, buses, bus_km, ports, port_count, ups]
    }

    pub(super) fn bus_paid(&self, l: u32) -> f64 {
        self.l.get(l as usize).map_or(1.0, |k| k.paid)
    }

    fn exact_costs(&mut self, w: &TrackWorld) -> ([Fx; 2], (f64, f64)) {
        let road = |l: u32| self.l.get(l as usize).map_or(f64::NAN, |k| k.road);
        let other = w.net.other_cost_parts(&road);
        self.out_costs = Some((self.gen, [self.cost[0].get() + other.0, self.cost[1].get() + other.1]));
        (self.cost, other)
    }

    pub(super) fn costs(&mut self, w: &TrackWorld) -> [f64; 2] {
        if let Some((g, v)) = self.out_costs {
            if g == self.gen {
                return v;
            }
        }
        let (fx, other) = self.exact_costs(w);
        [fx[0].get() + other.0, fx[1].get() + other.1]
    }

    pub(super) fn fleet(&self) -> [u32; FLEETS] {
        self.fleet
    }

    /// whether the shares are kept for these hours (else `shares_for` works them out whole for them first)
    pub(super) fn shares_for(&mut self, w: &TrackWorld, hours: &[f64]) -> Vec<f64> {
        if self.hours.len() != hours.len() || self.hours.iter().zip(hours).any(|(a, b)| a.to_bits() != b.to_bits()) {
            self.shares_all(w, hours.to_vec());
            self.out_shares = None;
        }
        if let Some((g, v)) = &self.out_shares {
            if *g == self.gen {
                return v.clone();
            }
        }
        let mut out: Vec<f64> = self.share.iter().enumerate().filter(|(l, _)| *l < w.svc.lines.len()).map(|(l, s)| (l, s.get())).filter(|(_, s)| *s > 0.0).flat_map(|(l, s)| [l as f64, s]).collect();
        out.extend([-1.0, self.rest.get() + self.empty.get()]);
        self.out_shares = Some((self.gen, out.clone()));
        out
    }

    /// `guard_conflicts` with the junction pairs as kept: the flat crossings (few, read whole), then the pairs by node
    pub(super) fn conflicts(&self, w: &TrackWorld) -> Vec<f64> {
        let net = &w.net;
        let mut out = vec![0.0];
        for c in net.crossings.iter().filter(|c| matches!(c.kind, CrossKind::Flat(_))) {
            let at = |e: u32, s: f64| (s / net.edge_len[e as usize].max(1e-9)).clamp(0.0, 1.0);
            out.extend([c.e1 as f64, at(c.e1, c.s1), c.e2 as f64, at(c.e2, c.s2)]);
            out[0] += 1.0;
        }
        for d in crate::track::capacity::crossover_diamonds(net).into_iter().filter(|d| net.edge_recs[d.e2 as usize].n() == 1) {
            let at = |e: u32, s: f64| (s / net.edge_len[e as usize].max(1e-9)).clamp(0.0, 1.0);
            out.extend([d.e1 as f64, at(d.e1, d.s1), d.e2 as f64, at(d.e2, d.s2)]);
            out[0] += 1.0;
        }
        let k = out.len();
        out.push(0.0);
        for p in self.pairs.values().flatten() {
            out.extend(p.iter().map(|&v| v as f64));
            out[k] += 1.0;
        }
        out
    }

    /// T-5801: `guard_platforms` from the kept per-line spans: `[rows, per (line, run) row: span count, from, to, ...]`.
    pub(super) fn platforms(&self) -> Vec<f64> {
        let mut out = vec![(self.plat_spans.len() * 2) as f64];
        for runs in &self.plat_spans {
            for spans in runs {
                out.push(spans.len() as f64);
                for &(from, to) in spans {
                    out.push(from);
                    out.push(to);
                }
            }
        }
        out
    }

    /// whether two moves some line takes cross at node `v` (`capacity::conflict_nodes`)
    pub(super) fn busy(&self, v: u32) -> bool {
        self.pairs.contains_key(&v)
    }

    /// `crossings_info` with the edges in use as kept (a pass over the crossings, which are few)
    pub(super) fn crossings(&self, w: &TrackWorld) -> Vec<f64> {
        let n = &w.net;
        let used = |e: u32| self.in_use.get(e as usize).is_some_and(|&c| c > 0);
        let mut out = vec![];
        for c in &n.crossings {
            let (kind, level) = match c.kind {
                CrossKind::Flat(l) => (0.0, l.levels()),
                CrossKind::Bad => (1.0, 0.0),
                CrossKind::Overlap => continue,
            };
            if n.crosses_unseen(c.e1, c.e2) {
                continue;
            }
            let built = n.edge_built[c.e1 as usize] && n.edge_built[c.e2 as usize];
            // T-5204: flat crossings show only when active running lines use BOTH crossing tracks
            if kind == 0.0 && !(built && used(c.e1) && used(c.e2)) {
                continue;
            }
            out.extend([c.x, c.y, kind, level, built as u8 as f64, n.crossing_trams(c.e1, c.e2) as f64]);
        }
        crate::track::capacity::append_diamond_crossings(n, &w.svc.lines, &mut out);
        out
    }

    /// Inactive/blueprint flat crossings (T-5245: shown while placing track).
    pub(super) fn inactive_crossings(&self, w: &TrackWorld) -> Vec<f64> {
        let n = &w.net;
        let used = |e: u32| self.in_use.get(e as usize).is_some_and(|&c| c > 0);
        let mut out = vec![];
        for c in &n.crossings {
            let level = match c.kind {
                CrossKind::Flat(l) => l.levels(),
                CrossKind::Bad | CrossKind::Overlap => continue,
            };
            if n.crosses_unseen(c.e1, c.e2) {
                continue;
            }
            let built = n.edge_built[c.e1 as usize] && n.edge_built[c.e2 as usize];
            if built && used(c.e1) && used(c.e2) {
                continue;
            }
            out.extend([c.x, c.y, 0.0, level, built as u8 as f64, n.crossing_trams(c.e1, c.e2) as f64]);
        }
        crate::track::capacity::append_inactive_diamond_crossings(n, &w.svc.lines, &mut out);
        out
    }

    pub(super) fn upgrade_upkeep(&self) -> Vec<f64> {
        self.up.iter().flat_map(|(&n, &u)| [n as f64, u]).collect()
    }

}

#[wasm_bindgen]
impl TrackApi {
    /// A click cuts every distance pair across the two sides, unless another path still joins the ends.
    pub fn remove_join(&mut self, a: u32, b: u32, drawn: &[u32]) -> u32 {
        self.kept_now();
        let apart = self.kept.cut_pairs(&self.w.net, a, b, drawn);
        self.issues.clear();
        self.separate(a, b, &apart)
    }
}

impl Kept {
    fn cut_pairs(&self, net: &Network, a: u32, b: u32, drawn: &[u32]) -> Vec<u32> {
        use crate::track::{building, complexes::polyline_gap};

        let Some(&[group, ..]) = self.groups.get(&a) else { return vec![] };
        let inside = |v| self.groups.get(&v).is_some_and(|g| g[0] == group);
        if !inside(b) { return vec![]; }
        let clicked = |x, y| (x == a && y == b) || (x == b && y == a);
        let mut edges = HashMap::<u32, Vec<u32>>::new();
        let mut join = |x, y| {
            edges.entry(x).or_default().push(y);
            edges.entry(y).or_default().push(x);
        };
        let floors = self.members.iter().flat_map(|m| m.windows(2));
        for p in drawn.chunks_exact(2).chain(self.links.iter().map(|p| p.as_slice())).chain(floors) {
            if !clicked(p[0], p[1]) && inside(p[0]) && inside(p[1]) {
                join(p[0], p[1]);
            }
        }
        // Touching boxes have no drawn bridge. Even a separated pair can still touch.
        let mut lines = HashMap::new();
        let apart: BTreeSet<_> = self.apart.iter().copied().collect();
        let mut candidates = vec![];
        for &[x, y] in &self.near {
            if !inside(x) || !inside(y) { continue; }
            for v in [x, y] {
                lines.entry(v).or_insert_with(|| building::platform_line(net, v));
            }
            let scale = |v: u32| net.k_at(net.node_y[v as usize]);
            if polyline_gap(&lines[&x], &lines[&y]) <= building::TOUCH_M * (scale(x) + scale(y)) {
                join(x, y);
            }
            if !apart.contains(&[x, y]) { candidates.push([x, y]); }
        }
        let mut side = BTreeSet::new();
        let mut stack = vec![a];
        while let Some(v) = stack.pop() {
            if side.insert(v) {
                if let Some(next) = edges.get(&v) { stack.extend(next); }
            }
        }
        if side.contains(&b) {
            return if candidates.iter().any(|&[x, y]| clicked(x, y)) { vec![a, b] } else { vec![] };
        }
        candidates.retain(|[x, y]| side.contains(x) != side.contains(y));
        candidates.sort_unstable();
        candidates.into_iter().flatten().collect()
    }
}

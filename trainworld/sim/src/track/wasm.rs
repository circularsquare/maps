//! The clock worker's API (T-025; notes/T-040.md has the buffer formats, notes/T-025.md the rest).
//!
//! The worker owns one `TrackApi`. Edits go in as calls that each build one op; every edit returns
//! 0 (applied) or the number of problems (nothing changed; `issue_kinds()` says what). After an
//! edit, `dirty_*` say what to refresh. Buffers come back as typed arrays (copies the worker can
//! transfer to the main thread).
//!
//! Blueprint and construct (T-055, SPEC 6.4): everything the player draws is a blueprint, free
//! and undoable. `construct` pays for blueprint edges and stations out of `cash` and makes them
//! real; it, removing constructed track or stations, and changing a constructed junction or
//! platform are final (they clear the undo history). Money is US$M.

use crate::track::net::PathEntry;
use super::boarding::Boarding;
use super::bridge;
use super::cost::{BlockIndex, ClassGrid, GeoMask, MaskSet, NoWater, RunMask, TransformedMask, UnionMask, WaterMask, WorldWater};
use super::frame::FrameKind;
use super::geom::{self, design_radii, GeomIssue, Lv, Pi, Ramps};
use super::net::{app_path, path_edge, Arrived, CrossKind, Bundle, EdgeData, GroupLook, Issue, Join, Tracks, OuterGroup, LineData, LoopKind, Network, NodeData, PathTree, StationData, StopRules, Weekend, SPLIT_ROOM};
use super::params::*;
use super::platgoal::HopEnds;
use super::profile;
use super::roads::{self, RoadTile, Roads};
use super::save;
use super::streets::StreetGrid;
use super::world::{auto_trains, ChargeError, EditResult, Local, Op, TrackWorld};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// T-2871: the stored build days as the game days `edge_built_days` documents.
fn built_days(days: &[u32]) -> Vec<i32> {
    days.iter().map(|&d| match d {
        0 => -2,
        crate::track::net::DAY_UNKNOWN => -1,
        d => (d - 2).min(i32::MAX as u32) as i32,
    }).collect()
}

#[wasm_bindgen]
pub struct TrackApi {
    pub(crate) w: TrackWorld,
    last: Option<EditResult>,
    /// T-4113: what the edits since `take_touched` touched
    touched: touched::Touched,
    /// T-4299: the money a state reads, kept per record (`wasm/kept.rs`)
    kept: kept::Kept,
    /// T-4249: an edit since `take_service_moved` rebuilt, rescheduled or re-timed some line's service
    service_moved: bool,
    /// T-4456: the trips of the last hours asked for, per line (`wasm/trip_memo.rs`)
    trip_memo: std::cell::RefCell<trip_memo::TripMemo>,
    /// T-4113: each line's stamp as `take_changed_lines` last took it (`TrackApi::stamped`)
    stamps: Vec<Option<u64>>,
    stamps_off: bool,
    /// T-4299: the last stamps worked out for the noted lines (`peek_changed_lines`), at the kept money's model state:
    /// `take_changed_lines` takes them again where nothing moved since (the edit's patch peeks, its state takes)
    stamps_peeked: Option<(u64, Vec<u32>, (Vec<u32>, Vec<(u32, Option<u64>)>))>,
    issues: Vec<Issue>,
    /// Set when the last refusal was for money: (need, have).
    money_short: Option<(f64, f64)>,
    /// Cash, US$M (SPEC 6.4: $10B to start).
    cash: f64,
    /// A sandbox game (T-728): nothing is refused for money; the cash still pays and may go negative.
    unlimited: bool,
    /// Cars the network owns (T-028). Running lines need `cars_needed`; an edit that needs more
    /// buys them, spare cars stay for later. Ordinary cars, then high-speed ones (T-817): spares of
    /// one kind never serve the other.
    fleet: [u32; FLEETS],
    /// What the last edit paid for trains, US$M.
    last_trains: f64,
    /// The last route the drawing tool asked about: (cost, length, issues), and its vertices.
    route_vertices: Vec<Pi>,
    /// The express pair of the last quad route asked about (T-255), else empty.
    route_express: Vec<Pi>,
    /// T-4776: how many tracks each piece of the last route asked about has (`route_tracks`).
    route_tracks: u8,
    /// T-4865: centre-to-centre spacing between parallel tracks of routes laid by the drawing tool, m (`set_track_spacing`).
    route_pitch: f64,
    /// T-4776: the 4 button lays two pairs, as it did before, for the tests of old saves' quads.
    #[cfg(test)]
    pub(super) old_quads: bool,
    /// T-4798 stage 1: enable automatic turnback crossovers on stop edits in Rust tests (always on in WASM;
    /// pre-T-4798 tests including `lanes_tests` assume `set_line_with_trains` does not split edges until 4798-2).
    #[cfg(test)]
    pub(super) auto_turnbacks: bool,
    /// T-4798: auto-laid blueprint turnback crossovers keyed by `(edge_id, single_end_id_0)` (end ids are never
    /// reused), holding any buffer-stop track ways and station pin changed when laid so cleanup restores them and
    /// never deletes a player-drawn two-way crossover.
    placed_turnbacks: HashMap<(u32, u32), crossovers::TurnbackRecord>,
    /// T-3975: pending crossover offer when a line edit failed for want of crossovers.
    crossover_offer: Option<crossovers::CrossoverOffer>,
    /// T-3092: the crossing legs of the flyovers the last route asked about lays, each J3 to J2.
    route_legs: Vec<Vec<Pi>>,
    /// T-3168: the last preview's crossing legs' vertex rows (`preview_leg_curves`).
    preview_leg_rows: Vec<f64>,
    /// T-3027: the last route or edge preview's ramps slower than the track's cap (`preview_ramp_labels`).
    preview_ramps: Vec<f64>,
    /// T-3060: the last `rebuild_quote`'s changed edges as they would look (`rebuild_quote_looks`).
    rebuild_looks: Vec<f64>,
    /// T-3092: how many junctions of the last route asked about fell back to flat for want of room.
    flyover_fell_back: u32,
    /// T-656: the last route's alignment once bridged over water (what is built and drawn), else
    /// empty; `route_vertices` stays the shape the player drew.
    route_bridged: Vec<Pi>,
    /// T-656: the last route crossed water and had no room for a bridge's ramps.
    bridge_refused: bool,
    /// T-2414: what the refusal names, `BridgeNoRoom` or the end short of room.
    bridge_short: Issue,
    /// T-418: a route from a heading to a free end is one tangent arc (`set_route_tangent`).
    route_tangent: bool,
    /// T-817: the auto radius cap of the corners the drawing tool makes, ground m (`set_design_speed`).
    route_cap: f64,
    /// T-3027: the target speed itself, km/h (`set_design_speed`): it sizes the ramps drawn.
    route_kmh: f64,
    /// T-3027: the ramp per level the route being laid out (or the last one) aims for, m (`route_op`).
    route_ramp_m: u16,
    /// T-3169: the radius a real flyover's crossing leg aims for at every curve, ground m
    /// (`set_flyover_speed`).
    flyover_r: f64,
    /// T-817: double track the drawing tool lays is high-speed track (`set_route_hsr`).
    route_hsr: bool,
    /// T-2926: the kind of track the drawing tool lays when it is a tram kind (`set_route_kind`); Regular otherwise.
    route_kind: TrackKind,
    /// T-2927: the street line (plane) street tram track is drawn along (`set_route_street`); empty for none.
    route_street: Vec<(f64, f64)>,
    /// T-1615: routes ramp over or under track they would cross flat (`set_route_ramp`).
    route_ramp: bool,
    /// T-1685: the next route runs beside the run through this piece (`set_route_beside`).
    route_beside: Option<u32>,
    /// T-3713: while a route is laid out again, a bare track end it would have to turn back to meet is
    /// met as a branch 5 m in instead (`route_op`).
    bare_slide: bool,
    /// T-4185: while on, `run` makes each edit part of the player's edit before it (`join_edit`).
    join: bool,
    /// T-4272: stations placed and track deleted on the map are answered from what they touch (`run_answered`); off,
    /// every edit goes the whole way, as before (tests compare the two)
    answer_first: bool,
    /// T-4272: the lines that owed services, once worked out, moved for demand, since `take_settled_demand`
    settled_demand: Vec<u32>,
    /// T-4272: what owed services worked out touched (`pay_owed`), until an edit's result or `settle_owed` takes it
    owed_pending: Option<super::world::Dirty>,
    /// T-4272: the trains bought for owed services since `take_trains_bought`: line and US$M each (`u32::MAX`: no line's
    /// own trains rose, a weekend's need)
    trains_bought: Vec<(u32, f64)>,
    /// T-4272: the fleets `trains_bought` bought cars of, bit k for fleet k, since `take_bought_vehicle`
    bought_fleets: u8,
    /// T-4272: owed services that could move running lines' trains were worked out since `take_settled_running`
    settled_running: bool,
    /// T-4442: owed train work begun (`pay_owed_step`): the trains running then, each line's cars' value, the game time and
    /// the run (`TrackWorld::owed_run`)
    owed_from: Option<(crate::track::service::Before, Vec<f64>, f64, u64)>,
    /// T-3137: the points the next route's ends join double track nearest (`set_route_join`), and
    /// while one is laid out (`route_op`) the ones it uses; NaN for the nearer track.
    route_join: Option<[f64; 4]>,
    /// T-3332: the next station placed is a one-track one, its platform on the track nearer this
    /// point (`set_station_one`); None for platforms on both tracks.
    station_one: Option<[f64; 2]>,
    join_at: [f64; 4],
    /// T-3137: the last route's joins at its start and end, and its pieces in the order drawn
    /// (`route_joins`).
    route_join_out: [u8; 2],
    /// T-4727: how far left of its centre line, m looking from its start, the last single route's track runs (its pieces'
    /// base offset, `TrackRec::off`), for its preview to draw it there.
    route_shift: f64,
    route_pieces: Vec<u32>,
    route_ways: Vec<u8>,
    /// T-4994: the last route joined a wider piece (`bundle_ends`), so its preview draws each laid piece from `drawn_tracks`.
    route_bundle: bool,
    /// The route being laid out starts on the line beside track: its ends get no lead-ins.
    beside_on: bool,
    /// The way `route_op_as` tries: `Ramp::Flat`, or the preferred way or the other.
    ramp_try: Ramp,
    /// The route asked about crosses track at its own level (so a ramp was tried).
    ramp_found: bool,
    /// The ramp tried had no room.
    ramp_failed: bool,
    /// T-3027: the route being laid out changes level (a ramp, a bridge, a ramp over track), so a
    /// shorter ramp might fit where this one did not (`route_op`).
    route_levels: bool,
    /// T-3027: this is the last ramp length `route_op` tries: a ramp over track may give up for a flat crossing.
    ramp_last: bool,
    /// The last tangent route's circle: centre x, y and ground radius, else empty.
    route_arc: Vec<f64>,
    /// The end node of the last route asked about (new or existing).
    route_end: u32,
    /// Per rendered segment of the last route/edge preview, authoritative geometry speed km/h.
    preview_speeds: Vec<f32>,
    /// Per rendered segment of the last route/edge preview, its track as `Strokes.lane`: 0 single, 255 double (T-3134).
    preview_lanes: Vec<u8>,
    /// Per edge of the last node-move preview, as `preview_lanes`.
    preview_part_lanes: Vec<u8>,
    /// Where the last preview's track makes a crossing or a flat junction (T-629): x, y, kind (0
    /// crossing, 1 junction) per mark.
    preview_marks: Vec<f64>,
    /// T-4994: the tracks of a wider piece the last route preview joined (`preview_dots`): x, y, end (0 start, 1 end) each.
    preview_dots: Vec<f64>,
    /// The junctions the last route asked about makes: node, x, y per junction.
    route_junctions: Vec<(u32, [f64; 2])>,
    /// T-3969: whether the route being built has the ramp switch on (`flying`) and any parted bundle ends deferred for
    /// `with_flyovers` to try laying as flying splits before falling back to flat parting.
    route_flying: bool,
    pending_splits: Vec<draw::PendingSplit>,
    /// What the last station trial added to the blueprint, US$M (`station_cost`).
    station_cost: f64,
    /// T-4214: the station nodes the last station edit placed (`last_stations`).
    last_stations: Vec<u32>,
    /// The building the last `add_building` made (`u32::MAX` if none) and what the last add or
    /// reshape paid, US$M (T-2217).
    building_last: (u32, f64),
    /// The pack rasters installed with `add_pack_water`, kept so the water mask can be rebuilt
    /// when a loaded save is in another frame (T-125).
    rasters: Vec<PackWater>,
    /// The world's coarse water (`add_world_water`, T-1285), deciding where no pack raster does.
    world_water: Option<Arc<RunMask>>,
    /// Metres of the last preview by terrain class and over water (`preview_ground`, `ground_metres`),
    /// then the roads it crosses at ground level, weighted, and their price (T-1929).
    preview_ground: [f64; 7],
    /// The boarding account (T-164): demand's riders per period, and each train's load and each
    /// platform's crowd worked out from them. Never saved.
    boarding: Boarding,
    /// Per line id, its service span for demand and the key it was worked out for (`line_span`).
    spans: Vec<Option<(u64, Vec<f32>)>>,
    /// T-4514: the shared stretches demand's network was last sent (`shared_gaps`), which a moved wait is measured from.
    gaps: crate::track::span::gaps::Sent,
    /// Game seconds now (`set_now`; NaN until the worker sets it: edits then re-space at once).
    now: f64,
    /// Game seconds after `now` the next edit takes effect (`set_edit_lead`, T-1071), and when the
    /// last one did (`edit_time`).
    lead: f64,
    edit_at: f64,
    /// Pieces the last batch level change left out (T-815).
    skipped: u32,
    /// T-4608: the last pick's cuts (`last_cuts`) and the pieces it came to (`last_cut_pick`), `rebuild::windows`.
    cuts: (Vec<f64>, Vec<u32>),
    /// What the last `link_stations` paid, US$M (T-1281).
    link_charge: f64,
    /// The node of the port the last `add_port` added (T-2193), `u32::MAX` if refused.
    last_port: u32,
    /// T-3378: the node the last `add_brt_station` added, `u32::MAX` if it was refused.
    last_brt_station: u32,
    /// T-4080: the kept stop the last `name_keep` or `connect_keep` left (`last_keep`).
    last_keep: u32,
    /// T-2669: per line id, its running cost over the world price list (its countries' prices,
    /// `set_line_run_factors`); 1 for a line not listed. Never saved: the app sends it.
    run_factor: Vec<f64>,
    /// T-3647: the save level of the game the next `load` opens (`set_load_level`), else this build's.
    load_level: u32,
    /// T-3759: new stations start bound to their complex's name (the game's setting, sent by the app).
    bind_new: bool,
    /// T-3691, T-4711: the highest level up or down the game's own tools go to (a ramp over track, a flyover), from
    /// the app's setting: `BASE_REACH`, 5, or `MAX_LEVEL` for Any level.
    pub(super) level_reach: i8,
    /// T-3759: the last load was a save from before stations could be unbound (`take_old_names`).
    old_names: bool,
    /// T-1447: picked pieces and stations the last `clip` left out.
    clip_left: u32,
    /// T-1447: what the last `paste` added and left out (`last_paste`).
    pasted: Vec<u32>,
    /// T-4870: the track the last `keep_under_stations` laid back, per removed piece's end (the piece, whether at its a
    /// end, how long), which `removal_spans` leaves out of what goes.
    under_kept: Vec<(u32, bool, f64)>,
}

// T-2820: the last panic's message, as the demand module's (`demand::wasm`), for the clock worker's
// error. Not in a build with the demand module's own start function.
#[cfg(all(target_arch = "wasm32", not(feature = "demand")))]
thread_local! {
    static LAST_PANIC: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

#[cfg(all(target_arch = "wasm32", not(feature = "demand")))]
#[wasm_bindgen(start)]
fn start() {
    std::panic::set_hook(Box::new(|info| {
        let text = info.to_string();
        LAST_PANIC.with(|p| if let Ok(mut p) = p.try_borrow_mut() { *p = text; });
    }));
}

/// T-2820: the last panic's message, empty if none. Borrows no exported object, so it can be called
/// after a panic has left a `TrackApi` unusable.
#[cfg(all(target_arch = "wasm32", not(feature = "demand")))]
#[wasm_bindgen]
pub fn last_panic() -> String {
    LAST_PANIC.with(|p| p.try_borrow().map(|p| p.clone()).unwrap_or_default())
}

/// T-1071: the end of a track save that carries the service's eras (`Service::encode_eras`):
/// the eras, their length as a u32, then this tag. The network's decoder stops before them.
/// `ERA2` (T-1925) eras carry departure phases; `ERA1`, older saves', do not.
const ERAS_TAG: &[u8; 4] = b"ERA2";
const ERAS_TAG_1: &[u8; 4] = b"ERA1";
/// T-3542: `ERA3` eras carry every slot and each period's slot, written only where some era runs
/// other slots than three rows' (`Service::eras_wide`).
const ERAS_TAG_3: &[u8; 4] = b"ERA3";
/// T-3542: `ERA4` eras are `ERA3`'s with the pieces of moved hours (`Service::eras_hours`).
const ERAS_TAG_4: &[u8; 4] = b"ERA4";

/// A save's network bytes and its eras, if it has any, whether they carry phases and whether
/// every slot (`ERA3`).
fn split_eras(bytes: &[u8]) -> (&[u8], Option<(&[u8], bool, bool, bool)>) {
    let n = bytes.len();
    if n < 8 || ![ERAS_TAG, ERAS_TAG_1, ERAS_TAG_3, ERAS_TAG_4].iter().any(|t| &bytes[n - 4..] == *t) {
        return (bytes, None);
    }
    let (phases, hours) = (&bytes[n - 4..] != ERAS_TAG_1, &bytes[n - 4..] == ERAS_TAG_4);
    let wide = hours || &bytes[n - 4..] == ERAS_TAG_3;
    let len = u32::from_le_bytes(bytes[n - 8..n - 4].try_into().unwrap()) as usize;
    match (n - 8).checked_sub(len) {
        Some(start) => (&bytes[..start], Some((&bytes[start..n - 8], phases, wide, hours))),
        None => (bytes, None),
    }
}

/// A pack's water raster and the origin of the pack's own frame.
struct PackWater {
    mask: Arc<RunMask>,
    lon: f64,
    lat: f64,
    /// the raster seen from the network's frame and its bounds there, made again only when the
    /// frame changes (T-1039)
    seen: (Arc<dyn WaterMask>, [f64; 4]),
}

/// A pack raster seen from `frame`, and its bounds there (`[xmin, ymin, xmax, ymax]`).
fn pack_mask_in(frame: super::frame::Frame, mask: &Arc<RunMask>, lon: f64, lat: f64) -> (Arc<dyn WaterMask>, [f64; 4]) {
    if frame.kind == FrameKind::Equirect {
        let rad = PI / 180.0;
        let offset = [EARTH_R * (lon - frame.lon0) * rad * (frame.lat0 * rad).cos(), EARTH_R * (lat - frame.lat0) * rad];
        let scale = [(frame.lat0 * rad).cos() / (lat * rad).cos(), 1.0];
        let (x1, y1) = (mask.x0 + mask.w as f64 * mask.cell, mask.y0 + mask.h as f64 * mask.cell);
        let b = [offset[0] + scale[0] * mask.x0, offset[1] + scale[1] * mask.y0, offset[0] + scale[0] * x1, offset[1] + scale[1] * y1];
        (Arc::new(TransformedMask { mask: mask.clone(), offset, scale }), b)
    } else {
        let g = GeoMask::new(mask.clone(), frame, lon, lat);
        let b = g.bounds;
        (Arc::new(g), b)
    }
}

/// Cars the running lines need: each line's busiest schedule's trains times its cars (T-028).
/// Ordinary cars, then high-speed ones (T-817), then buses (T-1464), then boats (T-2193), then trams (T-2926).
fn cars_needed(w: &TrackWorld) -> [u32; FLEETS] {
    cars_needed_with(w, &mut None)
}

/// `cars_needed` with the track limits the weekend counts read shared through `most` (T-4299).
fn cars_needed_with(w: &TrackWorld, most: &mut lines::Limits) -> [u32; FLEETS] {
    let mut out = [0; FLEETS];
    // T-3521: a train runs on whichever kind of day needs the most at any level
    let mut weekend = vec![0u32; w.svc.lines.len()];
    for (l, c) in w.weekend_own_in(most) {
        // (T-3542: at the places its rows use)
        let used = ROW_PLACES[w.net.rows(l) - ROWS_MIN];
        if let Some(x) = weekend.get_mut(l) { *x = used.iter().map(|&k| c[k]).max().unwrap_or(0); }
    }
    for (i, l) in w.svc.lines.iter().enumerate() {
        if l.running {
            let rest = weekend[i];
            out[fleet_kind(&w.net, i)] += l.trains.iter().copied().max().unwrap_or(0).max(rest) * l.cars;
        }
    }
    out
}

/// The fleets: ordinary cars, high-speed cars, buses, Medium boats, trams, Small boats, Large boats
/// (T-3892, `ferry::Boat::fleet`).
const FLEETS: usize = 7;
/// The boat fleets, Small, Medium and Large.
const BOAT_FLEETS: [usize; 3] = [5, 3, 6];

/// Which fleet a line's trains come from: 0 ordinary cars, 1 high-speed cars, 2 buses, 3 Medium boats,
/// 4 trams, 5 Small boats, 6 Large boats.
fn fleet_kind(n: &Network, l: usize) -> usize {
    if n.line_bus[l].is_some() { 2 } else if let Some(r) = n.line_ferry[l].as_ref() { r.boat.fleet() } else if n.line_tram(l as u32) { 4 } else { n.line_fast[l] as usize }
}

/// Price of a car of each kind (a bus or a boat counting as one), US$M.
const CAR_PRICES: [f64; FLEETS] = [CAR_PRICE, HS_CAR_PRICE, BUS_PRICE, BOAT_PRICE, TRAM_CAR_PRICE, SMALL_BOAT_PRICE, LARGE_BOAT_PRICE];

/// A constructed edge's upkeep a game day, US$M; None for blueprint.
fn edge_upkeep(n: &Network, e: usize) -> Option<f64> {
    (n.edge_alive[e] && n.edge_built[e])
        .then(|| n.edge_len[e] / 1000.0 * edge_upkeep_km(n, e) * super::cost::share_factor(n.built_share(e as u32), n.edge_kind[e]) * ECONOMY / 1e6)
}
/// An edge's upkeep rate a route-km, real US$ (T-1931): the dearest structure between its lowest and
/// highest level. The app reads the same two levels from `edges_info`, so its figures match
/// (`edgeUpkeep`, game/regionMoney.ts).
fn edge_upkeep_km(n: &Network, e: usize) -> f64 {
    super::cost::upkeep_km_along(n.edge_vert(e as u32))
}
fn upkept_station(n: &Network, i: usize) -> bool {
    n.node_alive[i] && n.platform_len(i as u32) > 0 && n.station_built(i as u32) && n.station_berth(i as u32).is_none()
}
/// A constructed port (T-2193), upkept at `UPKEEP_PORT`.
fn upkept_port(n: &Network, i: usize) -> bool {
    n.node_alive[i] && n.platform_len(i as u32) > 0 && n.station_built(i as u32) && n.station_berth(i as u32).is_some()
}
fn port_upkeep() -> f64 {
    UPKEEP_PORT * ECONOMY / 1e6
}
/// A constructed bus route's upkeep a game day, US$M, a BRT one's lanes included (T-3907); None for a
/// planned one (T-1464). `lanes`: each line's part of the lanes' upkeep, road metres (`Network::brt_upkeep_m`).
fn bus_upkeep(n: &Network, l: u32, lanes: &[f64]) -> Option<f64> {
    bus_upkeep_with(n, l, n.bus_road_m(l), lanes)
}
/// `bus_upkeep` with the route's road metres `road` (`Network::bus_road_m`) known (T-4299).
fn bus_upkeep_with(n: &Network, l: u32, road: f64, lanes: &[f64]) -> Option<f64> {
    n.line_bus.get(l as usize)?.as_ref().filter(|r| r.built && n.line_ok(l)).map(|_| {
        // T-3907: a BRT route's road in town at street tram track's rate; T-3378: a lane two lines share, half each
        let town = lanes.get(l as usize).copied().unwrap_or(0.0);
        ((road - town) * UPKEEP_BUS_KM + town * UPKEEP_BRT_KM) / 1000.0 * ECONOMY / 1e6
    })
}
fn station_upkeep(n: &Network, i: usize) -> f64 {
    if n.station_road(i as u32).is_some() {
        return UPKEEP_BRT_STATION * ECONOMY / 1e6;
    }
    let share = if n.one_platform(i as u32) { UPKEEP_ONE_PLATFORM_SHARE } else { 1.0 };
    n.node_kind(i as u32).spec().station_upkeep.unwrap_or_else(|| super::cost::station_upkeep(n.node_level[i]) * share) * ECONOMY / 1e6
}

fn pis_from(flat: &[f64]) -> Vec<Pi> {
    flat.chunks_exact(4).map(|c| Pi::new(c[0], c[1], c[2], Lv::of_levels(c[3])).quantised()).collect()
}

/// Where a drawn route starts or ends.
#[derive(Clone, Copy, Debug)]
enum End {
    /// A new node here, at this level.
    Free { x: f64, y: f64, level: Lv },
    /// An existing node (a track end, a junction, a station).
    Node(u32),
    /// A new node splitting this edge near (x, y).
    Edge { e: u32, x: f64, y: f64 },
}

fn end_from(c: &[f64]) -> End {
    match c[0] as i32 {
        1 => End::Node(c[1] as u32),
        2 => End::Edge { e: c[1] as u32, x: c[2], y: c[3] },
        _ => End::Free { x: quant(c[2]), y: quant(c[3]), level: Lv::of_levels(c[4]) },
    }
}

/// A resolved end: the node (new or existing), where it is, its level, and the directions a new
/// edge may leave it in (empty = any).
#[derive(Clone)]
struct Resolved {
    node: u32,
    x: f64,
    y: f64,
    level: Lv,
    dirs: Vec<f64>,
    /// The route turns it into a junction (it had two edge ends, or it splits track).
    new_junction: bool,
    /// Double track meets it there (T-3137: single track drawn from it joins one of the two).
    double: bool,
    /// Ops creating it (a split or a new node), applied before the edge.
    ops: Vec<Op>,
}

/// A reshape of a blueprint edge (`TrackApi::reshaped`): the edit, the edge's vertices after it,
/// and the neighbouring pieces whose joint moves with it (T-244), in the stroke's order: `before`
/// ends at the edge's a node, `after` starts at its b node (empty where none moves).
struct Reshape {
    op: Op,
    verts: Vec<Pi>,
    tracks: u8,
    kind: TrackKind,
    before: Vec<Pi>,
    after: Vec<Pi>,
}

#[wasm_bindgen]
impl TrackApi {
    /// An empty network for a city: its origin and running side (right in the US).
    #[wasm_bindgen(constructor)]
    pub fn new(origin_lon: f64, origin_lat: f64, right_hand: bool) -> TrackApi {
        TrackApi {
            w: TrackWorld::new(Network::new(origin_lon, origin_lat, right_hand)),
            last: None,
            touched: Default::default(),
            kept: Default::default(),
            service_moved: true,
            trip_memo: Default::default(),
            stamps: vec![],
            stamps_off: false,
            stamps_peeked: None,
            issues: vec![],
            money_short: None,
            cash: 6000.0,
            unlimited: false,
            fleet: [0; FLEETS],
            last_trains: 0.0,
            route_vertices: vec![],
            route_express: vec![],
            route_tracks: 2,
            route_pitch: TRACK_PITCH_M,
            #[cfg(test)]
            old_quads: false,
            #[cfg(test)]
            auto_turnbacks: false,
            placed_turnbacks: HashMap::new(),
            crossover_offer: None,
            route_legs: vec![],
            preview_leg_rows: vec![],
            preview_ramps: vec![],
            rebuild_looks: vec![],
            flyover_fell_back: 0,
            route_bridged: vec![],
            bridge_refused: false,
            bridge_short: Issue::BridgeNoRoom,
            route_tangent: false,
            route_cap: R_CAP,
            route_kmh: DESIGN_SPEEDS[0],
            route_ramp_m: RAMP_PER_LEVEL as u16,
            flyover_r: design_radius(FLYOVER_KMH),
            route_hsr: false,
            route_kind: TrackKind::Regular,
            route_street: vec![],
            route_ramp: false,
            route_beside: None,
            bare_slide: false,
            join: false,
            route_join: None,
            station_one: None,
            join_at: [f64::NAN; 4],
            route_join_out: [0; 2],
            route_shift: 0.0,
            route_pieces: vec![],
            route_ways: vec![],
            route_bundle: false,
            beside_on: false,
            ramp_try: Ramp::Flat,
            ramp_found: false,
            ramp_failed: false,
            route_levels: false,
            ramp_last: true,
            route_arc: vec![],
            route_end: u32::MAX,
            preview_speeds: vec![],
            preview_lanes: vec![],
            preview_part_lanes: vec![],
            preview_marks: vec![],
            preview_dots: vec![],
            route_junctions: vec![],
            route_flying: false,
            pending_splits: vec![],
            station_cost: 0.0,
            last_stations: vec![],
            building_last: (u32::MAX, 0.0),
            rasters: vec![],
            world_water: None,
            preview_ground: [0.0; 7],
            boarding: Boarding::default(),
            spans: vec![],
            gaps: Default::default(),
            now: f64::NAN,
            lead: 0.0,
            edit_at: f64::NAN,
            skipped: 0,
            cuts: (vec![], vec![]),
            link_charge: 0.0,
            last_port: u32::MAX,
            last_brt_station: u32::MAX,
            last_keep: u32::MAX,
            run_factor: vec![],
            load_level: save::LEVEL,
            bind_new: true,
            level_reach: BASE_REACH,
            old_names: false,
            answer_first: true,
            settled_demand: vec![],
            owed_pending: None,
            trains_bought: vec![],
            bought_fleets: 0,
            settled_running: false,
            owed_from: None,
            clip_left: 0,
            pasted: vec![],
            under_kept: vec![],
        }
    }

    /// Demand's riders for the boarding account (T-164), as `Boarding::set_riders` reads them:
    /// 5 busiest-hour factors, then per line its id, stop count `n`, and per period boardings
    /// then alightings at each of its `2n` route nodes. One kind of day's (T-260, T-262: 0
    /// weekday, 1 Saturday, 2 Sunday; each hour reads its own day's, `params::day_kind_at`).
    pub fn set_riders(&mut self, packed: Vec<f32>, day: u32) {
        self.boarding.set_riders_day(&packed, day as usize);
    }
    /// The riders coming to each platform (T-1255, `Boarding::set_arrivals_day`), after
    /// `set_riders` for the same kind of day: per line its id, stop count `n`, and per period the
    /// riders at each of its `2n` route nodes.
    pub fn set_arrivals(&mut self, packed: Vec<f32>, day: u32) {
        self.boarding.set_arrivals_day(&packed, day as usize);
    }
    /// Demand's transfers between platforms (T-554, `Boarding::set_transfers`): per pair the
    /// line, run and stop riders leave, the line, run and stop they board, and riders a day. Only
    /// the timing of drawn platform crowds reads them.
    pub fn set_transfers(&mut self, packed: Vec<f32>) {
        self.boarding.set_transfers(&packed);
    }
    /// Each line's days that run as the other kind (T-872, T-262, `Boarding::set_holidays`): per
    /// line its id, a count, then that many pairs of a local game day and its kind. Replaces the
    /// last list.
    pub fn set_line_holidays(&mut self, packed: Vec<f64>) {
        self.boarding.set_holidays(&packed);
    }
    /// T-3521: each line's days whose kind is not the week's (`params::row_of_day`), so its weekend
    /// trains (`LineData::weekend`) run on its country's weekends and public holidays: per line its
    /// id, a count, then that many pairs of a local game day and its kind (0 weekdays, 1 weekends),
    /// within `service::CAL_DAYS` of each other. Replaces the last list; a line left out follows the
    /// week. Its departures read it (`service::Cal`).
    pub fn set_line_rows(&mut self, packed: Vec<f64>) {
        let mut cal = vec![crate::track::service::Cal::NONE; self.w.net.line_count()];
        let mut i = 0;
        while i + 1 < packed.len() {
            let (id, n) = (packed[i] as usize, packed[i + 1] as usize);
            i += 2;
            let Some(days) = packed.get(i..i + 2 * n) else { break };
            i += 2 * n;
            let pairs: Vec<(i64, u8)> = days.chunks_exact(2).map(|d| (d[0] as i64, d[1] as u8)).collect();
            if id < cal.len() {
                cal[id] = crate::track::service::Cal::from_days(&pairs);
            }
        }
        self.w.svc.set_cal(cal, self.w.net.rest_solved || self.w.net.any_rest_holds());
    }
    /// A line's day in the boarding account for its panel (T-230, `Boarding::line_summary`), on
    /// a kind of day (T-260); empty before riders.
    pub fn line_account(&self, line: u32, day: u32) -> Vec<f64> {
        self.boarding.line_summary_day(&self.w.svc, line as usize, day as usize)
    }
    /// A line's day by period (T-477, T-491, `Boarding::line_periods`), on a kind of day.
    pub fn line_periods(&self, line: u32, day: u32) -> Vec<f64> {
        self.boarding.line_periods(&self.w.svc, line as usize, day as usize)
    }
    /// T-4149: `line_periods` worked out with nothing kept (`Boarding::line_periods_whole`), for `?patch=check`.
    pub fn line_periods_whole(&self, line: u32, day: u32) -> Vec<f64> {
        self.boarding.line_periods_whole(&self.w.svc, line as usize, day as usize)
    }
    /// Every line's day so far at game time `t` (T-293, `Boarding::today` has the layout).
    pub fn today(&self, t: f64) -> Vec<f64> {
        self.boarding.today(&self.w.svc, t)
    }
    /// Every line's past 24 hours at game time `t` (T-446, `Boarding::past_day`).
    pub fn past_day(&self, t: f64) -> Vec<f64> {
        self.boarding.past_day(&self.w.svc, t)
    }
    /// T-4149: `past_day` with no line's block kept from an earlier read (`Boarding::past_day_whole`), for `?patch=check`.
    pub fn past_day_whole(&self, t: f64) -> Vec<f64> {
        self.boarding.past_day_whole(&self.w.svc, t)
    }
    /// Forget the riders (a game was loaded: its demand comes later).
    pub fn clear_riders(&mut self) {
        self.boarding.clear();
    }
    pub fn has_riders(&self) -> bool {
        self.boarding.has_riders()
    }
    /// The hour `[epoch, epoch + 3600)` of the boarding account, lined up with `trips(epoch)`
    /// (`Boarding::hour` has the layout). Brings the account up to date first.
    pub fn boarding_hour(&mut self, epoch: f64) -> Vec<f32> {
        let (trips, vers) = self.trip_memo.get_mut().hour_with_versions(&self.w.net, &self.w.svc, epoch);
        self.boarding.hour_with(&self.w.net, &self.w.svc, epoch, trips, vers)
    }
    /// T-4456: `boarding_hour_kept` in one walk with nothing kept per line, for `?patch=check`.
    pub fn boarding_hour_whole(&self, epoch: f64) -> Vec<f32> {
        self.boarding.hour_whole(&self.w.net, &self.w.svc, epoch, &self.w.svc.trips(&self.w.net, epoch, epoch + 3600.0))
    }
    /// Work out at most `max_lines` out-of-date lines of the account; true if more remain. The
    /// clock worker steps through new riders this way between messages (T-164).
    pub fn boarding_step(&mut self, max_lines: u32) -> bool {
        self.boarding.ensure_some(&self.w.net, &self.w.svc, max_lines as usize)
    }
    /// T-4240: `boarding_hour`, bringing up to date only the accounts of lines whose service changed (an edit's,
    /// `Boarding::hour_kept`): a line out of date for new riders alone gives its last loads until `boarding_step`
    /// reaches it, so an edit's trips never wait for every line's account after new riders.
    pub fn boarding_hour_kept(&mut self, epoch: f64) -> Vec<f32> {
        let t0 = crate::clock::now_ms();
        let (trips, vers) = self.trip_memo.get_mut().hour_with_versions(&self.w.net, &self.w.svc, epoch);
        self.boarding.lap[0] = crate::clock::now_ms() - t0;
        self.boarding.hour_kept_with(&self.w.net, &self.w.svc, epoch, trips, vers)
    }
    /// T-4456: the laps of the last `boarding_hour_kept`, ms and counts as `boarding::LAP_NAMES` names them (DEV timing)
    pub fn boarding_lap(&self) -> Vec<f64> {
        self.boarding.lap.to_vec()
    }
    /// T-4240: `boarding_step` for the lines whose service changed since their account (an edit's), leaving those
    /// out of date for new riders alone; T-3550: only the kinds of day the hour starting at `epoch` and the next read
    /// (`Boarding::ensure_hours_some`), what the drawn loads wait for. True if more such accounts are left.
    pub fn boarding_step_hours(&mut self, max_lines: u32, epoch: f64) -> bool {
        self.boarding.ensure_hours_some(&self.w.net, &self.w.svc, max_lines as usize, &[epoch, epoch + 3600.0])
    }
    /// Lines whose account was worked out again since the last call.
    pub fn boarding_redone(&mut self) -> u32 {
        self.boarding.take_redone() as u32
    }

    /// Make the network empty and put it in a frame (`frame_kind` numbers: 0 legacy, 1 conic, 2
    /// Mercator, `frame.rs`). False, changing nothing, if anything is drawn or the kind is not
    /// known: a network's metres cannot be
    /// reinterpreted, only converted (`convert_save_frame`).
    pub fn set_empty_frame(&mut self, kind: u8) -> bool {
        let n = &self.w.net;
        if (0..n.node_count() as u32).any(|i| n.node_ok(i)) || (0..n.line_count() as u32).any(|l| n.line_ok(l)) || n.buildings.iter().any(Option::is_some) {
            return false;
        }
        let Some(kind) = FrameKind::from_u8(kind) else { return false };
        let mut net = Network::new_in(kind, n.origin_lon, n.origin_lat, n.right_hand);
        std::mem::swap(&mut net.water_mask, &mut self.w.net.water_mask);
        net.time_zones = self.w.net.time_zones.clone();
        net.terrain = self.w.net.terrain.clone();
        net.roads = self.w.net.roads.clone();
        net.streets = self.w.net.streets.clone();
        self.w = TrackWorld::new(net);
        self.placed_turnbacks.clear();
        self.crossover_offer = None;
        self.touched.everything();
        self.kept.everything();
        self.rebuild_water();
        true
    }

    /// T-3297: the running side of an empty network (a new game's). False, changing nothing, once
    /// anything is drawn: what a player laid for one side (flyovers, single track joined to one
    /// track) is wrong on the other.
    pub fn set_right_hand(&mut self, right_hand: bool) -> bool {
        let n = &self.w.net;
        if (0..n.node_count() as u32).any(|i| n.node_ok(i)) || (0..n.line_count() as u32).any(|l| n.line_ok(l)) {
            return false;
        }
        self.w.net.right_hand = right_hand;
        true
    }
    /// T-3297: true when trains keep right (the saved running side).
    pub fn right_hand(&self) -> bool {
        self.w.net.right_hand
    }

    /// Each region's local time (T-309, `localtime.rs`): the game clock's UTC offset (h), the
    /// reach of a zone's centre (m), then per registered zone its centre's lon, lat and UTC offset
    /// (h). Kept across loads; every line's periods follow it from now.
    pub fn set_time_zones(&mut self, table: &[f64]) {
        self.w.net.time_zones = super::localtime::TimeZones::from_table(table);
        self.w.svc.reshift(&self.w.net);
        self.w.retime();
    }
    /// Seconds a line's local time runs ahead of the game clock (T-309); 0 for no such line.
    pub fn line_shift(&self, line: u32) -> f64 {
        self.svc_line(line).map_or(0.0, |s| s.shift)
    }
    /// The local times the running lines run on, seconds ahead of the game clock, each once,
    /// ascending (T-309: money settles each one's hours by its own periods).
    pub fn running_shifts(&self) -> Vec<f64> {
        let mut v: Vec<f64> = self.w.svc.lines.iter().filter(|s| s.running).map(|s| s.shift).collect();
        v.sort_by(f64::total_cmp);
        v.dedup();
        v
    }

    /// The frame of the loaded network: 0 legacy equirectangular, 1 the Northeast conic (T-125),
    /// 2 the Mercator world (T-306).
    pub fn frame_kind(&self) -> u8 {
        self.w.net.frame_kind as u8
    }
    /// The frame's origin: [lon, lat] in degrees.
    pub fn frame_origin(&self) -> Vec<f64> {
        vec![self.w.net.origin_lon, self.w.net.origin_lat]
    }


    /// Reset coverage before installing the region's pack rasters (the world's coarse water stays).
    pub fn clear_water(&mut self) {
        self.rasters.clear();
        let set = self.mask_set();
        self.w.net.set_water_mask(Box::new(set));
        self.reload_paid();
    }

    /// Append a pack raster transformed into the fixed network frame by an offset and scale
    /// (the legacy frame only; `add_pack_water` serves every frame).
    pub fn append_water(&mut self, cell: f64, x0: f64, y0: f64, w: u32, h: u32, row: &[u32], xs: &[u16], offset_x: f64, offset_y: f64, scale_x: f64, scale_y: f64) {
        assert!(scale_x.is_finite() && scale_x > 0.0 && scale_y.is_finite() && scale_y > 0.0);
        let m = TransformedMask {
            mask: Arc::new(RunMask::pack(cell, x0, y0, w, h, row.to_vec(), xs.to_vec())),
            offset: [offset_x, offset_y], scale: [scale_x, scale_y],
        };
        let previous = std::mem::replace(&mut self.w.net.water_mask, Box::new(NoWater));
        self.w.net.set_water_mask(Box::new(UnionMask(previous, Box::new(m))));
        self.reload_paid();
    }

    /// Add a pack's water raster (T-125). `pack_lon`, `pack_lat` are the origin of the pack's own
    /// equirectangular frame, in which the raster's grid is laid out. The mask follows the loaded
    /// network's frame and is rebuilt when a save in another frame is loaded.
    pub fn add_pack_water(&mut self, cell: f64, x0: f64, y0: f64, w: u32, h: u32, row: &[u32], xs: &[u16], pack_lon: f64, pack_lat: f64) {
        let mask = Arc::new(RunMask::pack(cell, x0, y0, w, h, row.to_vec(), xs.to_vec()));
        let seen = pack_mask_in(self.w.net.frame(), &mask, pack_lon, pack_lat);
        let b = seen.1;
        self.rasters.push(PackWater { mask, lon: pack_lon, lat: pack_lat, seen });
        let set = self.mask_set();
        self.w.net.add_water(Box::new(set), b);
    }

    /// `index.bin` of the terrain blocks (T-2901, `cost::BlockIndex`): which blocks have a file. False
    /// if the bytes are not one.
    pub fn set_terrain_index(&mut self, bytes: &[u8]) -> bool {
        let Some(i) = BlockIndex::decode(bytes) else { return false };
        self.w.net.terrain.set_index(i);
        true
    }

    /// `[west, south, east, north]` degrees of a block in the network frame, with a margin the sampled
    /// curve never leaves.
    fn terrain_box(&self, [w, s, e, n]: [f64; 4]) -> [f64; 4] {
        let frame = self.w.net.frame();
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        const STEPS: usize = 32;
        for i in 0..=STEPS {
            let t = i as f64 / STEPS as f64;
            let (lon, lat) = (w + (e - w) * t, s + (n - s) * t);
            for (lo, la) in [(lon, s), (lon, n), (w, lat), (e, lat)] {
                let (x, y) = frame.from_lonlat(lo, la);
                b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
            }
        }
        // the boundary's sampled curve bows inward by far less than this between samples
        let m = 0.01 * (b[2] - b[0]).max(b[3] - b[1]) + 1000.0;
        [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
    }

    /// Add a terrain block (T-1270, T-2901: a `.terrain` file's bytes, `cost::ClassGrid`, inside one
    /// degree block): the blueprint and built track it reaches is priced again. False if the bytes are
    /// not one.
    pub fn add_terrain(&mut self, bytes: &[u8]) -> bool {
        let Some(g) = ClassGrid::decode(bytes) else { return false };
        let [w, s, e, n] = g.bounds();
        if e > w.floor() + 1.0 + 1e-9 || n > s.floor() + 1.0 + 1e-9 {
            return false;
        }
        let b = self.terrain_box([w, s, e, n]);
        self.w.net.add_terrain(Arc::new(g), b);
        true
    }

    /// Take a terrain block out of the model, to free its memory (T-2901). False if an edge reaches
    /// into it: it stays, so the edge prices the same at its next re-derive.
    pub fn drop_terrain(&mut self, key: i32) -> bool {
        let (la, lo) = (key.div_euclid(360) - 90, key.rem_euclid(360) - 180);
        let b = self.terrain_box([lo as f64, la as f64, lo as f64 + 1.0, la as f64 + 1.0]);
        self.w.net.drop_terrain(key, b)
    }

    /// The blocks asked for by a price since the last call and not installed, by `cost::block_key`;
    /// nothing until the index is in.
    pub fn take_terrain_wanted(&self) -> Vec<i32> {
        self.w.net.terrain.take_wanted()
    }

    /// The blocks with a file under the live edges, only the blueprint's with `blueprint` (T-2901: what
    /// Construct must have).
    pub fn terrain_blocks_under(&self, blueprint: bool) -> Vec<i32> {
        self.w.net.terrain_blocks_under(blueprint)
    }

    /// Add a pack's street speeds (T-1577, `streets::StreetGrid::from_zones`): a bus runs at its
    /// share of the car's street speed where zones say so, and the bus lines are timed again. The
    /// arrays are the pack's (`pop`, `jobs`, `zone` per cell; `zone_gx`, `zone_gy`, `zone_size`
    /// (or none), `zone_cells9` per zone), its grid from `gravity` in the header, and its origin.
    /// -1 if they do not fit each other, else how many bus lines were timed again: T-4155, only those whose route
    /// meets the new speeds (all of them with the first speeds, which every bus samples from then on).
    #[allow(clippy::too_many_arguments)]
    pub fn add_pack_streets(&mut self, zone_m: f64, x0: f64, y0: f64, w: u32, h: u32, pop: &[f32], jobs: &[f32], zone: &[u32], gx: &[u16], gy: &[u16], size: &[u8], cells9: &[u32], pack_lon: f64, pack_lat: f64) -> i32 {
        let Some(g) = StreetGrid::from_zones(zone_m, x0, y0, w, h, pop, jobs, zone, gx, gy, size, cells9, pack_lon, pack_lat) else { return -1 };
        let area = (!self.w.net.streets.is_empty()).then(|| g.lonlat_box());
        // T-4272: the bus lines are settled again, so what answered edits owe is worked out and paid first, as for a reload
        self.pay_owed();
        self.w.net.streets.grids.push(Arc::new(g));
        self.w.rework_buses(area) as i32
    }

    /// T-3913: the in-town squares of the street speeds last added (`add_pack_streets`), as polygons for the bus tool's
    /// road hint (`streets::StreetGrid::town_outline` has the layout).
    pub fn last_town_outline(&self) -> Vec<f64> {
        self.w.net.streets.last_town_outline()
    }

    /// Metres of the last route or edge preview in each terrain class where it is charged (flat,
    /// rolling, hilly, mountain; T-1270) and over water (T-1887), then the roads it crosses at
    /// ground level, weighted, and their price, US$M (T-1929), for the track tool's tag.
    pub fn preview_ground(&self) -> Vec<f64> {
        self.preview_ground.to_vec()
    }

    /// Add a zoom 14 road tile (T-1929, `roads::RoadTile::new`: `pts` x, y pairs in units of
    /// `extent` across the tile, line `i` from point `starts[i]`, weighted `weights[i]`): the
    /// blueprint and built track it reaches is priced again. A tile already in is kept as it is.
    pub fn add_road_tile(&mut self, tx: u32, ty: u32, extent: f64, pts: &[i32], starts: &[u32], weights: &[u8]) -> bool {
        let key = Roads::key(tx, ty);
        if self.w.net.roads.tiles.contains_key(&key) || tx >= roads::TILES || ty >= roads::TILES {
            return false;
        }
        let tile = Arc::new(RoadTile::new(extent, pts, starts, weights));
        let [w, s, e, n] = roads::tile_bounds(tx, ty);
        let frame = self.w.net.frame();
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for (lon, lat) in [(w, s), (w, n), (e, s), (e, n), (0.5 * (w + e), s), (0.5 * (w + e), n)] {
            let (x, y) = frame.from_lonlat(lon, lat);
            b = [b[0].min(x), b[1].min(y), b[2].max(x), b[3].max(y)];
        }
        let m = 100.0;
        self.w.net.add_roads(key, tile, [b[0] - m, b[1] - m, b[2] + m, b[3] + m]);
        true
    }

    /// Install the world's coarse water mask (T-1285, a `world.water` file's bytes,
    /// `cost::WorldWater`): every edge's water and price is worked out again. False if the bytes are
    /// not one.
    pub fn add_world_water(&mut self, bytes: &[u8]) -> bool {
        let Some(m) = WorldWater::decode(bytes) else { return false };
        self.world_water = Some(Arc::new(m));
        let set = self.mask_set();
        self.w.net.add_water(Box::new(set), [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY]);
        true
    }

    fn mask_set(&self) -> MaskSet {
        self.mask_set_in(self.w.net.frame())
    }
    fn mask_set_in(&self, frame: super::frame::Frame) -> MaskSet {
        MaskSet {
            rasters: self.rasters.iter().map(|r| r.seen.clone()).collect(),
            world: self.world_water.as_ref().map(|m| Arc::new(WorldWater { mask: m.clone(), frame }) as Arc<dyn WaterMask>),
        }
    }

    /// T-3647: the save level (the game header's `level`) of the player's game the next `load` opens, so a game
    /// saved before 0.4 keeps the way its single track ran then (`Network::pin_station_runs`). Taken by that load.
    pub fn set_load_level(&mut self, level: u32) {
        self.load_level = level;
    }

    /// T-3691, T-4711: the app's setting for track levels, as the highest level up or down its level buttons offer
    /// (3, 5 or `MAX_LEVEL`): the game's own tools may go there too.
    pub fn set_level_reach(&mut self, reach: i8) {
        self.level_reach = reach.clamp(BASE_REACH, MAX_LEVEL);
    }

    /// Replace the network with a saved one. False if the bytes are not a save.
    pub fn load(&mut self, bytes: &[u8]) -> bool {
        let level = std::mem::replace(&mut self.load_level, save::LEVEL);
        let (bytes, eras) = split_eras(bytes);
        match save::decode_at(bytes, level) {
            Ok(mut net) => {
                // saves made from a real network before T-1442 carry its untidy names
                super::names::tidy_network(&mut net);
                // T-3234: the masks in the save's frame, set before its one derive (set after it,
                // they would derive and settle the whole network again)
                let water = !self.rasters.is_empty() || self.world_water.is_some();
                if water {
                    let frame = net.frame();
                    for r in &mut self.rasters {
                        r.seen = pack_mask_in(frame, &r.mask, r.lon, r.lat);
                    }
                    net.set_water_mask(Box::new(self.mask_set_in(frame)));
                } else {
                    std::mem::swap(&mut net.water_mask, &mut self.w.net.water_mask);
                }
                net.time_zones = self.w.net.time_zones.clone();
                net.terrain = self.w.net.terrain.clone();
                net.roads = self.w.net.roads.clone();
                net.streets = self.w.net.streets.clone();
                // T-3750: names those saves gave buildings are copies of a station's name, the typed
                // ones not told apart: each building then shows its complex's name
                if level <= save::OLD_BUILDING_NAMES {
                    for b in net.buildings.iter_mut().flatten() {
                        b.name.clear();
                    }
                }
                // T-3961: a save from before stations were anchors has its station nodes joined into anchors
                self.w = TrackWorld::loaded(net, level <= save::OLD_NODE_STATIONS);
                self.touched.everything();
                self.kept.everything();
                self.old_names = level <= save::OLD_BOUND_NAMES;
                // (a station pinned two-way may now want its passing loop, T-3971: laid by the reload)
                if level <= save::OLD_STATION_WAYS && self.w.net.pin_station_runs() {
                    self.w.reload_with(false, true);
                }
                if reroute_against_ways(&mut self.w.net) | stop_every_pass(&mut self.w.net) | legs::straighten_legs(&mut self.w.net) {
                    self.w.reload();
                }
                // T-2669: the last game's lines' prices are not this one's; the app sends them again
                self.run_factor.clear();
                self.placed_turnbacks.clear();
        self.crossover_offer = None;
                // lines saved at a frequency, not trains, are given trains (T-1146), and derived
                // again with them
                if self.w.allocate_unallocated() && water {
                    self.w.reload();
                }
                // T-4080: the kept bus stops no bus stop took are forgotten; none holds a stop, so nothing moves
                if self.w.net.keep_ids().next().is_some() {
                    let taken: Vec<u32> = self.w.svc.lines.iter().filter_map(|l| l.bus.as_ref()).flat_map(|p| p.stops.iter().filter_map(|s| s.keep)).collect();
                    let left = self.w.net.drop_keeps_except(&taken);
                    // a bare one held a stop: its line's stops are placed again without it
                    if !left.is_empty() {
                        self.w.reload();
                    }
                }
                // a save made while trains changed over loads with them where they were (T-1071)
                if let Some((e, phases, wide, hours)) = eras {
                    if self.w.svc.decode_eras(e, phases, wide, hours).is_err() {
                        self.w.svc.eras.clear();
                        self.w.svc.shifts.clear();
                    }
                }
                true
            }
            Err(_) => false,
        }
    }

    /// The save's bytes in another frame (`frame_kind` numbers), see `save::convert_frame`. Empty if
    /// the bytes are not a save.
    pub fn convert_save_frame(bytes: &[u8], kind: u8) -> Vec<u8> {
        let Some(to) = FrameKind::from_u8(kind) else { return vec![] };
        save::convert_frame(bytes, to).unwrap_or_default()
    }
    /// T-1826: how much of a save's network bytes this build does not read (`save::decode_read`,
    /// with a trailing eras tail it does not know counted too); 0 if it reads them all or they do
    /// not decode (the load says so).
    pub fn save_unread(bytes: &[u8]) -> u32 {
        let (bytes, _) = split_eras(bytes);
        save::decode_read(bytes).map_or(0, |(_, n)| n as u32)
    }
    /// T-1826: the save level this build writes and reads up to (`save::LEVEL`).
    pub fn save_level() -> u32 {
        save::LEVEL
    }
    /// A save's node and curve points, x, y flat, read without deriving it (T-737: the clock worker
    /// fetches the water masks they fall in before the one real load). Empty if it does not decode.
    pub fn save_points(bytes: &[u8]) -> Vec<f64> {
        let Ok(net) = save::decode(bytes) else { return vec![] };
        let mut out = Vec::with_capacity(2 * (net.node_x.len() + net.pis.data.len()));
        for (i, &alive) in net.node_alive.iter().enumerate() {
            if alive {
                out.extend([net.node_x[i], net.node_y[i]]);
            }
        }
        for (e, &alive) in net.edge_alive.iter().enumerate() {
            if alive {
                for p in net.pis.get(net.edge_pis[e]) {
                    out.extend([p.x, p.y]);
                }
            }
        }
        out
    }
    /// T-4193: a save's bus routes' points, x, y flat, read without deriving it, as `bus_route` gives them once loaded:
    /// the clock worker puts the street speeds they meet in before the one real load, so it times its buses on them
    /// and settles once. Empty if it does not decode or has no bus line.
    pub fn save_bus_points(bytes: &[u8]) -> Vec<f64> {
        let Ok(net) = save::decode(split_eras(bytes).0) else { return vec![] };
        let mut out = vec![];
        for l in net.bus_lines() {
            if let Some(r) = &net.line_bus[l as usize] {
                out.extend(r.points.iter().flat_map(|p| [p[0], p[1]]));
            }
        }
        out
    }
    /// T-889: a save's built stations as `nodes_info` lists them, read without deriving it: the
    /// frame (kind, origin lon, lat), then x, y per station in node order. The demand pool opens the
    /// zones they reach while the clock worker works the network out. Empty if it does not decode.
    pub fn save_stations(bytes: &[u8]) -> Vec<f64> {
        let Ok(net) = save::decode(bytes) else { return vec![] };
        let mut out = vec![net.frame_kind as u8 as f64, net.origin_lon, net.origin_lat];
        for k in 0..net.node_count() as u32 {
            let i = k as usize;
            if net.node_ok(k) && net.platform_len(i as u32) > 0 && net.station_built(i as u32) {
                out.extend([net.node_x[i], net.node_y[i]]);
            }
        }
        out
    }
    /// T-2871: the game day, set by the clock worker before each edit: what is constructed now is
    /// dated with it.
    pub fn set_game_day(&mut self, day: u32) {
        self.w.net.today = day.min(1 << 30) + 2;
    }
    /// T-2871: per edge id, the game day it was first constructed; -1 built before recording
    /// began, -2 not constructed. `station_built_days` per node id and `line_built_days` per
    /// line id likewise (a line: the day it was added, a bus or ferry line its route constructed).
    pub fn edge_built_days(&self) -> Vec<i32> {
        built_days(&self.w.net.edge_day)
    }
    pub fn station_built_days(&self) -> Vec<i32> {
        built_days(&self.w.net.station_days())
    }
    pub fn line_built_days(&self) -> Vec<i32> {
        built_days(&self.w.net.line_day)
    }
    /// T-4457: whether a model opened from `save` has this one's node, edge and line ids and hands out the same new ones:
    /// no id is free below the highest one in use (a save renumbers densely; the free ones past it are handed out lowest
    /// first, as the opened model appends).
    pub fn save_keeps_ids(&self) -> bool {
        fn prefix(count: usize, ok: impl Fn(u32) -> bool) -> bool {
            let mut gap = false;
            for i in 0..count as u32 {
                if !ok(i) {
                    gap = true;
                } else if gap {
                    return false;
                }
            }
            true
        }
        let n = &self.w.net;
        prefix(n.node_count(), |i| n.node_ok(i)) && prefix(n.edge_count(), |i| n.edge_ok(i)) && prefix(n.line_count(), |i| n.line_ok(i))
    }
    pub fn save(&self) -> Vec<u8> {
        let mut out = save::encode(&self.w.net);
        let eras = self.w.svc.encode_eras(&self.w.net);
        if !eras.is_empty() {
            let n = eras.len() as u32;
            out.extend(eras);
            out.extend(n.to_le_bytes());
            out.extend_from_slice(if self.w.svc.eras_hours(&self.w.net) { ERAS_TAG_4 } else if self.w.svc.eras_wide(&self.w.net) { ERAS_TAG_3 } else { ERAS_TAG });
        }
        out
    }
}

// The rest of `TrackApi`'s exports, by area.
mod money;
mod edits;
mod draw;
mod across;
mod layout;
mod flyover;
use draw::Ramp;
mod beside;
mod crossings;
mod crossovers;
mod links;
mod oneway;
mod purpose;
mod limits;
mod flip;
mod rebuild;
mod lines;
mod gap;
mod snapshot;
mod runrows;
mod demand;
mod stopchip;
mod standin;
mod platpic;
mod joins;
mod service;
mod upgrades;
mod related;
mod bus;
mod keeps;
mod ferry;
mod buildings;
mod twin;
mod onetrack;
mod legs;
mod touched;
mod kept;
mod copy;
mod trip_memo;
mod platforms;
mod vias;

/// What buying the cars the running lines need beyond `fleet` costs, US$M.
fn trains_to_buy(w: &TrackWorld, fleet: [u32; FLEETS]) -> f64 {
    let need = cars_needed(w);
    (0..FLEETS).map(|k| need[k].saturating_sub(fleet[k]) as f64 * CAR_PRICES[k]).sum()
}

/// An edge's vertices: its a node, its PIs, its b node; `moved` puts one node somewhere else.
fn vertices_of(net: &Network, d: &EdgeData, moved: &[(u32, f64, f64)]) -> Vec<Pi> {
    let at = |n: u32| -> Pi {
        let i = n as usize;
        match moved.iter().find(|m| m.0 == n) {
            Some(&(_, x, y)) => Pi::new(x, y, 0.0, net.node_level[i]),
            None => Pi::new(net.node_x[i], net.node_y[i], 0.0, net.node_level[i]),
        }
    };
    let mut v = vec![at(d.a)];
    v.extend_from_slice(&d.pis);
    v.push(at(d.b));
    v
}

/// A radius the edit itself sets (`set(pi index, pi)`) that its legs have no room for is stored
/// as the widest that fits (T-1895), as the fit draws it. Any other set radius is kept as it is: a
/// most, narrowed by the fit while the legs are short and wide again once they have room (T-1898;
/// going back to auto capped it at 160 km/h).
fn narrow_set_radii(net: &Network, d: &mut EdgeData, moved: &[(u32, f64, f64)], set: &dyn Fn(usize, &Pi) -> bool) {
    let verts = vertices_of(net, d, moved);
    let f = net.fit(&verts);
    for &j in &f.clamped {
        let p = &mut d.pis[j - 1];
        if set(j - 1, p) {
            p.radius = ((f.radius[j] / QUANT) * (1.0 - 1e-9)).floor() * QUANT;
        }
    }
}

/// T-4701: the design radius corners an edit lays or moves on track of `kind` are laid out for: the
/// drawing tool's target speed (`set_design_speed`) when the tool lays that kind of rail track, else
/// the kind's own top speed. A later fit caps an auto corner at `R_CAP`, so high-speed track edited
/// while the tool is on ordinary track would otherwise come back held to 160 km/h at its corners.
pub(super) fn edit_cap(route_cap: f64, route_hsr: bool, kind: TrackKind) -> f64 {
    if kind.spec().family != 0 || kind.is_hsr() == route_hsr { route_cap } else { design_radius(kind.spec().v_cap_kmh) }
}

/// T-1898: the auto corners of `d` at PI indices `made` (ones an edit placed or moved) laid out for
/// the design radius `cap`, as drawing lays its own (`design_radii`): wider than `R_CAP` where they
/// have room, set to it.
fn design_corners(net: &Network, d: &mut EdgeData, moved: &[(u32, f64, f64)], made: &[usize], cap: f64) {
    // T-3121: under 160 too, never under the kind's smallest curve
    let cap = cap.max(d.kind.spec().min_radius);
    if cap == R_CAP || made.is_empty() {
        return;
    }
    let mut verts = vertices_of(net, d, moved);
    let at: Vec<usize> = made.iter().map(|k| k + 1).collect();
    design_radii(&mut verts, &at, cap, net.frame().scaled());
    for &k in made {
        d.pis[k].radius = verts[k + 1].radius;
    }
}

/// Per vertex of a fitted alignment: x, y (the middle of its curve, or the vertex where it has
/// none), radius used (0 = no curve), speed limit km/h (`vertex_kmh`; `old` as `geom::limits`).
fn vertex_rows(f: &geom::Fit, verts: &[Pi], out: &mut Vec<f64>, cap: f64, old: bool) {
    let ramps: Vec<(f64, f64, f64)> = geom::ramp_limits(&f.vert, old).collect();
    for (i, v) in verts.iter().enumerate() {
        let rad = f.radius.get(i).copied().unwrap_or(0.0);
        let (x, y) = if rad > 0.0 && !f.pieces.is_empty() { let (x, y, _) = geom::pos_at(&f.pieces, f.vert_s[i]); (x, y) } else { (v.x, v.y) };
        out.extend([x, y, rad, vertex_kmh(f, i, cap, &ramps)]);
    }
}

/// The speed limit at the middle of vertex `i`'s curve in fit `f`, km/h, as trains run it: the
/// lowest of its curve, `cap` (m/s) and (T-4349) a ramp there (`ramps`: `geom::ramp_limits`). A
/// vertex with no curve, or (T-3883) one too slight to limit speed (`MIN_TURN`), has the cap.
fn vertex_kmh(f: &geom::Fit, i: usize, cap: f64, ramps: &[(f64, f64, f64)]) -> f64 {
    let rad = f.radius.get(i).copied().unwrap_or(0.0);
    let slight = f.pieces.iter().zip(&f.piece_at_vertex).any(|(p, &at)| at as usize == i && p.k != 0.0 && p.turn() < MIN_TURN);
    let v = if rad > 0.0 && !slight { (A_LAT * rad).sqrt().min(cap) } else { cap };
    let s = f.vert_s.get(i).copied().unwrap_or(f64::NAN);
    ramps.iter().filter(|r| r.0 <= s && s <= r.1).fold(v, |v, r| v.min(r.2)) * 3.6
}

/// Hops already searched while trying stops (T-237): `(from, to, how the train arrived at from, the side it is to
/// arrive on (None for any), tram)` to `Network::find_hop`'s answer. Valid for one state of the network. `tram`:
/// the stops tried are a tram line's even where they hold no tram stop themselves (part of the
/// line's stops, T-3889).
#[derive(Default)]
pub(super) struct HopMemo {
    hops: HashMap<HopKey, Option<(Vec<PathEntry>, u8)>>,
    tram: bool,
    searches: Option<StopSearches>,
}

/// (T-4772: with the line's platform picks at the hop's ends, `platgoal::HopEnds`)
type HopKey = (u32, u32, Arrived, Option<u8>, bool, HopEnds);
type SearchKey = (u32, Arrived, bool, [Option<u8>; 2], Option<u32>);

/// T-4255: cap retained `PathTree` arrays during a stop-marker scan so track-worker WASM linear
/// memory stays within the edit-speed memory budget on small devices (8 MiB vs PR 29's 32 MiB).
const STOP_TREE_BUDGET: usize = 8 * 1024 * 1024;

/// A marker scan asks many destinations of the same origin. Keep those trees for the
/// line's stops across candidates, and the current candidate's trees only while it is tried.
struct StopSearches {
    stops: HashSet<u32>,
    line: HashMap<SearchKey, PathTree>,
    candidate: u32,
    local: HashMap<SearchKey, PathTree>,
    line_limit: usize,
}

impl StopSearches {
    fn find(&mut self, net: &Network, (from, to, arrived, want, tram, ends): HopKey) -> Option<(Vec<PathEntry>, u8)> {
        // (T-4929: a hop through waypoints is no first arrival from `from`)
        if ends.vias[0].is_some() {
            return net.find_hop(from, to, arrived, want, tram, ends);
        }
        let key = (from, arrived, tram, ends.from, ends.line);
        if let Some(tree) = self.line.get(&key) {
            return tree.path(net, to, want, ends.to);
        }
        if from == self.candidate {
            return self.local.entry(key).or_insert_with(|| net.path_tree(from, arrived, tram, ends.from, ends.line)).path(net, to, want, ends.to);
        }
        if self.line.len() < self.line_limit && self.stops.contains(&from) {
            let tree = net.path_tree(from, arrived, tram, ends.from, ends.line);
            let path = tree.path(net, to, want, ends.to);
            self.line.insert(key, tree);
            return path;
        }
        net.find_hop(from, to, arrived, want, tram, ends)
    }
}

impl HopMemo {
    pub(super) fn new() -> Self {
        Self::default()
    }
    /// For a tram line's stops (`tram`) or a train line's.
    pub(super) fn of(tram: bool) -> Self {
        Self { tram, ..Self::default() }
    }

    fn for_stop_scan(net: &Network, stops: &[u32]) -> Self {
        Self::for_stop_scan_budget(net, stops, STOP_TREE_BUDGET)
    }

    fn for_stop_scan_budget(net: &Network, stops: &[u32], budget: usize) -> Self {
        // Allow for the candidate's six combinations of arrival side and tram access.
        const LOCAL_TREES: usize = 6;
        let bytes_per_tree = (2 * net.edge_count() + 3 * net.node_count()) * std::mem::size_of::<u32>();
        let line_limit = (budget / bytes_per_tree.max(1)).saturating_sub(LOCAL_TREES);
        let searches = (stops.len() > 2 && line_limit > 0).then(|| StopSearches {
            stops: stops.iter().copied().collect(),
            line: HashMap::new(),
            candidate: u32::MAX,
            local: HashMap::new(),
            line_limit,
        });
        Self { searches, ..Self::default() }
    }

    fn try_station(&mut self, station: u32) {
        if let Some(searches) = self.searches.as_mut() {
            searches.candidate = station;
            searches.local.clear();
        }
    }

    fn hop(&mut self, net: &Network, key: HopKey) -> Option<&(Vec<PathEntry>, u8)> {
        let searches = &mut self.searches;
        self.hops.entry(key).or_insert_with(|| {
            if let Some(searches) = searches {
                searches.find(net, key)
            } else {
                let (from, to, arrived, want, tram, ends) = key;
                net.find_hop(from, to, arrived, want, tram, ends)
            }
        }).as_ref()
    }
    /// Whether `stops` route as a tram line's.
    fn tram_for(&self, net: &Network, stops: &[u32]) -> bool {
        self.tram || net.stops_tram(stops)
    }
}

/// `Network::route`, with each hop's search kept in `memo`: the same answer, but trying a stop in
/// every slot searches each hop once. A loop's closing hop takes the side that carries on round
/// (T-798) when that is worth it (`Network::carry_worth`), as `route` does.
fn route_memo(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<Vec<PathEntry>> {
    if stops.iter().any(|&s| !net.node_ok(s) || net.platform_len(s) == 0) {
        return None;
    }
    let tram = memo.tram_for(net, stops);
    if let Some(p) = net.route_legs_with(stops, rules, |s| route_plain_memo(net, s, memo, rules, tram)) {
        return Some(p);
    }
    route_plain_memo(net, stops, memo, rules, tram)
}

fn route_plain_memo(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules, tram: bool) -> Option<Vec<PathEntry>> {
    // T-4929: each waypoint on a hop of these stops, as `Network::route_hops_plain_t`
    let vias = net.hop_vias(stops, rules.vias);
    let rules = StopRules { vias: &vias, ..rules };
    let mut path = vec![];
    let closes = stops.len() >= 3 && stops[0] == stops[stops.len() - 1];
    for (k, w) in stops.windows(2).enumerate() {
        let arrived = Arrived::after(&path);
        let ends = HopEnds::of(rules, w[0], w[1], path.is_empty());
        let want = if closes && k + 2 == stops.len() { net.carry_on_side(&path) } else { None };
        let hop = if let Some(side) = want {
            // T-4772: the closing hop arrives on the platform the loop leaves from (`Network::closing_hop`)
            let mut close = ends;
            if let Some(p) = path.first().and_then(|&f| net.close_place(w[1], side, f)) {
                close.to[side as usize] = Some(p);
            }
            let (kc, kp) = ((w[0], w[1], arrived, want, tram, close), (w[0], w[1], arrived, None, tram, ends));
            memo.hop(net, kc);
            memo.hop(net, kp);
            let carry = memo.hops[&kc].as_ref().filter(|c| c.0.last().map_or(true, |&l| net.closes_on_track(path[0], l)));
            match (carry, memo.hops[&kp].as_ref()) {
                (Some(carry), Some(plain)) if net.carry_worth(&path, &carry.0, &plain.0) => Some(carry),
                (carry, plain) => plain.or(carry),
            }
        } else {
            memo.hop(net, (w[0], w[1], arrived, None, tram, ends))
        };
        let (p, _) = hop?;
        path.extend_from_slice(p);
    }
    Some(path)
}

/// Whether a line's stops are a loop's (T-798): its last stop is its first.
fn closed(stops: &[u32]) -> bool {
    stops.len() >= 3 && stops[0] == stops[stops.len() - 1]
}

/// The path a line would take closed into a circle at its first stop (T-798), when track leads
/// round from its last stop without turning back there (a train that has to go back the way it
/// came makes no loop). A closing that turns back at the first stop, or runs back over the line's
/// own track (past its stations without stopping), is not offered: a loop at an end is `turns`
/// (T-3021).
fn close_path(net: &Network, line: u32, memo: &mut HopMemo) -> Option<Vec<PathEntry>> {
    let stops = net.line_stops(line);
    if stops.len() < 2 || closed(stops) || stops.len() == 2 && stops[0] == stops[1] {
        return None;
    }
    let mut s = stops.to_vec();
    s.push(stops[0]);
    let path = route_memo(net, &s, memo, net.line_rules(line).with_ones(&[]))?;
    let open = net.line_path(line);
    let back_over = path.len() < open.len() || path[open.len()..].iter().any(|&p| open.iter().any(|&q| path_edge(q) == path_edge(p)));
    (!back_over && net.path_reversals(&path).len() == net.path_reversals(open).len() && net.loop_kind(&s, &path) == LoopKind::Circle).then_some(path)
}

/// T-3021: a line's end turned round a loop of track: the line's new stops and path, and the stop
/// before the branch, whose marker offers it.
#[derive(Debug, PartialEq)]
struct Turn {
    stops: Vec<u32>,
    path: Vec<PathEntry>,
    branch: u32,
}

/// A path's node list, `path.len() + 1` nodes.
fn nodes_of(net: &Network, path: &[PathEntry]) -> Vec<u32> {
    path.first().map_or(vec![], |&f| std::iter::once(net.path_nodes(f).0).chain(path.iter().map(|&p| net.path_nodes(p).1)).collect())
}

/// A rough round trip of `line` run over `stops` and `path` (track time, dwells, turnarounds; a
/// loop one way), to compare a turn with what it replaces.
fn round_guess(net: &Network, line: u32, stops: &[u32], path: &[PathEntry]) -> f64 {
    let t: f64 = path.iter().map(|&p| net.entry_time(p)).sum();
    let (dwell, turn) = (net.line_dwell[line as usize] as f64, net.line_turn[line as usize] as f64);
    let n = stops.len() as f64;
    let rev = net.path_reversals(path).len() as f64 * turn;
    match net.loop_kind(stops, path) {
        LoopKind::None => 2.0 * (t + (n - 2.0).max(0.0) * dwell + rev + turn),
        LoopKind::Balloon => t + (n - 2.0) * dwell + rev + turn,
        LoopKind::Circle => t + (n - 1.0) * dwell + rev,
    }
}

/// How much longer a turn's round trip may be than the line's now (T-3021).
fn turn_allowance(old: f64) -> f64 {
    (0.1 * old).max(TURN_SLACK_S)
}

/// The open line `stops`/`path` turned round a loop past its last stop: out to the end, round the
/// loop, and back over the stops before the point it rejoins, closing at the first stop.
fn turn_last(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], memo: &mut HopMemo) -> Option<Turn> {
    let n = stops.len();
    if n < 2 || path.is_empty() {
        return None;
    }
    let old = round_guess(net, line, stops, path);
    let (_, k) = net.loop_back(path, true, path.len() + 1, old + turn_allowance(old), net.line_tram(line), net.line_rules(line).line)?;
    // (on the stop nodes, a stop may be an anchor; `k` is a piece node)
    let sn = net.stop_nodes_for(path, stops);
    let k = sn.at[k];
    let at = net.match_run(&sn.nodes, stops, &net.stop_turns(&sn, path), net.line_rules(line), &sn.arr)?.0;
    let branch = (0..n).rev().find(|&i| at[i] <= k)?;
    let mut new = stops.to_vec();
    new.extend((0..n - 1).rev().filter(|&i| at[i] <= k).map(|i| stops[i]));
    turned(net, line, new, stops[branch], old, net.path_reversals(path).len(), memo)
}

/// A balloon turned round a loop past its first stop too, a circle: from the first stop after
/// the point it rejoins, round both loops.
fn turn_first(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], memo: &mut HopMemo) -> Option<Turn> {
    let n = stops.len();
    let sn = net.stop_nodes_for(path, stops);
    let at = net.match_run(&sn.nodes, stops, &net.stop_turns(&sn, path), net.line_rules(line).with_ones(&[]), &sn.arr)?.0;
    let old = round_guess(net, line, stops, path);
    let (_, k) = net.loop_back(path, false, sn.path_from(at[open_prefix(stops)]), old + turn_allowance(old), net.line_tram(line), net.line_rules(line).line)?;
    let k = sn.at[k];
    let mut new: Vec<u32> = (1..n).filter(|&i| at[i] > k).map(|i| stops[i]).collect();
    let &first = new.first()?;
    new.push(first);
    turned(net, line, new, first, old, net.path_reversals(path).len(), memo)
}

/// A turn's stops routed, kept when they make a loop with no more reversals than before and a round
/// trip within the allowance; its stops at every pass (`every_pass`).
fn turned(net: &Network, line: u32, stops: Vec<u32>, branch: u32, old: f64, turns: usize, memo: &mut HopMemo) -> Option<Turn> {
    if !closed(&stops) || stops.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }
    let ok = |s: &[u32], path: &[PathEntry]| net.path_reversals(path).len() == turns && net.loop_kind(s, path) != LoopKind::None && round_guess(net, line, s, path) <= old + turn_allowance(old);
    // the closing hop may carry on round a loop at the first stop's end too; if that is too long,
    // the turn alone (a balloon) is offered
    let take = |path: Vec<PathEntry>| {
        let s = every_pass(net, &stops, &path);
        ok(&s, &path).then_some(Turn { stops: s, path, branch })
    };
    let rules = net.line_rules(line).with_ones(&[]);
    route_memo(net, &stops, memo, rules).and_then(take).or_else(|| route_plain_close(net, &stops, memo, rules).and_then(take))
}

/// `route_memo` for a loop's stops with the closing hop the quickest way, turning back at the
/// first stop if that is it.
fn route_plain_close(net: &Network, stops: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<Vec<PathEntry>> {
    let n = stops.len();
    // T-4929: the waypoints of the closing hop are for that hop alone, not for the open part before it
    let vias = net.hop_vias(stops, rules.vias);
    let open: Vec<crate::track::vias::Via> = vias.iter().filter(|v| v.hop != (stops[n - 2], stops[n - 1])).copied().collect();
    let mut path = route_memo(net, &stops[..n - 1], memo, StopRules { vias: &open, ..rules })?;
    let arrived = Arrived::after(&path);
    let tram = memo.tram_for(net, stops);
    let rules = StopRules { vias: &vias, ..rules };
    let hop = memo.hop(net, (stops[n - 2], stops[n - 1], arrived, None, tram, HopEnds::of(rules, stops[n - 2], stops[n - 1], false)))?.0.clone();
    path.extend_from_slice(&hop);
    Some(path)
}

/// The turns a line's ends can take (T-3021): either end of an open line, or the first stop's end
/// of a balloon. Bus and ferry lines take none.
fn turns(net: &Network, line: u32, memo: &mut HopMemo) -> Vec<Turn> {
    memo.tram |= net.line_tram(line);
    if !net.line_ok(line) || net.line_bus.get(line as usize).is_some_and(|b| b.is_some()) || net.line_ferry.get(line as usize).is_some_and(|f| f.is_some()) {
        return vec![];
    }
    let mut out = turns_of(net, line, net.line_stops(line), net.line_path(line), memo);
    if out.len() == 2 && out[0].branch == out[1].branch {
        out.pop();
    }
    out
}

/// `turns` for a line run over `stops` and `path`, each end's.
fn turns_of(net: &Network, line: u32, stops: &[u32], path: &[PathEntry], memo: &mut HopMemo) -> Vec<Turn> {
    if closed(stops) {
        return if net.loop_kind(stops, path) == LoopKind::Balloon { turn_first(net, line, stops, path, memo).into_iter().collect() } else { vec![] };
    }
    let back: Vec<u32> = stops.iter().rev().copied().collect();
    let back_path: Vec<PathEntry> = path.iter().rev().map(|&p| net.reverse_entry(p)).collect();
    let mut out: Vec<Turn> = turn_last(net, line, stops, path, memo).into_iter().collect();
    out.extend(turn_last(net, line, &back, &back_path, memo));
    out
}

/// Where a loop's stops start coming back (T-3021): the least index i whose later stops all come
/// before it too, so `stops[..=i]` is the open line it was turned from (a circle less its closing
/// stop).
fn open_prefix(stops: &[u32]) -> usize {
    (0..stops.len()).find(|&i| stops[i + 1..].iter().all(|s| stops[..=i].contains(s))).unwrap_or(stops.len() - 1)
}

/// The stop of a balloon whose marker turns it back into the open line it was turned from, when
/// turning that line gives this balloon again (T-3021).
fn unturn_branch(net: &Network, line: u32, memo: &mut HopMemo) -> Option<u32> {
    memo.tram |= net.line_tram(line);
    let stops = net.line_stops(line);
    if !closed(stops) || net.line_loop(line) != LoopKind::Balloon {
        return None;
    }
    let open = &stops[..=open_prefix(stops)];
    let path = route_memo(net, open, memo, net.line_rules(line).with_ones(&[]))?;
    let t = turn_last(net, line, open, &path, memo)?;
    (t.stops == stops).then_some(t.branch)
}

/// T-3122: a loop's stops with a stop at every pass of its path over a station it stops at (a
/// turned line's stem out and back, a circle's way back), unless that stop would come straight
/// before or after another at the same station: a turn round a loop with no stop of its own between
/// stops there once. The path is kept. An open line, or stops that do not match the path, come back
/// as they are.
pub(super) fn every_pass(net: &Network, stops: &[u32], path: &[PathEntry]) -> Vec<u32> {
    if !closed(stops) || path.is_empty() {
        return stops.to_vec();
    }
    let sn = net.stop_nodes_for(path, stops);
    let nodes = &sn.nodes;
    let last = nodes.len() - 1;
    let Some(at) = super::net::match_stops(nodes, stops, &net.stop_turns(&sn, path)).filter(|at| at[at.len() - 1] == last) else { return stops.to_vec() };
    // the walk round, closing stop left out: per pass of a stop's station, whether it is a stop now
    let mut walk: Vec<(u32, bool)> = vec![];
    let mut j = 0;
    for (k, &n) in nodes[..last].iter().enumerate() {
        if at[j] == k {
            walk.push((n, true));
            j += 1;
        } else if stops.contains(&n) {
            walk.push((n, false));
        }
    }
    loop {
        let m = walk.len();
        let Some(i) = (0..m).find(|&i| !walk[i].1 && (walk[(i + m - 1) % m].0 == walk[i].0 || walk[(i + 1) % m].0 == walk[i].0)) else { break };
        walk.remove(i);
    }
    let mut out: Vec<u32> = walk.iter().map(|w| w.0).collect();
    out.push(out[0]);
    out
}

/// T-3122: every loop line of a loaded save (derived) stopping at every pass (`every_pass`); a save
/// made before the rule can have a station a turned line stops at only one way. A one-way circle
/// with one branch comes to end there as `set_line` makes it (T-3141). Whether any changed.
fn stop_every_pass(net: &mut Network) -> bool {
    let mut changed = false;
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() {
            continue;
        }
        let stops = every_pass(net, net.line_stops(l), net.line_path(l));
        let mut d = net.line_data(l).unwrap();
        if stops.len() != d.stops.len() || net.branch_end(&d).is_some() {
            d.stops = stops;
            changed |= net.set_line(l, Some(d)).is_ok();
        }
    }
    changed
}

/// T-3672: every rail line of a loaded save whose path runs against the way its track now takes (a
/// save made before a way rule changed: legs that split and join again now run one way) through its
/// same stops by a way that runs, as an edit changing a way moves its lines (`way_reroutes`). A line
/// with no such way is left as it was, broken. Whether any changed.
fn reroute_against_ways(net: &mut Network) -> bool {
    let mut changed = false;
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) || net.line_bus[l as usize].is_some() || net.line_ferry[l as usize].is_some() || net.line_path(l).iter().all(|&p| net.dir_ok(p)) {
            continue;
        }
        let stops = net.line_stops(l).to_vec();
        let once = net.line_runs_once(l);
        let rules = net.line_rules(l);
        let Some(path) = net.route_hops(&stops, rules).ok().filter(|p| !p.is_empty() && (once || net.back_path_of(&stops, p, rules).is_some())) else { continue };
        let mut d = net.line_data(l).unwrap();
        d.path = path;
        changed |= net.set_line(l, Some(d)).is_ok();
    }
    changed
}

/// What a path costs the stop insertion search: its length, and per reversal twice that length, at
/// least `REVERSAL_INSERT_M` (T-1899). Stops that lie along one way through the track then run
/// straight along it unless that way is over three times as long: a flat 5 km let a long way round
/// lose to reversing at a stop, and clicks then built lines that went back and forth.
fn order_cost(net: &Network, path: &[PathEntry]) -> f64 {
    let len: f64 = path.iter().map(|&p| net.entry_len(p)).sum();
    len + net.path_reversals(path).len() as f64 * REVERSAL_INSERT_M.max(2.0 * len)
}

/// The line's stops with `station` inserted where its path costs least (`order_cost`), and that
/// path (`TrackApi::insert_stop`). None if the line is not there.
fn best_insert(net: &Network, line: u32, station: u32, memo: &mut HopMemo) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    best_insert_with(net, line, station, memo, net.line_rules(line))
}

/// `best_insert` with `ones` as the line's one-way stops the player set: a new stop's own, T-4678, is in them when it
/// goes in as a one-way stop, so the slots are priced with it.
fn best_insert_with(net: &Network, line: u32, station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if !net.line_ok(line) {
        return None;
    }
    // T-3565: a line with one-way stations served once orders them by the track
    if !net.line_keeps_order(line) {
        if let Some(r) = legs::insert(net, net.line_stops(line), station, memo, rules) {
            return Some(r);
        }
    }
    let (stops, path) = best_slot(net, net.line_stops(line), station, memo, rules)?;
    Some((every_pass(net, &stops, &path), path))
}

/// `old` with `station` inserted where the path costs least, and that path: every slot tried with
/// the route search `set_stops` uses. Between slots with the same path (a stretch the line runs out
/// and back over), the one whose stops lie closest together along it wins (T-1674), then the end.
/// None if no slot has a route, or it is a stop already.
fn best_slot(net: &Network, old: &[u32], station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if old.contains(&station) {
        return None;
    }
    // T-3348: a station serving one way may go in as another of its group serving one way, which
    // ever runs best (the clicked one first, so it wins a tie); the return run finds its own
    let stations: Vec<u32> = std::iter::once(station).chain(net.way_others(station).into_iter().filter(|s| !old.contains(s))).collect();
    best_slot_among(net, old, &stations, memo, rules)
}

/// T-4749: `best_insert_with` putting in `station` itself, never another of its group (`best_slot`): a platform button
/// names the platform.
fn best_insert_exact(net: &Network, line: u32, station: u32, memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    if !net.line_ok(line) {
        return None;
    }
    let old = net.line_stops(line);
    if !net.line_keeps_order(line) {
        if let Some(r) = legs::insert(net, old, station, memo, rules).filter(|r| r.0.contains(&station)) {
            return Some(r);
        }
    }
    if old.contains(&station) {
        return None;
    }
    let (stops, path) = best_slot_among(net, old, &[station], memo, rules)?;
    Some((every_pass(net, &stops, &path), path))
}

/// `best_slot` over `stations`, each tried in every slot.
fn best_slot_among(net: &Network, old: &[u32], stations: &[u32], memo: &mut HopMemo, rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let mut best: Option<(Vec<u32>, Vec<PathEntry>)> = None;
    let mut best_len = f64::INFINITY;
    let mut best_spread = None;
    // a loop takes new stops between its first stop and its closing one (T-798); a balloon also
    // past the stop it turns back at, which the new stop then is (T-3122: its stem grows)
    let slots = if closed(old) { 1..=old.len() - 1 } else { 0..=old.len() };
    let balloon = closed(old) && route_memo(net, old, memo, rules.with_ones(&[])).is_some_and(|p| net.loop_kind(old, &p) == LoopKind::Balloon);
    let mut tries: Vec<Vec<u32>> = vec![];
    for &station in stations {
        tries.extend(slots.clone().rev().map(|slot| {
            let mut stops = old.to_vec();
            stops.insert(slot, station);
            stops
        }));
        if balloon {
            tries.push(std::iter::once(station).chain(old.iter().copied()).chain(std::iter::once(station)).collect());
        }
    }
    // T-3840: a circle goes round the other way too (after the same way, so a tie keeps its direction): a
    // station only the other way's track passes (one leg of a one-way pair) is one lap there, three this way
    if closed(old) && !balloon {
        let rev: Vec<u32> = old.iter().rev().copied().collect();
        for &station in stations {
            tries.extend((1..=rev.len() - 1).rev().map(|slot| {
                let mut stops = rev.clone();
                stops.insert(slot, station);
                stops
            }));
        }
    }
    for stops in tries {
        if let Some(path) = route_memo(net, &stops, memo, rules) {
            let len = order_cost(net, &path);
            let wins = if len < best_len - 0.001 {
                best_spread = None;
                true
            } else if len <= best_len + 0.001 && best.as_ref().is_some_and(|b| b.1 == path) {
                let b = best.as_ref().unwrap();
                let held = *best_spread.get_or_insert_with(|| stop_spread(net, &b.0, &b.1, rules));
                let s = stop_spread(net, &stops, &path, rules);
                if s < held - 0.001 { best_spread = Some(s); true } else { false }
            } else {
                false
            };
            if wins {
                best_len = best_len.min(len);
                best = Some((stops, path));
            }
        }
    }
    best
}

/// T-1899: an open line's stops whose path turns back, put in again one at a time in their order
/// as a click puts a stop in (`best_slot`): that order and its path if it turns back fewer times
/// and costs less. Catches lines an edit left going back and forth along one way, whichever
/// edit it was.
fn straighten(net: &Network, stops: &[u32], path: &[PathEntry], rules: StopRules) -> Option<(Vec<u32>, Vec<PathEntry>)> {
    let turns = net.path_reversals(path).len();
    if turns == 0 || stops.len() < 3 || closed(stops) {
        return None;
    }
    let mut memo = HopMemo::of(net.stops_tram(stops) || net.path_tram(path));
    let mut best: (Vec<u32>, Vec<PathEntry>) = (vec![], vec![]);
    for &s in stops {
        best = best_slot(net, &best.0, s, &mut memo, rules)?;
    }
    (net.path_reversals(&best.1).len() < turns && order_cost(net, &best.1) < order_cost(net, path) - 0.001).then_some(best)
}

/// The sum of the distances along `path` between every two of `stops`, as the line's trains run
/// it: smaller when a stop on a stretch run out and back is served on the pass nearer the rest
/// of the line (T-1674). Infinite if the stops do not match the path.
fn stop_spread(net: &Network, stops: &[u32], path: &[PathEntry], rules: StopRules) -> f64 {
    if path.is_empty() {
        return 0.0;
    }
    let sn = net.stop_nodes_for(path, stops);
    let Some((at, _)) = net.match_run(&sn.nodes, stops, &net.stop_turns(&sn, path), rules, &sn.arr) else { return f64::INFINITY };
    let n = at.len() as f64;
    at.iter().enumerate().map(|(i, &k)| sn.off[k] * (2.0 * i as f64 - n + 1.0)).sum()
}

/// The nodes where a path turns back, in order (T-797).
fn turn_nodes(net: &Network, path: &[PathEntry]) -> Vec<u32> {
    net.path_reversals(path).into_iter().map(|k| net.path_nodes(path[k]).0).collect()
}

/// Nodes a train can reach from any of `stops`, leaving it either way, over valid moves and
/// turning back at bare track ends. Moves work both ways, so a node outside it has no route to or
/// from a stop either.
fn reachable_from(net: &Network, stops: &[u32]) -> Vec<bool> {
    reach_from(net, stops).0
}

/// `reachable_from`'s nodes, and per edge end code (`edge << 1 | end`) whether the search left
/// through it, so an edge is reached when either of its two codes is (T-1896).
fn reach_from(net: &Network, stops: &[u32]) -> (Vec<bool>, Vec<bool>) {
    let mut seen_node = vec![false; net.node_count()];
    let mut seen = vec![false; 2 * net.edge_count()];
    let mut queue: Vec<u32> = vec![];
    for &s in stops {
        if !net.node_ok(s) {
            continue;
        }
        seen_node[s as usize] = true;
        // an anchor leaves along its piece either way (T-4037)
        let from: Vec<u32> = match net.anchor_of(s) {
            Some((e, _)) => vec![e << 1, e << 1 | 1],
            None => net.node_ports[s as usize].ends().to_vec(),
        };
        for c in from {
            if !seen[c as usize] {
                seen[c as usize] = true;
                queue.push(c);
            }
        }
    }
    while let Some(st) = queue.pop() {
        // `st` is the edge end code it left by: it arrives at the edge's other end
        let node = net.end_node(st >> 1, 1 - (st & 1));
        seen_node[node as usize] = true;
        let p = &net.node_ports[node as usize];
        let arr = p.find(st >> 1, 1 - (st & 1));
        let on = arr.map_or(0, |i| net.port_links(node, i));
        let link = if net.turn_end(node) { on | 1 << arr.unwrap_or(0) } else { on };
        for k in super::compile::ends_in(link) {
            let c = p.end[k];
            if !seen[c as usize] {
                seen[c as usize] = true;
                queue.push(c);
            }
        }
    }
    // the anchors on the pieces reached are reached with them
    for e in 0..net.edge_count() as u32 {
        if seen[2 * e as usize] || seen[2 * e as usize + 1] {
            for m in net.anchors_on(e) {
                seen_node[m as usize] = true;
            }
        }
    }
    (seen_node, seen)
}

/// A drawn stroke cut into pieces, one per corner clicked (T-244), so removing one removes only
/// that stretch. `verts` is the whole stroke (end, lead-in, the `clicks` corners from index
/// `first`, lead-in, end); each piece is a vertex list from end or joint to joint or end.
///
/// The cut is at the middle of the leg between two consecutive corners. That point is on the
/// straight (an auto curve takes at most half of a leg between corners), so each corner stays a
/// PI of its own piece with its auto radius, and the radius is the same as in the whole stroke: a
/// corner next to an end may use the whole leg, which is now the half leg it had anyway. A leg
/// that changes level is not cut, since a ramp is centred between its corners and the joint, a
/// node, must be at a whole level. Any radius that would still come out different (rounding to the
/// millimetre grid) is set to the whole stroke's, so the track is where it was drawn. A leg a ramp
/// spreads into from the next (T-1895) is not cut either.
/// `r_min` is the smallest radius of the track kind (`geom::fit_min`).
fn stroke_pieces(verts: &[Pi], first: usize, clicks: usize, scaled: bool, r_min: f64) -> Vec<Vec<Pi>> {
    let f = geom::fit_min(verts, scaled, R_CAP, r_min);
    let cuts = if f.issues.is_empty() { mid_cuts(verts, &f, first, clicks, scaled, &|_| true) } else { vec![] };
    cut_at(verts, &f, &cuts, scaled)
}

/// Whether leg `i` of a fitted stroke changes level or carries a ramp, where no joint may go.
fn ramped_leg(verts: &[Pi], f: &geom::Fit, i: usize) -> bool {
    verts[i].level != verts[i + 1].level || geom::on_ramp(&f.vert, f.vert_s[i], f.vert_s[i + 1])
}

/// `stroke_pieces`' cuts: the middle of each leg between consecutive clicked corners where it is on
/// the straight, and of the legs `ok` allows.
fn mid_cuts(verts: &[Pi], f: &geom::Fit, first: usize, clicks: usize, scaled: bool, ok: &dyn Fn(usize) -> bool) -> Vec<(usize, Pi)> {
    let mut cuts = vec![];
    for i in first..(first + clicks).saturating_sub(1) {
        let (p, q) = (verts[i], verts[i + 1]);
        let leg = (q.x - p.x).hypot(q.y - p.y);
        if !ok(i) || ramped_leg(verts, f, i) || leg < 2.0 * MIN_JOINT_LEG * kk(scaled, p.y) || f.tangent[i] > leg / 2.0 + 1e-6 || f.tangent[i + 1] > leg / 2.0 + 1e-6 {
            continue;
        }
        cuts.push((i, Pi::new(quant((p.x + q.x) / 2.0), quant((p.y + q.y) / 2.0), 0.0, p.level)));
    }
    cuts
}

/// T-2927: a curve of street tram track whose middle lies more than this from its two legs (the
/// street's line the route was fitted to) leaves the street, m.
pub(super) const OFF_STREET_M: f64 = 5.0;
/// The straight left on each side of a curve cut out as tram track of its own, m.
const OFF_STREET_PAD: f64 = 1.0;
/// T-2927: street tram track further than this from the street's line it was fitted to (where the
/// fit cut a corner or rounded a sharp one wide) is off the street, ground m: about half a street.
pub(super) const STREET_HALF_M: f64 = 10.0;
/// The straight of a leg is measured against the street every this many ground m.
const STREET_STEP_M: f64 = 5.0;

/// Ground distance from plane point `p` to the polyline `line`.
fn line_dist(line: &[(f64, f64)], p: (f64, f64), scaled: bool) -> f64 {
    let mut best = f64::INFINITY;
    for w in line.windows(2) {
        let ((ax, ay), (bx, by)) = (w[0], w[1]);
        let (dx, dy) = (bx - ax, by - ay);
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 0.0 { (((p.0 - ax) * dx + (p.1 - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
        best = best.min((ax + t * dx - p.0).hypot(ay + t * dy - p.1));
    }
    best / kk(scaled, p.1)
}

/// T-2927: a street tram stroke as `stroke_pieces` cuts it, each curve that leaves the street
/// (`OFF_STREET_M`) cut out as a piece of tram track of its own from just before its arc to just
/// after; the rest street tram track. With `street` (the line the stroke was fitted to, plane), a
/// curve whose middle or a straight any part of which lies more than `STREET_HALF_M` from it is off
/// the street too, a straight from corner to corner. Where there is no room for a joint between
/// such a curve and the next (a street corner's arc, a ramp, under `MIN_JOINT_LEG` of straight to
/// an end or to the next such curve), the off-street piece takes it in too.
fn street_pieces(verts: &[Pi], first: usize, clicks: usize, scaled: bool, street: &[(f64, f64)]) -> Vec<(Vec<Pi>, TrackKind)> {
    let (on, own) = (TrackKind::StreetTram, TrackKind::Tram);
    let f = geom::fit_min(verts, scaled, R_CAP, on.spec().min_radius);
    let n = verts.len();
    if !f.issues.is_empty() || n < 2 {
        return cut_at(verts, &f, &[], scaled).into_iter().map(|p| (p, on)).collect();
    }
    let leg = |i: usize| (verts[i + 1].x - verts[i].x).hypot(verts[i + 1].y - verts[i].y);
    let heading = |i: usize| (verts[i + 1].y - verts[i].y).atan2(verts[i + 1].x - verts[i].x);
    let far = |p: (f64, f64)| street.len() > 1 && line_dist(street, p, scaled) > STREET_HALF_M;
    // each leg's straight, from tangent point to tangent point
    let leg_off: Vec<bool> = (0..n - 1)
        .map(|i| {
            let (p, l) = (verts[i], leg(i));
            let (from, to) = (f.tangent[i], l - f.tangent[i + 1]);
            let steps = ((to - from) / (STREET_STEP_M * kk(scaled, p.y))).ceil().max(1.0) as usize;
            to > from && (0..=steps).any(|s| {
                let t = (from + (to - from) * s as f64 / steps as f64) / l;
                far((p.x + t * (verts[i + 1].x - p.x), p.y + t * (verts[i + 1].y - p.y)))
            })
        })
        .collect();
    if n == 2 {
        return cut_at(verts, &f, &[], scaled).into_iter().map(|p| (p, if leg_off[0] { own } else { on })).collect();
    }
    let mut off = vec![false; n];
    for i in 1..n - 1 {
        let (h0, h1) = (heading(i - 1), heading(i));
        let turn = geom::wrap(h1 - h0).abs();
        let r = f.radius[i];
        // the arc's middle: from the corner towards the inside, r (sec - 1) along the bisector
        let bis = h0 + geom::wrap(h1 - h0) / 2.0 + if geom::wrap(h1 - h0) > 0.0 { PI / 2.0 } else { -PI / 2.0 };
        let mid = r * (1.0 / (turn / 2.0).cos() - 1.0) * kk(scaled, verts[i].y);
        off[i] = r > 0.0 && (r * (1.0 - (turn / 2.0).cos()) > OFF_STREET_M || far((verts[i].x + mid * bis.cos(), verts[i].y + mid * bis.sin())));
    }
    for i in 0..n - 1 {
        if leg_off[i] {
            (off[i], off[i + 1]) = (true, true);
        }
    }
    // the joints either side of each off-street run: (leg, plane distance from its first vertex);
    // `off` at an end means a run reaches it, with no joint there
    let mut bounds: Vec<(usize, f64)>;
    loop {
        bounds = vec![];
        let mut grew = false;
        for i in 0..n - 1 {
            let (a, b) = (off[i], off[i + 1]);
            if a == b {
                // two off-street curves: a street stretch between them only where it is worth a piece
                let k = kk(scaled, verts[i].y);
                let (pad, l) = (OFF_STREET_PAD * k, leg(i));
                if a && !leg_off[i] && i > 0 && i + 1 < n - 1 && !ramped_leg(verts, &f, i) && l - f.tangent[i] - f.tangent[i + 1] - 2.0 * pad >= MIN_JOINT_LEG * k {
                    bounds.push((i, f.tangent[i] + pad));
                    bounds.push((i, l - f.tangent[i + 1] - pad));
                }
                continue;
            }
            let k = kk(scaled, verts[i].y);
            let (pad, l) = (OFF_STREET_PAD * k, leg(i));
            let (at, far) = if a { (f.tangent[i] + pad, i + 1) } else { (l - f.tangent[i + 1] - pad, i) };
            // room beyond the joint for the far corner's curve, or for a piece to the end
            let room = if a { l - at } else { at };
            let need = if far == 0 || far == n - 1 { MIN_JOINT_LEG * k } else { f.tangent[far] };
            if ramped_leg(verts, &f, i) || room < need - 1e-6 {
                off[far] = true;
                grew = true;
                continue;
            }
            bounds.push((i, at));
        }
        if !grew {
            break;
        }
    }
    let in_run = |i: usize| off[i] && i > 0 && i < n - 1;
    let mut cuts: Vec<(usize, f64, Pi)> = bounds
        .iter()
        .map(|&(i, s)| {
            let (p, q) = (verts[i], verts[i + 1]);
            let t = s / leg(i);
            (i, s, Pi::new(quant(p.x + t * (q.x - p.x)), quant(p.y + t * (q.y - p.y)), 0.0, p.level))
        })
        .collect();
    for (i, j) in mid_cuts(verts, &f, first, clicks, scaled, &|i| !off[i] && !off[i + 1]) {
        cuts.push((i, leg(i) / 2.0, j));
    }
    cuts.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let flat: Vec<(usize, Pi)> = cuts.iter().map(|c| (c.0, c.2)).collect();
    // each piece's kind: tram track if it holds an off-street curve
    let mut kinds = vec![];
    let mut start = 0;
    for &(i, _) in flat.iter().chain(std::iter::once(&(n - 1, verts[n - 1]))) {
        kinds.push(if (start + 1..=i.min(n - 2)).any(in_run) { own } else { on });
        start = i;
    }
    cut_at(verts, &f, &flat, scaled).into_iter().zip(kinds).collect()
}

/// T-3130: a street route's ground-level piece of tram track over water is street track: it rounds a
/// corner of a street that crosses there on a bridge of its own (T-3106), and as tram track it would be
/// refused at ground level, while the rest of the route may not leave the ground.
fn street_over_water(net: &Network, pieces: Vec<(Vec<Pi>, TrackKind)>) -> Vec<(Vec<Pi>, TrackKind)> {
    let water = bridge::water(net.water_mask.as_ref());
    let scaled = net.frame().scaled();
    pieces
        .into_iter()
        .map(|(p, k)| {
            let wet = k == TrackKind::Tram && p.iter().all(|v| v.level.is_ground()) && !water(&geom::fit_in(&p, scaled), false).is_empty();
            (p, if wet { TrackKind::StreetTram } else { k })
        })
        .collect()
}

/// A stroke cut at `cuts` (leg index, joint; in order along it), each piece's corners keeping the
/// whole stroke's radii (`stroke_pieces`).
fn cut_at(verts: &[Pi], f: &geom::Fit, cuts: &[(usize, Pi)], scaled: bool) -> Vec<Vec<Pi>> {
    let mut out = vec![];
    let mut start = 0;
    let mut head = verts[0];
    let end = (verts.len() - 1, verts[verts.len() - 1]);
    for &(i, joint) in cuts.iter().chain(std::iter::once(&end)) {
        let mut p = vec![head];
        p.extend_from_slice(&verts[start + 1..=i.min(verts.len() - 2)]);
        p.push(joint);
        // what the whole stroke uses at each corner of the piece
        let pf = geom::fit_in(&p, scaled);
        for j in 1..p.len() - 1 {
            let g = start + j;
            if f.radius[g] > 0.0 && (pf.radius[j] - f.radius[g]).abs() > 0.01 {
                p[j].radius = quant(f.radius[g]);
            }
        }
        // T-727: in the Mercator frame a curve that ended exactly at the cut can overrun it by a
        // centimetre once its radius is set (the scale is taken at the arc's middle), so it is
        // eased by a hundredth of a percent at a time until it fits
        for _ in 0..4 {
            let over = geom::fit_in(&p, scaled).clamped;
            if over.is_empty() {
                break;
            }
            for j in over {
                if p[j].radius > 0.0 {
                    p[j].radius = quant(p[j].radius * (1.0 - 1e-4));
                }
            }
        }
        out.push(p);
        start = i;
        head = joint;
    }
    out
}

/// Centre line to centre line between the two double tracks of quad track, m (T-255): 4 m between
/// every pair of neighbouring tracks, as on the double track itself.
pub const QUAD_SPACING: f64 = 8.0;
/// T-3949: a point of a bundle's track has its neighbour across (`TrackApi::pair_beside`), or a loose end the other
/// pair's beside it (`bundle_end_beside`), only this near, ground m: 1.25 x track drawn beside track's 12 m, as the
/// geometry rule before bundles found them.
const LEVEL_WITH_M: f64 = 15.0;
/// How much nearer the drawn track an express curve may come where its concentric radius would
/// be under `MIN_RADIUS` and it is widened to it instead, m (T-1678).
const QUAD_EASE_TOL: f64 = 0.5;
/// How long the express pair takes to swing out to its place beside the drawn pair, m.
const QUAD_TAPER: f64 = 150.0;
/// A route through more vertices than this is bridged river by river (`bridge::bridge_long`).
const LONG_ROUTE_VERTS: usize = 16;

/// The express pair of a quad route (T-255): from the drawn route's `verts` (end, lead-in, the
/// `clicks` corners from index `first`, lead-in, end), a double track starting and ending at the
/// same nodes, leaving each end along its heading, swinging out to `QUAD_SPACING` to the left of
/// the drawn direction over `QUAD_TAPER` (less on a short leg), and running parallel between,
/// each corner concentric with the drawn one (radius smaller by the spacing on the inside of the
/// turn, larger outside). Returns its vertices, the index of its first corner-like vertex and how
/// many there are (the taper ends and the corners), for `stroke_pieces`. None if degenerate.
///
/// T-423: `side` is 1 for the express pair on the left, -1 on the right; another size scales the
/// spacing (drawing beside track, `BESIDE_SPACING`). An end given as
/// `own_a` or `own_b` (the express pair's own end node there, from `quad_beside`) has no swing:
/// the pair runs parallel right to that end, every PI of the drawn route concentric.
fn express_verts(verts: &[Pi], first: usize, clicks: usize, scaled: bool, side: f64, own_a: Option<(f64, f64)>, own_b: Option<(f64, f64)>) -> Option<(Vec<Pi>, usize, usize)> {
    let n = verts.len();
    let f = geom::fit_in(verts, scaled);
    let leg = |i: usize| -> Option<(f64, f64, f64)> {
        let (dx, dy) = (verts[i + 1].x - verts[i].x, verts[i + 1].y - verts[i].y);
        let l = dx.hypot(dy);
        (l > 1e-6).then(|| (dx / l, dy / l, l))
    };
    // Ground spacing for the radii; plane spacing (times k at the stroke's start) for positions.
    let kp = kk(scaled, verts[0].y);
    let dg = QUAD_SPACING * side.abs();
    let d = QUAD_SPACING * kp * side;
    // the corners offset: every PI between an own end and the next, else the clicked ones
    let lo = if own_a.is_some() { 1 } else { first };
    let hi = if own_b.is_some() { n - 1 } else { first + clicks };
    // the legs the tapers lie on: from the vertex before the first corner, into the one after the last
    let (s, e) = (lo - 1, hi);
    let (ux, uy, la) = leg(s)?;
    let (vx, vy, lb) = leg(e - 1)?;
    let share = if s == e - 1 { 0.3 } else { 0.4 };
    let ta = (QUAD_TAPER * kp).min(share * la);
    let tb = (QUAD_TAPER * kp).min(share * lb);
    let qa = Pi::new(quant(verts[s].x + ux * ta - uy * d), quant(verts[s].y + uy * ta + ux * d), 0.0, verts[s].level);
    let qb = Pi::new(quant(verts[e].x - vx * tb - vy * d), quant(verts[e].y - vy * tb + vx * d), 0.0, verts[e].level);
    let mut corners = vec![];
    for i in lo..hi {
        let (ax, ay, _) = leg(i - 1)?;
        let (bx, by, _) = leg(i)?;
        let (n1, n2) = ((-ay, ax), (-by, bx));
        let dot = n1.0 * n2.0 + n1.1 * n2.1;
        if f.radius[i] <= 0.0 || dot < -0.9 {
            continue; // no curve here (straight on), or turning back
        }
        let k = d / (1.0 + dot);
        let inside = (ax * by - ay * bx > 0.0) == (side > 0.0);
        let mut r = if inside { f.radius[i] - dg } else { f.radius[i] + dg };
        // T-1678: an inside corner under the minimum widens to it where that brings the arc's
        // middle at most QUAD_EASE_TOL nearer the drawn track (its PI stays, so it moves
        // (MIN_RADIUS - r)(sec(turn / 2) - 1) outwards)
        if inside && r < MIN_RADIUS && f.radius[i] >= MIN_RADIUS - 1e-6 && (MIN_RADIUS - r) * ((2.0 / (1.0 + dot)).sqrt() - 1.0) <= QUAD_EASE_TOL {
            r = MIN_RADIUS;
        }
        corners.push(Pi::new(quant(verts[i].x + k * (n1.0 + n2.0)), quant(verts[i].y + k * (n1.1 + n2.1)), quant(r.max(1.0)), verts[i].level));
    }
    let (a, b) = (verts[0], verts[n - 1]);
    let mut out = vec![];
    if let Some((x, y)) = own_a {
        out.push(Pi::new(x, y, 0.0, a.level));
    } else {
        out.push(Pi::new(a.x, a.y, 0.0, a.level));
        let (hx, hy, _) = leg(0)?;
        if let Some(p) = lead_in_along(a.x, a.y, a.level, hy.atan2(hx), (qa.x, qa.y), scaled) {
            out.push(p);
        }
    }
    let first_out = out.len();
    if own_a.is_none() {
        out.push(qa);
    }
    out.extend(corners.iter().copied());
    if own_b.is_none() {
        out.push(qb);
    }
    let count = out.len() - first_out;
    if let Some((x, y)) = own_b {
        out.push(Pi::new(x, y, 0.0, b.level));
    } else {
        let (gx, gy, _) = leg(n - 2)?;
        if let Some(p) = lead_in_along(b.x, b.y, b.level, (-gy).atan2(-gx), (qb.x, qb.y), scaled) {
            out.push(p);
        }
        out.push(Pi::new(b.x, b.y, 0.0, b.level));
    }
    // T-708: a corner whose curve fills its legs is ill-conditioned when the turn is slight (a
    // capped curve of a fraction of a degree has tangents of a metre or two): the millimetre grid
    // tilts its legs enough that the concentric radius overruns them. Auto fills them instead,
    // within millimetres of concentric. An auto curve takes half of each leg, so a set one beside
    // it may then not fit either (T-727f: one left in 5,692 kept the whole pair from being cut into
    // pieces, and the 5,400 km single edge took 3 s to add).
    for _ in 0..8 {
        let mut eased = false;
        for j in geom::fit_in(&out, scaled).clamped {
            out[j].radius = 0.0;
            eased = true;
        }
        if !eased {
            break;
        }
    }
    Some((out, first_out, count))
}

/// The other pair's loose end beside track end `node` on quad track drawn through points (T-423, T-3949): the nearest
/// loose end at the same level, within `LEVEL_WITH_M`, of a piece in another slot of the bundle of the piece ending at
/// `node`. With the side it lies on, 1 left of the way on out of `node` and -1 right.
fn bundle_end_beside(net: &Network, node: u32) -> Option<(u32, f64)> {
    if !net.node_ok(node) || net.node_ports[node as usize].n != 1 {
        return None;
    }
    let i = node as usize;
    let p = &net.node_ports[i];
    let h = if p.side[0] == 1 { net.node_heading[i] + PI } else { net.node_heading[i] };
    let (ux, uy) = (h.cos(), h.sin());
    let reach = LEVEL_WITH_M * net.k_at(net.node_y[i]);
    let mut best: Option<(u32, f64, f64)> = None;
    for f in net.across(p.ends()[0] >> 1) {
        for m in [net.edge_a[f as usize], net.edge_b[f as usize]] {
            let j = m as usize;
            if m == node || net.node_ports[j].n != 1 || net.node_level[j] != net.node_level[i] {
                continue;
            }
            let (dx, dy) = (crate::track::frame::wrap_dx(net.node_x[j] - net.node_x[i]), net.node_y[j] - net.node_y[i]);
            let d = dx.hypot(dy);
            if d <= reach && !best.is_some_and(|b| b.2 <= d) {
                best = Some((m, if ux * dy - uy * dx >= 0.0 { 1.0 } else { -1.0 }, d));
            }
        }
    }
    best.map(|b| (b.0, b.1))
}

/// T-3949: the piece beside edge `e` at chainage `s`: the nearest piece of another slot of `e`'s bundle, and the
/// chainage on it level with `s`; none where that is over `LEVEL_WITH_M` off (the other pair ends short of `s`, or
/// swings away to a junction).
fn piece_beside(net: &Network, e: u32, s: f64) -> Option<(u32, f64)> {
    let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
    let reach = LEVEL_WITH_M * net.k_at(y);
    let mut best: Option<(u32, f64, f64)> = None;
    for f in net.across(e) {
        let (sf, dist) = net.project(f, x, y);
        if dist <= reach && !best.is_some_and(|b| b.2 <= dist) {
            best = Some((f, sf, dist));
        }
    }
    best.map(|b| (b.0, b.1))
}

/// T-3949: the new pieces `edges` among `ops` go in bundle `b`.
fn put_in_bundle(ops: &mut [Op], edges: &[u32], b: Bundle) {
    for op in ops {
        if let Op::Edge { id, data: Some(d) } = op {
            if edges.contains(id) {
                d.bundle = b;
            }
        }
    }
}

/// T-3949: the bundle a piece ending at loose end `node` is in, if any.
fn end_bundle(net: &Network, node: u32) -> Bundle {
    let p = &net.node_ports[node as usize];
    if p.n == 1 { net.edge_bundle[(p.ends()[0] >> 1) as usize] } else { Bundle::NONE }
}

/// A track end within 2 m of (x, y), where the express pair's end beside `node` would go (T-708):
/// at the same level and running the same way, so a double-up carries on from the pair beside
/// that is there already.
#[cfg(test)]
fn loose_near(net: &Network, node: u32, x: f64, y: f64) -> Option<u32> {
    let h = net.node_heading[node as usize];
    let reach = 2.0 * net.k_at(y);
    (0..net.node_count() as u32).find(|&m| {
        let i = m as usize;
        m != node && net.node_ok(m) && net.node_ports[i].n == 1 && net.node_level[i] == net.node_level[node as usize] && crate::track::frame::wrap_dx(net.node_x[i] - x).hypot(net.node_y[i] - y) < reach && (net.node_heading[i] - h).sin().abs() < 0.03
    })
}

/// Where the express pair's own end goes beside the drawn route's end `at` (0 start, 1 end) on
/// open ground (T-423): `QUAD_SPACING` to `side` of the track's heading there.
fn express_end(verts: &[Pi], at: usize, side: f64, scaled: bool) -> (f64, f64) {
    let n = verts.len();
    let (p, q) = if at == 0 { (verts[0], verts[1]) } else { (verts[n - 2], verts[n - 1]) };
    let (dx, dy) = (q.x - p.x, q.y - p.y);
    let l = dx.hypot(dy).max(1e-9);
    let d = QUAD_SPACING * kk(scaled, verts[0].y) * side;
    let o = if at == 0 { p } else { q };
    (quant(o.x - dy / l * d), quant(o.y + dx / l * d))
}

/// Where a point along track goes (T-338, now the route's ends): a split of an edge at a chainage, or a plain joint.
#[derive(Clone, Copy, Debug)]
enum Loc {
    Split(u32, f64),
    Node(u32),
}

/// How near a plain joint a point uses the joint instead of a split, m (a split needs
/// 5 m from a node).
const JOINT_SNAP: f64 = 8.0;

/// The point chainage `s` along edge `e`, which may be off either end: walked on through plain
/// joints (two edge ends, no station) onto the next piece. None where the track ends, meets a
/// junction or a station first, or the point would be within a few metres of one. Err: the node it stopped at
/// (u32::MAX: it walked too far).
fn locate_or_stop(net: &Network, mut e: u32, mut s: f64) -> Result<Loc, u32> {
    for _ in 0..16 {
        let len = net.edge_len[e as usize];
        if s >= JOINT_SNAP && s <= len - JOINT_SNAP {
            return Ok(Loc::Split(e, s));
        }
        let which = if s < len / 2.0 { 0 } else { 1 };
        let over = if which == 0 { -s } else { s - len };
        let n = net.end_node(e, which);
        let i = n as usize;
        let p = &net.node_ports[i];
        if p.n != 2 || net.platform_len(i as u32) > 0 {
            return Err(n);
        }
        if over.abs() < JOINT_SNAP {
            return Ok(Loc::Node(n));
        }
        let &c = p.ends().iter().find(|&&c| c != (e << 1 | which)).ok_or(n)?;
        let (o, ow) = (c >> 1, c & 1);
        // `over` metres on from `n` into `o`
        s = if ow == 0 { over } else { net.edge_len[o as usize] - over };
        e = o;
    }
    Err(u32::MAX)
}

/// T-656: a segment that needed a bridge and had no room for the ramps fails ground over water;
/// the player is told about the ramps instead, `short` naming the end that has no room (T-2414).
fn bridge_refusal(issues: Vec<Issue>, short: &Issue) -> Vec<Issue> {
    let mut out: Vec<Issue> = vec![];
    for i in issues {
        let i = if matches!(i, Issue::GroundOverWater { .. }) { short.clone() } else { i };
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// Plane metres per ground metre at plane `y` in a scaled (Mercator) frame, else exactly 1.
fn kk(scaled: bool, y: f64) -> f64 {
    if scaled { super::frame::merc_k(y) } else { 1.0 }
}

/// The shortest leg either side of a joint between pieces of a stroke, m (T-244).
const MIN_JOINT_LEG: f64 = 20.0;

/// A PI along a node's heading, so a new edge leaves the node the way its track runs (like a
/// turnout) and its first arc starts right at the node: on the main line's heading, a straight
/// would run on top of the main line (an overlap). `toward` is the next vertex of the route; of
/// the directions the node allows, the one nearer to it. None where the node has no track yet
/// or the route already leaves along the heading.
fn lead_in(r: &Resolved, toward: (f64, f64), scaled: bool, cap: f64) -> Option<Pi> {
    lead_in_capped(r.x, r.y, r.level, nearer_dir(r, toward)?, toward, scaled, cap)
}

/// The lead-ins at the two ends of a stretch, a and b (`at_a`, `at_b`: that end's lead-in toward a
/// point), with the corners `between`. With none, an end the other lies straight ahead of gets no
/// lead-in, and the other end's lead-in would then move its straight off the heading, a kink at the
/// node (T-4152): such an end is aimed at the other's lead-in instead. When only one end gets a
/// lead-in and no corner lies between, its second leg is an end leg (used whole by `geom::fit`), so
/// a lead-in clamped by the shared-leg room stretches to the full-leg room (T-3353).
fn end_leads(at_a: impl Fn((f64, f64)) -> Option<Pi>, at_b: impl Fn((f64, f64)) -> Option<Pi>, a: (f64, f64), b: (f64, f64), between: &[Pi]) -> (Option<Pi>, Option<Pi>) {
    if let (Some(f), Some(l)) = (between.first(), between.last()) {
        return (at_a((f.x, f.y)), at_b((l.x, l.y)));
    }
    match (at_a(b), at_b(a)) {
        (None, Some(q)) => match at_a((q.x, q.y)) {
            Some(p) => (Some(p), Some(q)),
            None => {
                let q2 = stretch_lone_lead(b, a, q);
                (None, Some(if at_a((q2.x, q2.y)).is_none() { q2 } else { q }))
            }
        },
        (Some(p), None) => match at_b((p.x, p.y)) {
            Some(q) => (Some(p), Some(q)),
            None => {
                let p2 = stretch_lone_lead(a, b, p);
                (Some(if at_b((p2.x, p2.y)).is_none() { p2 } else { p }), None)
            }
        },
        pair => pair,
    }
}

/// Lead-in distance `d` from an end along its heading where the first leg equals half the second
/// (`L1 = L2 / 2`), for a target `dist` away at angle `delta` off the heading (T-3353).
fn lead_half_room(dist: f64, delta: f64) -> f64 {
    let c = delta.cos();
    dist * ((c * c + 3.0).sqrt() - c) / 3.0
}

/// Lead-in distance `d` where the first leg fits inside the whole second leg (`L1 <= L2`, exact
/// `L1 = L2` tangent arc up to `cos delta > 1/3`, capped at `1.5 * dist` above it; T-3353).
fn lead_full_room(dist: f64, delta: f64) -> f64 {
    let c = delta.cos();
    if c > 1.0 / 3.0 { dist / (2.0 * c) } else { 1.5 * dist }
}

/// Stretch a lone lead-in `p` (from `end` toward `other`, no other corner on the segment) from
/// shared-leg room to full-leg room when `lead_in_capped` was clamped by `lead_half_room` rather
/// than the design-speed cap (T-3353).
fn stretch_lone_lead(end: (f64, f64), other: (f64, f64), p: Pi) -> Pi {
    let dist = (other.0 - end.0).hypot(other.1 - end.1);
    let d0 = (p.x - end.0).hypot(p.y - end.1);
    if dist < 1.0 || d0 < 1e-6 {
        return p;
    }
    let dir = (p.y - end.1).atan2(p.x - end.0);
    let delta = geom::wrap((other.1 - end.1).atan2(other.0 - end.0) - dir).abs();
    if d0 < lead_half_room(dist, delta) - 0.01 {
        return p;
    }
    let d = lead_full_room(dist, delta).max(d0);
    Pi::new(end.0 + dir.cos() * d, end.1 + dir.sin() * d, p.radius, p.level).quantised()
}

/// Street corners `tram_ends` may drop at each end of a route.
const TRAM_DROP: usize = 3;

/// T-2997: a street tram route's ends at track with a heading (`lead_in`): each lead-in at least long
/// enough for a curve of `r_min` from the heading onto the street, and the street corners next to an
/// end dropped where that curve has no room before them (the track then leaves the street there and
/// is priced as off it, `street_pieces`). The fewest corners dropped whose alignment fits; if none
/// does, the plain lead-ins, refused as before.
fn tram_ends(ra: &Resolved, rb: &Resolved, pis: Vec<Pi>, scaled: bool, r_min: f64, cap: f64) -> (Vec<Pi>, Option<Pi>, Option<Pi>) {
    let lead = |r: &Resolved, toward: (f64, f64)| {
        let dir = nearer_dir(r, toward)?;
        let p = lead_in_capped(r.x, r.y, r.level, dir, toward, scaled, cap)?;
        // the shortest lead that leaves room for the smallest curve, a hair over: the curve at the
        // lead's end turns by more than the way to `toward` does from the node, so a few rounds
        let (r_k, d0) = (1.02 * r_min * kk(scaled, r.y), (p.x - r.x).hypot(p.y - r.y));
        let mut need = 0.0;
        for _ in 0..6 {
            let (lx, ly) = (r.x + dir.cos() * need, r.y + dir.sin() * need);
            let turn = geom::wrap((toward.1 - ly).atan2(toward.0 - lx) - dir).abs();
            need = r_k * (turn / 2.0).tan();
            if !need.is_finite() || need > (toward.0 - r.x).hypot(toward.1 - r.y) {
                return Some(p);
            }
        }
        Some(if need > d0 { Pi::new(r.x + dir.cos() * need, r.y + dir.sin() * need, 0.0, r.level).quantised() } else { p })
    };
    let n = pis.len();
    let (ha, hb) = (!ra.dirs.is_empty(), !rb.dirs.is_empty());
    for total in 0..=2 * TRAM_DROP {
        for da in 0..=total.min(TRAM_DROP) {
            let db = total - da;
            if db > TRAM_DROP || da + db > n || (da > 0 && !ha) || (db > 0 && !hb) {
                continue;
            }
            let rest = &pis[da..n - db];
            let (la, lb) = end_leads(|t| lead(ra, t), |t| lead(rb, t), (ra.x, ra.y), (rb.x, rb.y), rest);
            let mut v = vec![Pi::new(ra.x, ra.y, 0.0, ra.level)];
            v.extend(la);
            v.extend_from_slice(rest);
            v.extend(lb);
            v.push(Pi::new(rb.x, rb.y, 0.0, rb.level));
            if geom::fit_min(&v, scaled, R_CAP, r_min).issues.is_empty() {
                return (rest.to_vec(), la, lb);
            }
        }
    }
    let (la, lb) = end_leads(|t| lead_in(ra, t, scaled, cap), |t| lead_in(rb, t, scaled, cap), (ra.x, ra.y), (rb.x, rb.y), &pis);
    (pis, la, lb)
}

/// Of the directions an end allows a new edge to leave in, the one nearer to `toward`.
fn nearer_dir(r: &Resolved, toward: (f64, f64)) -> Option<f64> {
    let want = (toward.1 - r.y).atan2(toward.0 - r.x);
    r.dirs.iter().copied().min_by(|a, b| geom::wrap(a - want).abs().total_cmp(&geom::wrap(b - want).abs()))
}

/// The furthest off its start's heading a tangent segment's end may be (T-442): a turn of up to
/// 350 degrees; right behind the start the circle grows without bound.
const TANGENT_MAX_OFF: f64 = 175.0 * PI / 180.0;

/// T-418: the PIs that make a segment from (x, y), leaving on heading `dir`, one circular arc
/// through `to`. For a chord d at angle a off the heading the arc turns 2a with radius
/// d / (2 sin a). Up to a quarter turn that is one PI d / (2 cos a) along the heading, both legs
/// that long, so the auto radius, which may use an end leg whole, is the arc's. A wider turn
/// (T-442) is split into n equal corners of at most 90 degrees, each PI r tan(2a / 2n) from the
/// arc's tangent points: the legs between are twice that, of which the auto radius uses half, so
/// it is the arc's again; the express pair of quad track offsets each corner concentric, which it
/// cannot do for one corner turning back. Empty where `to` is on the heading; Err where it is more
/// than `TANGENT_MAX_OFF` off it. An arc wider than `cap` (the design speed's radius, T-817)
/// becomes the capped curve then a straight (T-471). Also the curve's circle (centre x, y, ground
/// radius); None for a straight.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn tangent_arc(x: f64, y: f64, level: Lv, level_to: Lv, dir: f64, to: (f64, f64), scaled: bool, cap: f64) -> (Result<Vec<Pi>, ()>, Option<[f64; 3]>) {
    let (dx, dy) = (to.0 - x, to.1 - y);
    let d = dx.hypot(dy);
    let off = geom::wrap(dy.atan2(dx) - dir);
    if d < 1.0 || off.abs() < 0.002 {
        return (Ok(vec![]), None);
    }
    let a = off.abs();
    let k = kk(scaled, y);
    let (ux, uy) = (dir.cos(), dir.sin());
    let (nx, ny) = (-uy * off.signum(), ux * off.signum());
    let r = d / (2.0 * a.sin());
    let rc = cap * k;
    if a > TANGENT_MAX_OFF {
        return (Err(()), Some([x + nx * r, y + ny * r, r / k]));
    }
    // T-471: one round curve however far the click; at r = rc the straight is nil, so the shape
    // does not jump as the click crosses the cap
    let (radius, turn) = if r <= rc {
        (r, 2.0 * a)
    } else {
        let (fx, fy) = (d * a.cos(), d * a.sin() - rc); // the click from the circle's centre
        let reach = fx.hypot(fy);
        (rc, (fy.atan2(fx) + PI / 2.0 - (rc / reach).min(1.0).acos()).rem_euclid(2.0 * PI))
    };
    let circle = Some([x + nx * radius, y + ny * radius, radius / k]);
    let n = (turn / (PI / 2.0) - 1e-9).ceil().max(1.0) as usize;
    if n == 1 && r <= rc {
        let t = d / (2.0 * a.cos());
        return (Ok(vec![Pi::new(x + ux * t, y + uy * t, 0.0, level).quantised()]), circle);
    }
    let step = turn * off.signum() / n as f64;
    let t = radius * (step.abs() / 2.0).tan();
    let (mut px, mut py) = (x + ux * t, y + uy * t);
    let mut pis = vec![Pi::new(px, py, 0.0, level).quantised()];
    for j in 1..n {
        let h = dir + step * j as f64;
        px += 2.0 * t * h.cos();
        py += 2.0 * t * h.sin();
        // a level change ramps on the middle leg (2t), not the short last one
        pis.push(Pi::new(px, py, 0.0, if j < n / 2 { level } else { level_to }).quantised());
    }
    (Ok(pis), circle)
}

/// A design speed as the drawing tool takes it, km/h (`set_design_speed`).
fn design_kmh(kmh: f64) -> f64 {
    if kmh.is_finite() { kmh.clamp(DESIGN_MIN_KMH, DESIGN_SPEEDS[DESIGN_SPEEDS.len() - 1]) } else { DESIGN_SPEEDS[0] }
}

/// T-4210: the track tool's ghost of a tangent segment (`route_op_as` with tangent drawing, no corners clicked, a free
/// end): from (x, y) at `level`, leaving on plane heading `dir` (rad), to (tx, ty) at the same level, laid as that
/// route is (`tangent_arc`, `design_radii`, the fit) for the design speed `kmh` and track kind (`kind` as
/// `set_route_kind`, `hsr` as `set_route_hsr`), and drawn as its preview is. Nothing of the network is read, so the
/// page draws it at once while the clock worker checks and prices the same route; where the route meets water,
/// a ramp or other track the worker's answer differs and replaces it. Returns [end heading (plane rad), the curve's
/// circle (x, y, ground radius; NaN for a straight), speeds count n, n speeds (km/h per drawn step), then
/// `preview_route`'s layout with ok 1 and no cost (NaN)]; empty where the route is refused (behind the heading).
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn ghost_tangent(x: f64, y: f64, dir: f64, tx: f64, ty: f64, level: f64, scaled: bool, kmh: f64, kind: u8, hsr: bool) -> Vec<f64> {
    let level = Lv::of_levels(level);
    let kind = TrackKind::from_u8(kind).filter(|k| k.spec().family != 0).unwrap_or_else(|| TrackKind::from_hsr(hsr));
    let cap = design_radius(design_kmh(kmh)).max(kind.spec().min_radius);
    // a free end is placed on the millimetre grid (`resolve`)
    let to = Pi::new(tx, ty, 0.0, level).quantised();
    let (pis, circle) = tangent_arc(x, y, level, level, dir, (to.x, to.y), scaled, cap);
    let Ok(pis) = pis else { return vec![] };
    let mut verts = vec![Pi::new(x, y, 0.0, level)];
    verts.extend(pis);
    verts.push(to);
    let made: Vec<usize> = (1..verts.len() - 1).collect();
    design_radii(&mut verts, &made, cap, scaled);
    let f = geom::fit_in(&verts, scaled);
    let speeds = render_speeds(&f.pieces, &f.vert, kind.v_cap_on(&f.vert), geom::ramps().old);
    let end = f.pieces.last().map_or(dir, |p| p.th0 + p.k * p.plen);
    let c = circle.unwrap_or([f64::NAN; 3]);
    let mut out = vec![end, c[0], c[1], c[2], speeds.len() as f64];
    out.extend(speeds.iter().map(|&v| v as f64));
    out.extend([1.0, f64::NAN, f.len, verts.len() as f64, f64::NAN]);
    vertex_rows(&f, &verts, &mut out, kind.v_cap_on(&f.vert), geom::ramps().old);
    render_samples(&f.pieces, &f.vert, &mut out);
    out
}

/// A lead-in PI leaving (x, y) on heading `dir` towards `toward` (`lead_in`), or None when the
/// way to `toward` is already within the node's tolerance of the heading.
fn lead_in_along(x: f64, y: f64, level: Lv, dir: f64, toward: (f64, f64), scaled: bool) -> Option<Pi> {
    lead_in_capped(x, y, level, dir, toward, scaled, R_CAP)
}

/// `lead_in_along` for a curve of up to `cap` (ground m; the drawing tool's design radius, T-817).
fn lead_in_capped(x: f64, y: f64, level: Lv, dir: f64, toward: (f64, f64), scaled: bool, cap: f64) -> Option<Pi> {
    let (dx, dy) = (toward.0 - x, toward.1 - y);
    let dist = dx.hypot(dy);
    if dist < 1.0 {
        return None;
    }
    let delta = geom::wrap(dy.atan2(dx) - dir).abs();
    if delta < 0.002 {
        return None;
    }
    // The arc at the lead-in uses the whole first leg (auto radius, notes/T-008.md 1.2) as long
    // as its radius stays under the cap; 0.3 of the way keeps normal junctions unchanged, and when
    // that would force a tight curve (< HSR_MIN_RADIUS) it opens up to `lead_half_room` (L1 = L2 / 2; T-3353).
    let k = kk(scaled, y);
    let cap_d = cap * k * (delta / 2.0).tan();
    let d0 = cap_d.min(0.3 * dist).max(0.5);
    let turn = (dist * delta.sin()).atan2(dist * delta.cos() - d0);
    let r0 = d0 / (turn / 2.0).tan();
    let d = if d0 < cap_d - 0.01 && r0 < 1.05 * HSR_MIN_RADIUS * k {
        cap_d.min(lead_half_room(dist, delta)).max(d0)
    } else {
        d0
    };
    Some(Pi::new(x + dir.cos() * d, y + dir.sin() * d, 0.0, level).quantised())
}

/// The speed limit of each segment `render_samples` draws, km/h: curves and (T-3027) ramps, as
/// `geom::limits` with `old` for track from before T-3027.
fn render_speeds(pieces: &[geom::Piece], vert: &[[f64; 2]], cap: f64, old: bool) -> Vec<f32> {
    if pieces.is_empty() { return vec![]; }
    let lims = geom::limits(pieces, vert, old, cap);
    render_chainages(pieces, vert).windows(2).map(|pair| {
        let mid = (pair[0] + pair[1]) * 0.5;
        let i = lims.partition_point(|l| l.s0 <= mid).saturating_sub(1);
        (lims[i].v * 3.6) as f32
    }).collect()
}

/// Points along an alignment for drawing: x, y, height triples; arcs within 5 cm, straights
/// every 100 m (so ramps show), ramp ends included.
fn render_chainages(pieces: &[geom::Piece], vert: &[[f64; 2]]) -> Vec<f64> {
    let mut ss: Vec<f64> = vec![];
    for p in pieces {
        let step = if p.k == 0.0 { 100.0 } else { 50.0f64.min((8.0 * p.radius() * 0.05).sqrt()) };
        let n = (p.len / step).ceil().max(1.0) as usize;
        for j in 0..n {
            ss.push(p.s0 + p.len * j as f64 / n as f64);
        }
    }
    if let Some(p) = pieces.last() {
        ss.push(p.s0 + p.len);
    }
    for v in vert {
        ss.push(v[0]);
    }
    ss.sort_by(|a, b| a.total_cmp(b));
    ss.dedup_by(|a, b| (*a - *b).abs() < 0.5);
    ss
}

/// The crossings a trial edit added or removed (an accepted edit), or the ones a refusal names,
/// as `preview_marks` rows (x, y, 0, tram tracks). The refusal's are the bad ones, with no trams.
fn trial_crossings(r: &Result<EditResult, Vec<Issue>>) -> Vec<f64> {
    let mut out = vec![];
    match r {
        Ok(r) => r.dirty.crossings.iter().for_each(|c| out.extend([c[0], c[1], 0.0, c[2]])),
        Err(is) => is.iter().for_each(|i| {
            if let Issue::Crossing { x, y, overlap: false, .. } = i {
                out.extend([*x, *y, 0.0, 0.0]);
            }
        }),
    }
    out
}

fn render_samples(pieces: &[geom::Piece], vert: &[[f64; 2]], out: &mut Vec<f64>) {
    for s in render_chainages(pieces, vert) {
        let (x, y, _) = geom::pos_at(pieces, s);
        out.extend([x, y, geom::height_at(vert, s)]);
    }
}

fn issue_kind(i: &Issue) -> String {
    match i {
        Issue::Geom { issue, .. } => format!(
            "Geom:{}",
            match issue {
                GeomIssue::ZeroLeg(_) => "ZeroLeg",
                GeomIssue::Reversal(_) => "Reversal",
                GeomIssue::RadiusTooSmall(_) => "RadiusTooSmall",
                GeomIssue::RampTooShort(_) => "RampTooShort",
                GeomIssue::LevelRange(_) => "LevelRange",
            }
        ),
        Issue::Crossing { overlap: true, .. } => "CrossingOverlap".into(),
        Issue::OneWayNoWay { line } => format!("OneWayNoWay:{line}"),
        Issue::PurposeLine { line } => format!("PurposeLine:{line}"),
        Issue::NeedCrossovers { line } => format!("NeedCrossovers:{line}"),
        Issue::NoRoomForCrossovers { line, from, to } => format!("NoRoomForCrossovers:{line}:{from}:{to}"),
        // T-3964: the station panel names the line
        Issue::OneTrackStop { line, .. } => format!("OneTrackStop:{line}"),
        Issue::NoSingle { why, .. } => format!("NoSingle:{why}"),
        Issue::AddTrack { why, .. } => format!("AddTrack:{why}"),
        other => {
            let d = format!("{other:?}");
            d.split(|c: char| c == ' ' || c == '{' || c == '(').next().unwrap_or("").to_string()
        }
    }
}

/// A real line being traced (`TrackApi::trace_start`): the router worker steps it between its
/// messages, so a newer request can drop it (T-754).
#[wasm_bindgen]
pub struct RouteTrace {
    t: super::trace::Tracer,
}

#[wasm_bindgen]
impl RouteTrace {
    /// One step, tens of ms at most; true once the result is ready.
    pub fn step(&mut self) -> bool {
        self.t.step()
    }

    /// `trace_route`'s result: [worst, mean distance (m), corner count, then each corner's x, y,
    /// radius (0 auto), level], or empty if it cannot be fitted.
    pub fn result(&mut self) -> Vec<f64> {
        let Some(t) = self.t.take() else { return vec![] };
        let mut out = vec![t.worst, t.mean, t.pis.len() as f64];
        for p in &t.pis {
            out.extend_from_slice(&[p.x, p.y, p.radius, p.level.levels()]);
        }
        out
    }
}

impl TrackApi {
    /// T-2707: the boarding account's heap bytes by structure (benches; not exported).
    pub fn boarding_mem(&self) -> Vec<(&'static str, usize)> {
        self.boarding.mem_bytes()
    }

    /// Compose the water mask from the pack rasters for the loaded network's frame. In the legacy
    /// frame each raster is the affine `TransformedMask` earlier builds used (same arithmetic as
    /// the clock worker's, so the costs of legacy saves are unchanged); in the world frame it is
    /// a `GeoMask` through longitude and latitude.
    fn rebuild_water(&mut self) {
        let frame = self.w.net.frame();
        for r in &mut self.rasters {
            r.seen = pack_mask_in(frame, &r.mask, r.lon, r.lat);
        }
        let set = self.mask_set();
        self.w.net.set_water_mask(Box::new(set));
        self.reload_paid();
    }

    /// T-4272: `TrackWorld::reload` mid-game (the water arriving), which drops what is owed: worked out and paid first.
    fn reload_paid(&mut self) {
        self.pay_owed();
        self.w.reload();
    }

    // ---- not exported to the app: Rust tests and the `realsave` bin
    /// The network and service, read-only (`bin/lanes_parity.rs`).
    pub fn world(&self) -> &TrackWorld {
        &self.w
    }
    /// One edit of `op` as the tools make it (T-4035: `lanes_parity` times an anchor, which no tool places yet); its
    /// issue count.
    pub fn run_op(&mut self, op: Op) -> u32 {
        self.run(op)
    }
    /// Plane metres to [lon, lat] in the loaded network's frame.
    pub fn to_lonlat(&self, x: f64, y: f64) -> Vec<f64> {
        let (lon, lat) = self.w.net.frame().to_lonlat(x, y);
        vec![lon, lat]
    }
    /// [lon, lat] to plane metres in the loaded network's frame.
    pub fn from_lonlat(&self, lon: f64, lat: f64) -> Vec<f64> {
        let (x, y) = self.w.net.frame().from_lonlat(lon, lat);
        vec![x, y]
    }
    /// The pack's water mask (notes/T-004.md): header `cell_m`, `origin_m`, `size`, and the
    /// `water_row` (u32) and `water_x` (u16) arrays.
    pub fn set_water(&mut self, cell: f64, x0: f64, y0: f64, w: u32, h: u32, row: &[u32], xs: &[u16]) {
        let m = RunMask::pack(cell, x0, y0, w, h, row.to_vec(), xs.to_vec());
        self.rasters.clear();
        self.w.net.set_water_mask(Box::new(m));
        self.reload_paid();
    }
    pub fn new_node_id(&mut self) -> u32 {
        self.w.net.alloc_node()
    }
    pub fn new_edge_id(&mut self) -> u32 {
        self.w.net.alloc_edge()
    }
    /// Add a blueprint edge, or replace one. Constructed track cannot be reshaped (remove it and
    /// draw again). `pis`: x, y, radius (0 = auto), level per PI.
    pub fn set_edge(&mut self, id: u32, a: u32, b: u32, tracks: u8, pis: &[f64]) -> u32 {
        if self.w.net.edge_ok(id) && self.w.net.edge_built[id as usize] {
            return self.refuse(Issue::NoSuchEdge { edge: id });
        }
        self.run(Op::Edge { id, data: Some(EdgeData { a, b, tracks: Tracks::new(tracks), pis: pis_from(pis), built: false, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }) })
    }
    pub fn set_station(&mut self, node: u32, platform: u16, name: String) -> u32 {
        self.run(Op::Station { node, data: Some(StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None }) })
    }
    /// What constructing these would cost now, US$M (junctions and crossings they complete
    /// included).
    fn construct_cost(&mut self, edges: &[u32], stations: &[u32], buses: &[u32]) -> f64 {
        let ops = self.construct_ops(edges, stations, buses);
        if ops.is_empty() {
            return 0.0;
        }
        self.w.trial(Op::Batch(ops)).map_or(0.0, |r| r.charge)
    }
    /// The most cars `line`'s shortest platform fits, and the station with that platform (T-733).
    pub fn line_cars_cap(&self, line: u32) -> Vec<u32> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        // T-3474: of the stops its trains serve, as its trains are sized
        let part = self.w.svc.lines.get(line as usize).filter(|l| l.part.is_some());
        let stops = part.map_or(net.line_stops(line), |l| &l.stops[..]);
        let Some(&s) = stops.iter().min_by_key(|&&s| net.platform_len(s)) else { return vec![] };
        vec![((net.platform_len(s) as f64 / CAR_LEN).floor().max(1.0)) as u32, s]
    }
    /// Per row (high, medium, low): round trip s, trains needed, delay s.
    pub fn line_summary(&self, line: u32) -> Vec<f64> {
        let Some(l) = self.svc_line(line) else { return vec![] };
        (0..ROWS).map(|row| self.w.net.row_slot(line as usize, row)).flat_map(|k| [l.round_trip[k], l.trains[k] as f64, l.delay[k]]).collect()
    }
    /// Where a line's train is at game time `t` on a trip that left at `dep`: x, y (checks). `level`
    /// is the trip's slot (its profile index mod `SLOTS`).
    pub fn train_at(&self, line: u32, run: usize, level: usize, dep: f64, t: f64) -> Vec<f64> {
        let Some(l) = self.svc_line(line) else { return vec![] };
        let (s, _) = profile::state_at(&l.runs[run].prof[level].phases, t - dep);
        let (x, y) = self.w.svc.position(&self.w.net, line, run, s);
        vec![x, y]
    }
    /// A line's dwell over a round trip at a level, s: the dwell at every intermediate stop both
    /// ways (capacity holds at platforms are delay, not dwell), and the turnarounds: two at the
    /// ends and two at each stop or bare track end where trains reverse partway (T-797). A circle
    /// stands the dwell at its first stop and turns nowhere at its ends (T-798).
    pub fn line_dwell_split(&self, line: u32) -> Vec<f64> {
        let n = &self.w.net;
        let Some(ls) = self.svc_line(line) else { return vec![0.0, 0.0] };
        let turns = ls.runs[0].turn.iter().filter(|&&t| t).count() as f64;
        let circle = ls.kind == LoopKind::Circle;
        // T-2981: a one-way loop goes round once; T-3332: a run passing a stop stands nothing there
        let stops: f64 = ls.runs.iter().take(ls.live_runs()).map(|r| {
            (1..r.stop_s.len().saturating_sub(1)).filter(|&j| !r.turn[j] && !r.passes(j)).count() as f64 + if circle { 1.0 } else { 0.0 }
        }).sum();
        let ends = if circle { 0.0 } else { 2.0 };
        let turns = turns + ls.runs[0].ends.len() as f64;
        let ways = ls.live_runs() as f64;
        vec![stops * n.line_dwell[line as usize] as f64, ways * (ends / 2.0 + turns) * n.line_turn[line as usize] as f64]
    }
}

#[cfg(test)]
impl TrackApi {
    /// Detailed refusal text for native test failures; absent from the production WASM API.
    fn issues(&self) -> String {
        self.issues.iter().map(|i| format!("{i:?}")).collect::<Vec<_>>().join("\n")
    }
    /// `issues` for tests outside this module.
    pub(crate) fn issue_text(&self) -> String {
        self.issues()
    }
    /// The API over a world a test built (T-4036: the twins of `derived_tests`), money no object.
    pub(crate) fn of_world(w: TrackWorld) -> TrackApi {
        let mut a = TrackApi::new(0.0, 0.0, true);
        a.w = w;
        a.set_cash(1e9);
        a
    }
    pub(crate) fn world_mut(&mut self) -> &mut TrackWorld {
        &mut self.w
    }
    pub(crate) fn into_world(self) -> TrackWorld {
        self.w
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod flip_tests;
#[cfg(test)]
mod across_tests;
#[cfg(test)]
mod station_join_tests;
#[cfg(test)]
mod layout_tests;
#[cfg(test)]
mod conns_tests;
#[cfg(test)]
mod offset_tests;
#[cfg(test)]
mod bundle_ways_tests;
#[cfg(test)]
mod stand_in_tests;
#[cfg(test)]
mod realwater_tests;
#[cfg(test)]
mod bus_tests;
#[cfg(test)]
mod keeps_tests;
#[cfg(test)]
mod station_limits_probe_tests;
/// T-4249: an edit rebuilds the bus lines and ways back it reaches.
#[cfg(test)]
mod scope_tests;
#[cfg(test)]
mod loop_tests;
#[cfg(test)]
mod ferry_tests;
/// T-656: ground track across water becomes a bridge by itself.
#[cfg(test)]
mod bridge_tests;

#[cfg(test)]
mod regional_water_tests;

#[cfg(test)]
mod quad_edit_tests;
#[cfg(test)]
mod bundle_tests;

/// T-1615: routes ramp over or under track they would cross flat.
#[cfg(test)]
mod ramp_tests;
#[cfg(test)]
mod ramp_speed_tests;
#[cfg(test)]
mod beside_tests;

#[cfg(test)]
mod t1071_tests;

/// T-1155: track drawn from a station branches past its platform.
#[cfg(test)]
mod branch_tests;

/// T-1273: stop edits leave a line's ends as termini.
#[cfg(test)]
mod stop_edit_tests;
/// T-3021: turning a line's end round a loop.
#[cfg(test)]
mod turn_tests;
#[cfg(test)]
mod stop_pass_tests;
#[cfg(test)]
mod stop_order_tests;
#[cfg(test)]
mod oneway_tests;
#[cfg(test)]
mod purpose_tests;
/// T-3835: a loop its track takes round only one way runs one way.
#[cfg(test)]
mod loop_way_tests;
#[cfg(test)]
mod limits_tests;
/// T-3103, T-3092: flat-junction badges and real flyovers.
#[cfg(test)]
mod flyover_tests;
/// T-3137: lanes and the move table.
#[cfg(test)]
mod lanes_tests;

#[cfg(test)]
mod related_tests;

/// T-1281: station upgrades.
#[cfg(test)]
mod upgrade_tests;

/// T-1382: the changes the clock worker reads its state rows again for.
#[cfg(test)]
mod changed_tests;

/// T-4299: the kept money against a whole rebuild after each kind of edit.
#[cfg(test)]
mod kept_tests;
#[cfg(test)]
mod copy_tests;

/// T-1964: station placements across joints between pieces of track.
#[cfg(test)]
mod station_sweep_tests;

/// T-1898: drags keep the design speed; a selection's track type.
#[cfg(test)]
mod t1898_tests;
#[cfg(test)]
mod rebuild_tests;
#[cfg(test)]
mod double_tests;
#[cfg(test)]
mod onetrack_tests;
#[cfg(test)]
mod passloop_tests;
#[cfg(test)]
mod tram_tests;
#[cfg(test)]
mod perdir_tests;
#[cfg(test)]
mod oneleg_tests;
#[cfg(test)]
mod gap_tests;
/// T-2414: close crossings, ends near water and islands.
#[cfg(test)]
mod water_gap_tests;
#[cfg(test)]
mod built_day_tests;
#[cfg(test)]
mod streets_rework_tests;
#[cfg(test)]
mod lane_preview_tests;
#[cfg(test)]
mod twin_tests;
/// T-3956: extending one track of a double, merging singles, removing one track.
#[cfg(test)]
mod trackedit_tests;
/// T-3957: ways spread to the branch points, traced tracks, one track of a double with its own way.
#[cfg(test)]
mod tracksel_tests;
/// T-4031: track records and loose track ends.
#[cfg(test)]
mod trackrec_tests;
/// T-4033: paths name tracks: pieces of tracks of any ways.
#[cfg(test)]
mod trackpaths_tests;
/// T-4035: platforms by track: stations on a way with two tracks, and anchors.
#[cfg(test)]
mod trackplat_tests;
/// T-4037: stations placed as anchors: stops, turns, slides, splits and joins beside them, removal, undo.
#[cfg(test)]
mod anchor_tests;
#[cfg(test)]
mod runrows_tests;
/// T-4034: the app told each entry's track.
#[cfg(test)]
mod trackdraw_tests;
/// T-4038: one track of a double reversed or made two-way.
#[cfg(test)]
mod trackflip_tests;
/// T-3964: the station panel's platform picture.
#[cfg(test)]
mod platpic_tests;
/// T-3964: Join to station and Make a separate station.
#[cfg(test)]
mod joins_tests;
/// T-4024: Add a track.
#[cfg(test)]
mod addtrack_tests;
/// T-4776: the 4 button's one piece of 4 tracks.
#[cfg(test)]
mod quad_piece_tests;
#[cfg(test)]
mod plats_tests;
/// T-4067: an added track connected manually.
#[cfg(test)]
mod connect_tests;
/// T-4116: panics found by replaying random edits on real saves.
#[cfg(test)]
mod t4116_tests;
/// T-4112: stations placed away from a piece's ramps leave them where they were.
#[cfg(test)]
mod t4112_tests;
/// T-4152: joining onto the end of other track.
#[cfg(test)]
mod t4152_tests;
/// T-4597: moved trains in the timetable's readout and the edit that moves one.
#[cfg(test)]
mod move_tests;
#[cfg(test)]
mod gap_timing_tests;
#[cfg(test)]
mod crossover_tests;
/// T-3980: exact stops.
#[cfg(test)]
mod exact_tests;
#[cfg(test)]
mod vias_tests;

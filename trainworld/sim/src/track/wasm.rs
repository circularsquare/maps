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
use super::ends::LaidEnds;
use super::cost::{BlockIndex, ClassGrid, GeoMask, MaskSet, NoWater, RunMask, TransformedMask, UnionMask, WaterMask, WorldWater};
use super::frame::FrameKind;
use super::geom::{self, design_radii, GeomIssue, Lv, Pi, Ramps};
use super::net::{app_path, path_edge, CrossKind, Bundle, EdgeData, GroupLook, Issue, Join, Tracks, OuterGroup, LineData, LoopKind, Network, NodeData, StationData, StopRules, Weekend, Where, SPLIT_ROOM};
use super::params::*;
use super::profile;
use super::roads::{self, RoadTile, Roads};
use super::save;
use super::streets::StreetGrid;
use super::world::join::{concat_part_pis, vertices_of};
use super::world::{auto_trains, ChargeError, EditResult, Local, Op, TrackWorld};
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::sync::Arc;
use wasm_bindgen::prelude::*;

/// T-5172 (Slice 4): exact track identity picked under the pointer at a route end.
/// `key2` is set when a multi-track pick hovers the gap between two neighbouring rails (`(off(key) + off(key2)) / 2`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct TrackPick {
    pub piece: u32,
    pub key: u8,
    pub key2: Option<u8>,
    pub chainage: f64,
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
    /// T-5816: the last removal call's plan's `took` (`removal_done`): set by the removal calls alone, which clear it
    /// first, so it is empty when the call was refused.
    removal_done: Vec<f64>,
    /// The last route the drawing tool asked about: (cost, length, issues), and its vertices.
    route_vertices: Vec<Pi>,
    /// The express pair of the last quad route asked about (T-255), else empty.
    route_express: Vec<Pi>,
    /// T-4776: how many tracks each piece of the last route asked about has (`route_tracks`).
    route_tracks: u8,
    /// T-4865: centre-to-centre spacing between parallel tracks of routes laid by the drawing tool, m (`set_track_spacing`).
    route_pitch: f64,
    /// T-6080: per-slot directions set in the placing picker (`set_route_ways`): 0 automatic, 1 forward, 2 back, 3 two-way.
    route_laid_ways: Vec<u8>,
    /// T-4776: the 4 button lays two pairs, as it did before, for the tests of old saves' quads.
    #[cfg(test)]
    pub(super) old_quads: bool,
    /// T-4798 / T-5049: with `auto_crossovers` off, still lay terminus turnbacks (tests of that layer alone).
    /// Tests of bare routing turn both off, since pre-T-4798 they assume `set_line_with_trains` splits no edge.
    #[cfg(test)]
    pub(super) auto_turnbacks: bool,
    /// T-5049 / T-5120: auto-build crossovers during Edit stops (temporary blueprints until `finalize_line_crossovers`),
    /// ON by default in tests too so they route as the game does; tests of bare routing call `set_auto_crossovers(false)`.
    pub(super) auto_crossovers: bool,
    /// T-4798: auto-laid turnback crossovers keyed by `(edge_id, single_end_id_0)` (end ids are never
    /// reused), holding any buffer-stop track ways and station pin changed when laid so cleanup restores them and
    /// never deletes a player-drawn two-way crossover.
    placed_turnbacks: HashMap<(u32, u32), crossovers::TurnbackRecord>,
    /// T-3975: pending crossover offer when a line edit failed for want of crossovers.
    crossover_offer: Option<crossovers::CrossoverOffer>,
    /// T-5475: active during a dry run (`edits::dry`), holding the rollback stack for trial commits.
    dry: Option<edits::DryRun>,
    /// T-3092: the crossing legs of the flyovers the last route asked about lays, each with its ramps.
    route_legs: Vec<(Vec<Pi>, geom::Ramps)>,
    /// T-5770: per-track platform polylines of the last station preview (`preview_platform_way`).
    preview_way: Vec<f64>,
    /// `rail_polylines` of the last open-ground station preview's piece (`preview_rails`).
    preview_rails: Vec<f64>,
    /// `station_slot_offs` of the last open-ground station preview's station (`preview_slot_offs`).
    preview_slot_offs: Vec<f64>,
    /// T-5171: extra edges laid by `with_flyovers` (the split half and crossing leg) for unified route preview.
    route_flyover_edges: Vec<u32>,
    /// T-3168: the last preview's crossing legs' vertex rows (`preview_leg_curves`).
    preview_leg_rows: Vec<f64>,
    /// T-3027: the last route or edge preview's ramps slower than the track's cap (`preview_ramp_labels`).
    preview_ramps: Vec<f64>,
    /// I-6028: the last edge preview's reshape squares on the trial network (`preview_corners`).
    preview_corners: Vec<f64>,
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
    /// T-5417: true when the op returned by `route_op_at` is a player-drawn crossover (`crossover_ops`).
    route_is_crossover: bool,
    /// T-5417: impact rows of the last committed edit.
    impact: Vec<super::world::LineImpact>,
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
    /// T-5437: the next route's start was placed beside the run through this piece (`set_route_beside`, `beside_start`;
    /// `route_op_placed` keeps it set while laying that route only if it placed the start).
    beside_from: Option<u32>,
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
    /// T-5172 (Slice 4): exact track identity picked under the pointer for the next route's ends (`set_route_pick`),
    /// and while one is laid out (`route_op`) the picks it uses.
    route_pick: Option<[Option<TrackPick>; 2]>,
    /// T-3332: the next station placed is a one-track one, its platform on the track nearer this
    /// point (`set_station_one`); None for platforms on both tracks.
    station_one: Option<[f64; 2]>,
    pick_at: [Option<TrackPick>; 2],
    #[cfg(test)]
    test_join: Option<[f64; 4]>,
    /// T-6452: start and end offsets (m left of the centre line looking from the start) of the last route, for preview
    /// vertices (`verts`) to sit on the drawn line.
    route_shift: [f64; 2],
    route_pieces: Vec<u32>,
    route_ways: Vec<u8>,
    /// T-6080: per-slot effective ways (1/2/3, left to right in drawing order) of the last route preview (`route_slot_ways`).
    route_slot_ways: Vec<u8>,
    /// T-6080: first piece of a two-pair quad's express pair and whether it sits on the left (`side > 0.0`).
    route_express_first: Option<(u32, bool)>,
    /// T-6186 (R70): `(new_slot, rev)` when the last route joined an existing piece as one more track, so `route_slot_ways`
    /// reports only the new track's way in stroke order.
    route_added_slot: Option<(usize, bool)>,
    /// T-5171: whether the last route preview drew individual tracks of a 3+ track or wide/spread double piece (`F_MEMBER`).
    preview_member: bool,
    preview_off_line: bool,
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
    /// Per rendered segment of the last route/edge/node preview, its track as `Strokes.lane`: 0 single, 255 double (T-3134).
    preview_lanes: Vec<u8>,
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
    /// T-5255: non-adjacent outer-pair parting at 3+ track bundle ends is gated off by default so double extensions
    /// stay on the chosen adjacent tracks without pinching or overriding them.
    route_outer_parting: bool,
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
    load_older: bool,
    /// What the last `load`'s one-time cycle mend did (`mend.rs`).
    pub(super) mend: mend::MendOut,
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
    /// T-5458: the refusals that left track or stations out of the last `clip` or `paste`, as `issue_kinds` gives them.
    left_why: Vec<String>,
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
    /// Ops creating it (a split or a new node), applied before the edge.
    ops: Vec<Op>,
}

/// A reshape of a blueprint edge (`TrackApi::reshaped`): the edit, the edge's vertices after it,
/// and the neighbouring pieces whose joint moves with it (T-244), in the stroke's order: `before`
/// ends at the edge's a node, `after` starts at its b node (`None` where none moves).
struct Reshape {
    op: Op,
    verts: Vec<Pi>,
    tracks: u8,
    kind: TrackKind,
    before: Option<u32>,
    after: Option<u32>,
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
            removal_done: vec![],
            route_vertices: vec![],
            route_express: vec![],
            route_tracks: 2,
            route_pitch: TRACK_PITCH_M,
            route_laid_ways: vec![],
            #[cfg(test)]
            old_quads: false,
            #[cfg(test)]
            auto_turnbacks: true,
            auto_crossovers: true,
            placed_turnbacks: HashMap::new(),
            crossover_offer: None,
            dry: None,
            route_legs: vec![],
            preview_way: vec![],
            preview_rails: vec![],
            preview_slot_offs: vec![],
            route_flyover_edges: vec![],
            preview_leg_rows: vec![],
            preview_ramps: vec![],
            preview_corners: vec![],
            rebuild_looks: vec![],
            flyover_fell_back: 0,
            route_bridged: vec![],
            bridge_refused: false,
            bridge_short: Issue::BridgeNoRoom,
            route_tangent: false,
            route_is_crossover: false,
            impact: vec![],
            route_cap: R_CAP,
            route_kmh: DESIGN_SPEEDS[0],
            route_ramp_m: RAMP_PER_LEVEL as u16,
            flyover_r: design_radius(FLYOVER_KMH),
            route_hsr: false,
            route_kind: TrackKind::Regular,
            route_street: vec![],
            route_ramp: false,
            route_beside: None,
            beside_from: None,
            bare_slide: false,
            join: false,
            route_pick: None,
            station_one: None,
            pick_at: [None; 2],
            #[cfg(test)]
            test_join: None,
            route_shift: [0.0; 2],
            route_pieces: vec![],
            route_ways: vec![],
            route_slot_ways: vec![],
            route_express_first: None,
            route_added_slot: None,
            preview_member: false,
            preview_off_line: false,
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
            preview_marks: vec![],
            preview_dots: vec![],
            route_junctions: vec![],
            route_flying: false,
            route_outer_parting: false,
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
            load_older: false,
            mend: Default::default(),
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
            left_why: vec![],
        }
    }
}

// The rest of `TrackApi`'s exports and helpers, by area.
mod boarding;
mod crowding;
mod saves;
pub(crate) mod mend;
mod world_data;
mod route_search;
pub(super) mod order_table;
mod stroke;
mod money;
mod edits;
mod draw;
mod route;
mod bridges;
mod stations;
mod across;
mod layout;
mod flyover;
use draw::Ramp;
use money::{
    bus_upkeep_with, cars_needed, cars_needed_with, edge_upkeep, fleet_kind,
    port_upkeep, station_upkeep, trains_to_buy, upkept_port, upkept_station, CAR_PRICES, FLEETS,
};
use route_search::*;
#[cfg(test)]
use saves::ERAS_TAG;
#[cfg(test)]
pub(crate) use platforms::{PlatReach, REACH_STRIDE};
use stroke::*;
pub use stroke::{ghost_tangent, QUAD_SPACING};
pub use edits::EDGE_PI_N;
pub(crate) use edits::EditMode;
#[cfg(any(test, not(target_arch = "wasm32")))]
pub use mend::cycle_line;
use world_data::{pack_mask_in, PackWater};
mod beside;
mod crossings;
mod crossovers;
mod links;
mod oneway;
mod limits;
mod flip;
mod rebuild;
mod lines;
mod schedule;
mod groups;
mod gap;
mod invariants;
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
mod move_plan;
#[cfg(test)]
mod clicked_tests;
#[cfg(test)]
mod move_plan_tests;
#[cfg(test)]
pub(crate) mod stubturn_tests;
#[cfg(test)]
mod wrongway_tests;
#[cfg(test)]
mod scan_tests;
#[cfg(test)]
mod load_timing_tests;
#[cfg(test)]
mod real_start_tests;
#[cfg(test)]
pub(crate) mod balloon_tests;
mod bus;
mod keeps;
mod ferry;
mod buildings;
mod onetrack;
mod touched;
mod kept;
mod copy;
mod trip_memo;
mod platforms;
mod vias;
mod polylines;

fn issue_kind(_net: &Network, i: &Issue) -> String {
    match i {
        Issue::Geom { issue, .. } => match issue {
            GeomIssue::ZeroLeg(_) => "Geom:ZeroLeg".into(),
            GeomIssue::Reversal(_) => "Geom:Reversal".into(),
            GeomIssue::RadiusTooSmall(_) => "Geom:RadiusTooSmall".into(),
            GeomIssue::RampTooShort(_, m) => format!("Geom:RampTooShort:{m}"),
            GeomIssue::LevelRange(_) => "Geom:LevelRange".into(),
        },
        Issue::Crossing { overlap: true, .. } => "CrossingOverlap".into(),
        Issue::Crossing { overlap: false, ramp, .. } => format!("Crossing:{ramp}"),
        Issue::TrackFull { kind, node, x, y, .. } => format!("TrackFull:{kind}:{}:{x}:{y}", if *node == u32::MAX { -1 } else { *node as i64 }),
        Issue::OneWayNoWay { line } => format!("OneWayNoWay:{line}"),
        Issue::NeedCrossovers { line } => format!("NeedCrossovers:{line}"),
        Issue::NoRoomForCrossovers { line, from, to } => format!("NoRoomForCrossovers:{line}:{from}:{to}"),
        Issue::CrossoverInUse { line } => format!("CrossoverInUse:{line}"),
        Issue::ExactStopInUse { line, .. } => format!("ExactStopInUse:{line}"),
        // T-3964: the station panel names the line
        Issue::OneTrackStop { line, .. } => format!("OneTrackStop:{line}"),
        Issue::NoSingle { why, .. } => format!("NoSingle:{why}"),
        Issue::AddTrack { why, .. } => format!("AddTrack:{why}"),
        // T-6067: what the platform meets, the node it meets it at (-1 for none), and m of room (-1: moving fits)
        Issue::PlatformRoom { meets, at, room, .. } => {
            format!("PlatformRoom:{meets:?}:{}:{room:.1}", if *at == u32::MAX { -1 } else { *at as i64 })
        }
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
        self.run(Op::Batch(Op::lay(id, EdgeData { a, b, tracks: Tracks::new(tracks), pis: pis_from(pis), built: false, off: false, thru: vec![], kind: TrackKind::Regular, sep: false, day: 0, limit: 0, ramp: 0, bundle: Default::default() }).to_vec()))
    }
    pub fn set_station(&mut self, node: u32, platform: u16, name: String) -> u32 {
        self.run(Op::Station { node, data: Some(StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None }) })
    }
    /// What constructing these would cost now, US$M (junctions and crossings they complete
    /// included), trialled as the very edit Construct makes (`construct_batch`).
    fn construct_cost(&mut self, edges: &[u32], stations: &[u32], buses: &[u32]) -> f64 {
        let ops = self.construct_ops(edges, stations, buses);
        if ops.is_empty() {
            return 0.0;
        }
        self.construct_batch(ops).ok().and_then(|op| self.w.trial(op).ok()).map_or(0.0, |r| r.charge)
    }
    /// The most cars `line`'s shortest platform fits, and the station with that platform (T-733).
    pub fn line_cars_cap(&self, line: u32) -> Vec<u32> {
        let net = &self.w.net;
        if !net.line_ok(line) {
            return vec![];
        }
        let Some(&s) = net.line_stops(line).iter().min_by_key(|&&s| net.platform_len(s)) else { return vec![] };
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
        let circle = ls.kind == LoopKind::Circle;
        // T-2981: a one-way loop goes round once; T-3332: a run passing a stop stands nothing there
        let (mut stops, mut turns) = (0.0, 0.0);
        for r in 0..ls.live_runs() {
            let run = &ls.runs[r];
            stops += (1..run.stop_s.len().saturating_sub(1)).filter(|&j| !run.turn[j] && !run.passes(j)).count() as f64
                + run.revisits.iter().filter(|v| !v.turn).count() as f64
                + if circle { 1.0 } else { 0.0 };
            let mid_stops = run.turn.iter().filter(|&&t| t).count() + run.revisits.iter().filter(|v| v.turn).count();
            let mid_ends = run.ends.iter().filter(|x| !x.3).count();
            turns += (mid_stops + mid_ends + usize::from(!circle)) as f64;
        }
        vec![stops * n.line_dwell[line as usize] as f64, turns * n.line_turn[line as usize] as f64]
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
    pub(crate) fn world_mut(&mut self) -> &mut TrackWorld {
        &mut self.w
    }
}

#[cfg(any(test, not(target_arch = "wasm32")))]
impl TrackApi {
    /// The API over a world a test or the synthetic network built (T-4036: the twins of `derived_tests`), money no
    /// object.
    pub(crate) fn of_world(w: TrackWorld) -> TrackApi {
        let mut a = TrackApi::new(0.0, 0.0, true);
        a.w = w;
        a.set_cash(1e9);
        a
    }
    pub fn into_world(self) -> TrackWorld {
        self.w
    }
}

#[cfg(test)] mod tests;
#[cfg(test)] #[path = "wasm/tests/util.rs"] pub(crate) mod test_util;

//! The player's network (SPEC 6.1-6.3, notes/T-008.md 4): nodes, edges, stations and lines as
//! flat per-field arrays indexed by stable u32 ids, plus everything derived from them (pieces,
//! heights, water, cost, node ports, crossings, the edge-to-lines index).
//!
//! Inputs change only through the raw setters (`set_node`, `set_edge`, `set_station`,
//! `set_line`, `set_tph`), which record what they touched; `derive` then rebuilds just those
//! parts. `world.rs` builds undoable operations on top.

pub use super::bus::{BusRoute, HandAt, HandStop};
pub use super::ferry::FerryRoute;
use super::cost::{self, NoWater, Terrain, WaterMask};
use super::cross::{self, Grid};
use super::frame::{Frame, FrameKind};
use super::geom::{self, Corner, GeomIssue, Lv, Pi, Piece};
use super::heights::{self, LaidRamp, Line};
use super::compile::Compiled;
pub use super::tracks::{Join, Priced, TrackRec, Tracks};
use super::params::*;
use super::roads::{self, Roads};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

/// The least track a split leaves on each side of its node, m (`split_plan`), so no sliver piece
/// or PI a hair from a node is made.
pub const SPLIT_ROOM: f64 = 5.0;
/// How far from a junction a drawn end slides to, m: a little past the limit, so the chainage the split projects back
/// to is not a hair short.
pub(crate) const CUT_ROOM: f64 = SPLIT_ROOM + 0.1;

/// Which track state a route search or throat walk sees: whether unbuilt track and blueprint platforms
/// are last choice (`built_only`), whether unbuilt stations count as there (`planned_stations`), whether an unbuilt
/// crossover is no last choice either (`planned_crossovers`: the one unbuilt track a running line may count on), and,
/// where unbuilt stations count as there, whether one stands in the way of a turn past it too (`crossovers_in_way`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct View {
    pub built_only: bool,
    pub planned_stations: bool,
    pub planned_crossovers: bool,
    pub crossovers_in_way: bool,
}

impl View {
    /// A line being made or edited: any track is free, unbuilt stations count.
    #[allow(non_upper_case_globals)]
    pub const Planned: Self = Self { built_only: false, planned_stations: true, planned_crossovers: true, crossovers_in_way: true };
    /// A running line routed again: built track and platforms first, unbuilt stations ignored.
    #[allow(non_upper_case_globals)]
    pub const AsBuilt: Self = Self { built_only: true, planned_stations: false, planned_crossovers: false, crossovers_in_way: true };
    /// A running line once the stations and crossovers drawn near it are built: other track, built track first.
    #[allow(non_upper_case_globals)]
    pub const Waiting: Self = Self { built_only: true, planned_stations: true, planned_crossovers: true, crossovers_in_way: true };
    /// Any track is free, unbuilt stations ignored: the way tests show a running line keeps off.
    #[cfg(test)]
    #[allow(non_upper_case_globals)]
    pub const Quickest: Self = Self { built_only: false, planned_stations: false, planned_crossovers: true, crossovers_in_way: true };

    pub fn of_built(built: bool) -> Self {
        if built { Self::AsBuilt } else { Self::Planned }
    }
}

/// What a newly installed file changes in the edges it reaches (`Network::rework_ground`).
#[derive(Clone, Copy)]
enum Ground {
    Water,
    Terrain,
}

/// A run of items in a pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub off: u32,
    pub len: u32,
}

/// Variable-length per-object data in one flat vector. Replaced runs become garbage until the
/// owner compacts.
#[derive(Clone, Debug)]
pub struct Pool<T> {
    pub data: Vec<T>,
    pub garbage: usize,
}

impl<T> Default for Pool<T> {
    fn default() -> Self {
        Pool { data: Vec::new(), garbage: 0 }
    }
}

impl<T: Clone> Pool<T> {
    pub fn get(&self, s: Span) -> &[T] {
        &self.data[s.off as usize..(s.off + s.len) as usize]
    }
    pub fn put(&mut self, items: &[T]) -> Span {
        let off = self.data.len() as u32;
        self.data.extend_from_slice(items);
        Span { off, len: items.len() as u32 }
    }
    pub fn replace(&mut self, old: Span, items: &[T]) -> Span {
        if items.len() <= old.len as usize {
            let o = old.off as usize;
            self.data[o..o + items.len()].clone_from_slice(items);
            self.garbage += old.len as usize - items.len();
            Span { off: old.off, len: items.len() as u32 }
        } else {
            self.garbage += old.len as usize;
            self.put(items)
        }
    }
    pub fn free(&mut self, s: Span) {
        self.garbage += s.len as usize;
    }
    fn needs_compact(&self) -> bool {
        self.garbage > 4096 && self.garbage * 2 > self.data.len()
    }
    /// Copy every live run into a fresh vector, in owner order.
    fn compact(&mut self, spans: &mut [Span]) {
        let mut d = Vec::with_capacity(self.data.len() - self.garbage);
        for s in spans.iter_mut() {
            let off = d.len() as u32;
            d.extend_from_slice(&self.data[s.off as usize..(s.off + s.len) as usize]);
            s.off = off;
        }
        self.data = d;
        self.garbage = 0;
    }
}

/// The edge ends at a node. `side` 1 (B) leaves along the node's heading, 0 (A) against it;
/// `rank` orders ports on one side from right to left looking along the heading.
/// The three vectors always hold `n as usize + 2` slots: the two tail slots keep a blueprint
/// host's virtual ends' side and rank.
#[derive(Clone, Debug)]
pub struct Ports {
    pub n: u16,
    /// `edge << 1 | end` (end 0 = the edge's a, 1 = its b), ascending.
    pub end: Vec<u32>,
    pub side: Vec<u8>,
    pub rank: Vec<u16>,
}

impl Default for Ports {
    fn default() -> Self {
        Ports { n: 0, end: vec![0; 2], side: vec![0; 2], rank: vec![0; 2] }
    }
}

impl Ports {
    pub fn ends(&self) -> &[u32] {
        &self.end[..self.n as usize]
    }
    pub fn find(&self, edge: u32, which: u32) -> Option<usize> {
        self.ends().iter().position(|&e| e == edge << 1 | which)
    }
    /// T-5592: `code` added with the side and rank it takes until the next derive (an end back at its node takes its
    /// touch-window start from `ports_before`, T-6253); the other ends keep theirs, so an op later in the same batch
    /// (`axis_swap`, `slot_on`, the split's mirror) reads each end's own.
    fn add(&mut self, code: u32, (side, rank): (u8, u16)) {
        let i = self.ends().partition_point(|&e| e < code);
        self.end.insert(i, code);
        self.side.insert(i, side);
        self.rank.insert(i, rank);
        self.n += 1;
    }
    /// `code` removed, giving its side and rank.
    fn remove(&mut self, code: u32) -> Option<(u8, u16)> {
        let i = self.ends().iter().position(|&e| e == code)?;
        self.end.remove(i);
        let was = (self.side.remove(i), self.rank.remove(i));
        self.n -= 1;
        Some(was)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct NodeData {
    pub x: f64,
    pub y: f64,
    pub level: Lv,
    pub flying: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EdgeData {
    pub a: u32,
    pub b: u32,
    /// Its tracks (T-4031): one (single) or two (double), each with its key, way, partner and joins.
    pub tracks: Tracks,
    /// Interior corners from a to b.
    pub pis: Vec<Corner>,
    /// Its ramps from a to b (`heights::LaidRamp`), the first from node a's level and the last to node b's.
    pub ramps: Vec<LaidRamp>,
    /// Constructed (paid for, can carry trains); false = blueprint (SPEC 6.4).
    pub built: bool,
    /// A blueprint the player switched off (T-333): Construct and the blueprint quote skip it. It
    /// changes nothing else, and building it by hand (a piece's or a line's Construct) clears it.
    pub off: bool,
    /// The kind of track (`TrackKind`): high speed (T-817) is always double.
    pub kind: TrackKind,
    /// Grade-separated from every edge with this set, itself included (T-1751): where two meet there is no
    /// crossing at all, flat or bad. Set on an imported real network's edges, whose lines were
    /// each given one of six levels and cannot all avoid one another.
    pub sep: bool,
    /// The day this was first constructed (T-2871), as `DAY_UNKNOWN` documents; 0 on a blueprint.
    pub day: u32,
    /// T-3405: the player's speed limit on this piece, km/h; 0 none. Always below
    /// the kind's top speed: a limit at or over the top is none (T-3525), so the piece joins unlimited
    /// track (`Network::set_edge` keeps it so).
    pub limit: u16,
    /// T-3027: the ramp per level this piece's ramps aim for, m (`geom::Ramps::of`): the drawing
    /// tool's for its target speed, shorter where it had no room; 0 on track from before, whose
    /// ramps are 200 m with no speed limit.
    pub ramp: u16,
    /// T-3949: the bundle this piece is laid in (`Bundle`), none for most track.
    pub bundle: Bundle,
    /// How far to the side of its a and b node its line ends (`EndShift`); 0 on most track.
    pub shift: [EndShift; 2],
}

/// T-3949: tracks laid together as one record (notes/T-3444-design/01-model.md): quad's two pairs, set by drawing
/// quad, and track drawn beside track. Until track is its own edge (stage 3) a bundle groups today's
/// edges, each with its slot: pieces of one slot run end to end, and a piece's neighbour across is the nearest piece
/// of another slot of its bundle (`TrackApi::pair_beside`). Saved in `LBN1`; a save from before finds its bundles
/// once on load (`legacy::find_bundles`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Bundle {
    /// 0 for none; given out by `Network::new_bundle`, renumbered densely by a save.
    pub id: u32,
    pub slot: u8,
}

impl Bundle {
    pub const NONE: Bundle = Bundle { id: 0, slot: 0 };
    pub fn is_some(self) -> bool {
        self.id != 0
    }
}

/// The speed limit a piece of `kind` keeps when asked for `kmh` (T-3405): none for 0,
/// or at or over the kind's top speed (T-3525); else at least `EDGE_LIMIT_MIN`.
pub fn piece_limit(kmh: u16, kind: TrackKind) -> u16 {
    // street tram track raised or sunk runs at tram track's cap, so a limit is kept up to that (T-4438)
    let top = ((if kind == TrackKind::StreetTram { TrackKind::Tram } else { kind }).v_cap() * 3.6).round() as u16;
    if kmh == 0 || kmh >= top { 0 } else { kmh.max(EDGE_LIMIT_MIN) }
}

/// T-3332: `StationData::one` for trains travelling heading `th`: 1 eastward (northward where the
/// track runs due north-south), else 2. Stored against this fixed axis, as a renumbered edge can
/// turn a node's heading round.
pub fn one_for_travel(th: f64) -> u8 {
    let along = if th.cos().abs() > 1e-6 { th.cos() > 0.0 } else { th.sin() > 0.0 };
    if along { 1 } else { 2 }
}

/// T-2871: a track piece's, station's or line's build day: 0 until constructed, this for anything
/// built before recording began (an older save), else the game day + 2 (`Network::today`).
pub const DAY_UNKNOWN: u32 = 1;

/// T-4013, T-4333: a stop where riders only board (`LineData::only`): nobody disembarks there.
pub const BOARD_ONLY: u8 = 1;
/// T-4013, T-4333: a stop where riders only disembark: nobody boards there.
pub const ALIGHT_ONLY: u8 = 2;

/// T-4333: pack run 0 (`k0`) and run 1 (`k1`) stop-only kinds (each 0, `BOARD_ONLY`, or `ALIGHT_ONLY`) into one byte.
#[inline]
pub const fn pack_only(k0: u8, k1: u8) -> u8 {
    (k0 & 3) | ((k1 & 3) << 2)
}
/// T-4333: unpack a stop-only byte into `(run0, run1)` kinds.
#[inline]
pub const fn unpack_only(packed: u8) -> (u8, u8) {
    (packed & 3, (packed >> 2) & 3)
}
/// T-4333: whether a packed stop-only byte is non-zero and each direction holds 0, `BOARD_ONLY`, or `ALIGHT_ONLY`.
#[inline]
pub const fn only_valid(packed: u8) -> bool {
    packed != 0 && (packed & !0b1111) == 0 && (packed & 3) <= ALIGHT_ONLY && ((packed >> 2) & 3) <= ALIGHT_ONLY
}

/// The earlier of two build days, a day still unset (0) losing to any other.
pub fn earliest_day(a: u32, b: u32) -> u32 {
    match (a, b) {
        (0, b) => b,
        (a, 0) => a,
        _ => a.min(b),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StationData {
    pub platform: u16,
    pub name: String,
    /// The player typed the name, so the game keeps it (T-2683).
    pub named: bool,
    /// Constructed; false = blueprint (SPEC 6.4).
    pub built: bool,
    /// Switched off while a blueprint (T-333, see `EdgeData::off`).
    pub off: bool,
    /// Station upgrades, `upgrades::TERMINAL` and the like (T-1281); built when the station is.
    pub upgrades: u8,
    /// A port (T-2193, `ferry.rs`): its berth, where boats stop, in the water near the node (the
    /// landing). None for a station on track.
    pub berth: Option<[f64; 2]>,
    /// T-2871: when first constructed, as `EdgeData::day`.
    pub day: u32,
    /// T-3332, T-5041: a platform on one track only, 0 for two or more. Stored only for legacy by-axis stations
    /// (`at` empty: 1 along the fixed axis, 2 against it; on single track either value is a stop with no passing
    /// loop). For by-track stations (`at` non-empty), derived by `Network::station_one` from the single platform's
    /// track; `set_station` refuses a non-zero `one` when `at` has more than one platform (`Issue::OneTrackHere`).
    pub one: u8,
    /// T-3740: its fare zone, set by the player: 0 none, else the fare area's id (the fares'
    /// `zones`, the app's) << 8 | the zone number, 1-255.
    pub fare: u32,
    /// T-3759: the name it shows when it is not bound to its complex's name; empty while bound. `name`
    /// stays its part in the complex's name (the app's `nameSource`) either way.
    pub own: String,
    /// T-3378: a BRT station: on no track, beside a road running on this heading (plane radians, the
    /// platform's axis). Any bus line can stop there (`bus::reach`). None for every other station.
    pub road: Option<f64>,
    /// T-4035, T-5041: where each of its platforms lies by track (flat list, empty for a legacy station by its node's axis).
    pub at: PlatformsAt,
    /// T-4043: the station the node is a stop node of. None: the node keeps the station it has, or a new one; Some: that
    /// station, made again if it is gone, the node leaving any other (a join, or an undo putting an id back). Only
    /// `set_station`'s return names it, so an edit's inverse puts back the same id; `station_data` gives None, so a copy
    /// to another node is a station of its own.
    pub id: Option<StationId>,
}

/// T-4043: a station's id, apart from its stop nodes' ids: dense, given out as nodes' are, and not saved (a load numbers
/// stations again in node order). A newtype, so a node id cannot be passed for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StationId(pub u32);

/// T-4517, T-5041: where a stop node's platforms lie (`StationData::at`), one entry per platform track (flat list;
/// empty for a legacy station stored by its node's axis).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct PlatformsAt(pub Vec<PlatformAt>);

impl std::ops::Deref for PlatformsAt {
    type Target = Vec<PlatformAt>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for PlatformsAt {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<Vec<PlatformAt>> for PlatformsAt {
    fn from(v: Vec<PlatformAt>) -> Self {
        PlatformsAt(v)
    }
}

impl FromIterator<PlatformAt> for PlatformsAt {
    fn from_iter<T: IntoIterator<Item = PlatformAt>>(iter: T) -> Self {
        PlatformsAt(iter.into_iter().collect())
    }
}

impl PlatformAt {
    /// T-4771: the place a line's platform pick names it by (`RunStop::place`): its track's key on its home piece.
    pub fn place(&self) -> u8 {
        let PlatformAt::On { key, .. } = *self;
        key
    }

    /// The same platform with its middle at chainage `mid` of its piece, on the same sides of its track.
    pub fn at_mid(self, mid: f64) -> PlatformAt {
        let PlatformAt::On { piece, key, face, .. } = self;
        PlatformAt::On { piece, key, along: Where::Mid(mid), face }
    }
}

impl PlatformsAt {
    /// Every place a platform names.
    pub fn all(&self) -> std::slice::Iter<'_, PlatformAt> {
        self.0.iter()
    }
    /// `all`, to change them (a piece cut, a track added, a frame converted).
    pub fn all_mut(&mut self) -> std::slice::IterMut<'_, PlatformAt> {
        self.0.iter_mut()
    }
}

/// T-4517: a platform's id, apart from its stop node's: dense, given out with a free list as station ids are, not saved
/// (a load numbers them again, node by node, along the axis first), and held by nothing across an edit. A newtype, so a
/// node id or `2 * node` cannot be passed for one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlatformId(pub u32);

/// T-4043: `Network::node_station` where a node is no station's stop node.
pub(crate) const NO_STATION: u32 = u32::MAX;

/// T-5481: where along its home piece a `PlatformAt::On` platform sits: `Mid(m)` at chainage `m` m (an anchor),
/// `End(0 | 1)` at the piece's a or b end (a station on a joint or track end).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Where {
    Mid(f64),
    End(u8),
}

impl Where {
    pub fn s(self, len: f64) -> f64 {
        match self {
            Where::Mid(m) => m,
            Where::End(0) => 0.0,
            Where::End(_) => len,
        }
    }

    pub fn mid(self) -> Option<f64> {
        match self {
            Where::Mid(m) => Some(m),
            Where::End(_) => None,
        }
    }
}

/// T-4035, T-5862: a platform placed by track. `On`: on piece `piece`'s track `key`, at `along` (`Where::Mid(m)`
/// at chainage `m` m for an anchor, `Where::End(0 | 1)` for a station on a joint or track end). T-3976: `face`, the sides of its track it has a platform edge on (`FACE_LEFT`,
/// `FACE_RIGHT`; 0 for a platform from before faces, which takes no room and is drawn facing out). T-4829: and on a constructed station the sides it is to have once
/// Construct runs (`face_plan`, bits 6 and 7). T-5066: bit 8 (`FACE_BLUEPRINT`) marks a platform added beside a
/// constructed station that is still in the blueprint until Construct.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlatformAt {
    On { piece: u32, key: u8, along: Where, face: u16 },
}

/// T-3976, T-5656: a platform edge on the left of its track (`PlatformAt::On`'s `face`), looking along its own piece's
/// drawn direction (a to b), so no reshape of the piece moves it to the other side; only a join that runs the piece the
/// other way swaps it (`TrackRemap::platform`). Two faces on one track are both bits.
pub const FACE_LEFT: u16 = 1;
/// T-3976: a platform edge on the right of its track, as `FACE_LEFT`.
pub const FACE_RIGHT: u16 = 2;
/// T-3977: the sides bits of a `face`.
pub const FACE_SIDES: u16 = FACE_LEFT | FACE_RIGHT;
/// T-5066: bit 8 of `face`: platform added beside a constructed station, still in the blueprint until Construct
/// (separate from `face & FACE_SIDES == 0 && face_plan(face) != 0`, which T-5024 uses for edited pre-faces platforms).
pub const FACE_BLUEPRINT: u16 = 1 << 8;
/// T-3977: whether `face` is one `PlatformAt::On` may hold: sides, planned sides (`face_plan`) and the blueprint flag. T-5024: a
/// platform from before faces may hold a plan with no laid sides (`face & FACE_SIDES == 0`).
/// T-5066: a blueprint platform (`FACE_BLUEPRINT`) has planned sides (`face_plan`); it may also hold laid sides
/// (`FACE_SIDES`) when taking their room moved no built track (which stay put if a later edit is held).
pub fn face_valid(face: u16) -> bool {
    face & !(FACE_SIDES | (FACE_SIDES << 6) | FACE_BLUEPRINT) == 0 && (!face_blueprint(face) || face_plan(face) != 0)
}
/// T-5066: whether `face` is a platform still in the blueprint on a constructed station: laid and charged at Construct.
pub fn face_blueprint(face: u16) -> bool {
    face & FACE_BLUEPRINT != 0
}
/// Legacy platforms without explicit sides still take room unless their sides are held.
pub fn face_laid(face: u16) -> bool {
    face & FACE_SIDES != 0 || (!face_blueprint(face) && face_plan(face) == 0)
}
/// T-4829: the sides a constructed station's platform is to have once Construct runs, bits 6 and 7 of `face` as
/// `FACE_SIDES`, 0 for none. A change of sides there moves built track, so the station panel holds it until Construct
/// (`Network::planned_spread`); the sides laid now stay what trains run past and the map draws.
pub fn face_plan(face: u16) -> u16 {
    (face >> 6) & FACE_SIDES
}
/// T-4829: `face` with its planned sides `sides` (0 drops the plan). Preserves `FACE_BLUEPRINT`.
pub fn with_face_plan(face: u16, sides: u16) -> u16 {
    (face & !0xc0) | ((sides & FACE_SIDES) << 6)
}
/// T-4829: `face` as Construct leaves it: its planned sides laid, and no plan or blueprint flag.
pub fn face_planned(face: u16) -> u16 {
    match face_plan(face) {
        0 => face & !FACE_BLUEPRINT,
        sides => sides,
    }
}

/// T-3959 (stage 4a1, notes/T-3444-design/02-station.md): a station as a record of its own, holding everything
/// `StationData` holds but where its platforms are and how long (`Platform`). T-4043: kept by its own id
/// (`StationId`) with its stop nodes; line stops, links, demand rows and the app still name a station by a stop node,
/// and no tool yet gives one a second.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Station {
    /// Its stop nodes, ascending: one, until Join to station (T-3964).
    pub nodes: Vec<u32>,
    pub name: String,
    /// `StationData::named` and the rest, as there.
    pub named: bool,
    pub built: bool,
    pub off: bool,
    pub upgrades: u8,
    pub berth: Option<[f64; 2]>,
    pub day: u32,
    pub fare: u32,
    pub own: String,
    pub road: Option<f64>,
    /// T-5170: stored spread pushes laid for this station (`LSS1`). Computed and updated only on platform edits
    /// (and carried along by splits and joins).
    pub spread: Vec<spread::Push>,
    /// Only an older save can grant a redraw. Keep the mark through edits so undo can restore the offer.
    pub legacy: bool,
}

/// T-3959 (01-model "Platform"), T-5041: a platform edge of a station, on one track (`PlatformPlace::Track`), or by its
/// node's axis (`PlatformPlace::Axis`) where no track reaches its node (ports, BRT stations, and stations without
/// track) or at an old junction station. Its id is its own (`PlatformId`), the node it stands at is `node`, and a station on 4 tracks has four of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Platform {
    pub node: u32,
    pub len: u16,
    pub place: PlatformPlace,
}

/// T-5041: where a platform stands: on a named track (`Track`), or by its node's axis (`Axis(false)` along the axis,
/// `Axis(true)` against it) where no track reaches its node (ports, BRT stations, and stations whose track was removed)
/// or at an old junction station.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlatformPlace {
    Track(PlatformAt),
    Axis(bool),
}

impl Platform {
    /// Its named track, or None for a legacy by-axis platform.
    pub fn at(&self) -> Option<PlatformAt> {
        match self.place {
            PlatformPlace::Track(at) => Some(at),
            PlatformPlace::Axis(_) => None,
        }
    }
}

/// T-3954: a line's return run routed through the network, kept with the line (`Network::line_back`): its path, `edge << 1 |
/// dir` entries, empty while the line has no route. Its stops are run 1's (`Circuit`), its rows `LineData::return_rows`.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RoutedBack {
    pub path: Vec<PathEntry>,
}

/// Stop blocks decoded from an older save (`LOS1`, per-stop picks, `LPF1`/`LPF2`) for one line.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct SavedStops {
    pub ones: Vec<(u32, u8)>,
    pub picks: Vec<(u32, u32)>,
    pub plats: Vec<(u32, u8, u8)>,
    /// The stops listed for the way back, None where the save has no way back for the line.
    pub back: Option<Vec<u32>>,
}

impl SavedStops {
    /// The rows a save lists for run `run` of a line with stops `stops`.
    pub fn listed(&self, stops: &[u32], run: usize) -> Vec<u32> {
        match &self.back {
            _ if run == 0 => stops.to_vec(),
            Some(back) => back.clone(),
            None => stops.iter().rev().copied().collect(),
        }
    }
}

/// Filled by `decode`, taken by `home_saved` (`stations`), `migrate_runs` (`lines`), `own_vias` (`vias`) and
/// `give_marks_to_lines` (`marks`); all but `marks` are written back by `encode` while present.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct LoadTable {
    pub lines: Vec<SavedStops>,
    /// Each line's waypoints, as `LRW1` and `LRW2` have them.
    pub vias: std::collections::BTreeMap<u32, Vec<super::save::SavedVia>>,
    /// Saved bundle-0 slot lists per station node, in file order; filled by `decode`, taken by `home_saved`.
    pub stations: std::collections::BTreeMap<u32, Vec<u8>>,
    /// The platforms an older save keeps to `BOARD_ONLY` or `ALIGHT_ONLY`, per stop node, renamed with their track by load
    /// repairs (`Op::Marks`); filled by `decode`, taken by `give_marks_to_lines`.
    pub marks: std::collections::BTreeMap<u32, Vec<(PlatformAt, u8)>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LineData {
    pub name: String,
    pub symbol: String,
    pub colour: u32,
    /// Station nodes in order.
    pub stops: Vec<u32>,
    /// The exact path from the first stop to the last (`PathEntry`).
    pub path: Vec<PathEntry>,
    /// Trains per hour for high, medium and low demand (SPEC 6.3).
    pub tph: [f32; 3],
    /// Whole trains allocated across both directions. None only for a line known by its rate alone (a TWT4 save's
    /// frequency line, `realsave`'s and bench's lines as built), between its decode or build and
    /// `TrackWorld::allocate_unallocated` in the same load, which gives it trains from `tph` (T-1146, T-1183).
    pub trains: Option<[u32; 3]>,
    /// T-625: headway in seconds for high, medium and low demand (0 = no service). When set the
    /// whole-line counts follow it: the fewest trains that keep it over the round trip.
    pub auto: Option<[u32; 3]>,
    /// Cars per train; 0 = as many as the shortest platform allows.
    pub cars: u8,
    /// The type of train the line runs; Train on a bus or ferry line. Each edit that stores the line settles it by its stops
    /// and route (`Network::store_type`); the player picks among `TrainType::PICKS`. Saved in `LHS1` and `LTY1`.
    pub pick: TrainType,
    /// A bus line (T-1464): its route; its stops and path stay empty (`bus::plan` places the stops).
    pub bus: Option<BusRoute>,
    /// A ferry line (T-2193): its route on water; its stops are its ports, its path stays empty.
    pub ferry: Option<FerryRoute>,
    /// The player's line group (T-1791), 0 for none: a grouping for the Lines tab only, which
    /// the service never reads. Kept on the line so a copy, an undo and a delete carry it.
    pub group: u32,
    /// The group's name, the same on every line of it; empty for the default (its oldest line's).
    pub group_name: String,
    /// The group's bullet as the player set it (T-1813), the same on every line of it.
    pub group_look: GroupLook,
    /// T-3423: the groups `group` sits in, nearest first, each named and drawn as on every line of it.
    pub outer: Vec<OuterGroup>,
    /// T-2871: the day this line was added, or for a bus or ferry line its route constructed, as
    /// `EdgeData::day` (0 for a planned route).
    pub day: u32,
    /// T-4013, T-4333: the stops where riders may only board (`BOARD_ONLY`) or only disembark
    /// (`ALIGHT_ONLY`), packed per direction (`pack_only(run0, run1)`); trains and buses still stop
    /// and dwell there. Keyed by station node (rail and bus station stops; non-station bus stops
    /// live on `BusRoute::only` by route point); ferries have none. Saved in `LBO2` (legacy
    /// both-ways rail in `LBO1`).
    pub only: Vec<(u32, u8)>,
    /// T-2981: a loop runs one way, round in the direction its stops or route were drawn (run 0
    /// alone); otherwise both ways. Kept on an open line, which ignores it, so it carries over a
    /// close. A new bus or ferry line starts one way, a train line both ways.
    pub one_way: bool,
    /// T-5729 / T-5667: a closed rail loop's stored kind (`Circle`, `Balloon`, or `None` when not set yet).
    /// Set once by the player's act (`turn_end`) or by the first closing lap (`apply_runs`, including `branch_end`);
    /// always `None` on open, bus and ferry lines. Saved in `LBL1` / `LKU1`.
    pub loop_kind: LoopKind,
    /// T-2987: the player's speed limit for the line's trains, km/h; 0 none. Applies to rail lines only.
    pub limit: u16,
    /// T-3521: the line's trains on weekends (`params::WEEKEND`). Saved in `LWE1`.
    pub weekend: Weekend,
    /// T-3542: the rows the line sets its trains in (3, 4 or 5), 0 for the game's (`Network::rows`).
    pub rows: u8,
    /// T-3542: its midday and afternoon rows, read only on a line of four or five rows.
    pub x: Extra,
    /// T-3758: its rides pay the distance fare where the game has fare zones (else zone fares).
    /// Saved in `LFD1`.
    pub fare_dist: bool,
    /// T-3980 (stage 11a of notes/T-3444-design/04-stops.md): editor mode for exact stops (`TrackApi::line_visits`).
    /// Saved in `LXS1`.
    pub exact: bool,
    /// Every rail line's stops per run and its waypoints.
    pub circuit: Circuit,
    /// T-5834: a point on each auto-laid crossover the player removed from this line; the placer never lays a
    /// crossover for this line through one of these spots again. A rail line's alone; saved in `LXD1`.
    pub xo_drops: Vec<[f64; 2]>,
    /// The crossovers of the offer the player took last for this line, each by the end id of its first end: a yes to all of
    /// them, so one stays while planned though no line uses it, and Done builds it. Another offer taken or another stop
    /// (`Network::end_offer`) ends it, and they are judged by use. One built or gone counts for nothing here. A rail line's
    /// alone; saved in `LXT1`.
    pub xo_taken: Vec<u32>,
    /// Kept return run (`Network::line_back`), stored once in the line record so every change and undo goes through `Op::Line`.
    pub back: Option<RoutedBack>,
}

pub use crate::track::circuit::{At, Circuit};
pub use crate::track::runs::{EXACT_ONLY, Pin, RunStop, Runs, exact_closed, exact_stops_has_new_dup, reclose_laps, stops_closed};

/// Sentinel side in `SavedStops::ones` for a newly-toggled one-way stop whose side (0 or 1) is not yet settled
/// (`settle_ones_locked`). Kept distinct from `EXACT_ONLY` (2).
pub const ONE_UNSETTLED: u8 = u8::MAX;

impl LineData {
    /// Whether this line is stored as a balloon loop (`loop_kind == LoopKind::Balloon`).
    pub fn balloon(&self) -> bool {
        self.loop_kind == LoopKind::Balloon
    }

    /// A circle's trains turn back nowhere, so its stops have no list of platforms.
    pub(in crate::track) fn clear_circle_lists(&mut self) {
        if self.loop_kind == LoopKind::Circle {
            self.circuit.each_stop(|s| s.lit = 0);
        }
    }

    /// Whether `o` is set to the same service: everything but the stops and path they run over (and what hangs on
    /// those). An edit that keeps it sets no rates, so none is owed a settle (`sets_rates`) and
    /// `set_line` leaves the rates as they are.
    pub(in crate::track) fn same_service(&self, o: &LineData) -> bool {
        // (T-3960: a stop's way picks follow its stops, as a station placed on running track moves them)
        let bare = |d: &LineData| {
            let mut b = LineData { stops: vec![], path: vec![], only: vec![], day: 0, exact: false, circuit: Default::default(), xo_drops: vec![], xo_taken: vec![], back: None, ..d.clone() };
            if let Some(r) = b.bus.as_mut() {
                r.only.clear();
                r.marks = [0; 3];
                for h in r.hand.iter_mut().flatten().chain(&mut r.hand_kept) {
                    h.mark = 0;
                }
                // (a bus stop losing its station's name, as its deletion leaves it, sets no rates either)
                for at in r.stations_mut().filter(|at| matches!(at, HandAt::Station(_))) {
                    *at = HandAt::Near;
                }
            }
            b
        };
        bare(self) == bare(o)
    }

    /// Whether `o` runs over the same stops and track in the same time, so an edit from one to the other leaves the
    /// trains the line's own track can take. (A kept return's change is `Touch::backs`; stops changing kind under the
    /// line, or another boat, are found by what the line stands, `TrackWorld::services_settle`.)
    pub fn same_route(&self, o: &LineData) -> bool {
        self.stops == o.stops && self.path == o.path && self.circuit == o.circuit
            && self.one_way == o.one_way && self.pick == o.pick && self.limit == o.limit
    }

    /// T-4771: its `StopRules`, as line `line`'s, borrowing `rr` from `run_rules`.
    pub fn rules<'a>(&'a self, rr: &'a RunRules, line: u32) -> StopRules<'a> {
        StopRules { ones: &rr.ones, plats: &rr.plats, vias: Some(&self.circuit), line: Some(line), run: 0 }
    }
}

/// Owned `ones` and `plats` derived from a candidate `LineData::runs`, held for one `StopRules` borrow.
#[derive(Clone, Debug, Default)]
pub struct RunRules {
    pub ones: Vec<(u32, u8)>,
    pub plats: Vec<(u32, u8, u8)>,
}

/// T-4771 (stage 2a of notes/T-4758.md): what a line asks of its stops past stopping there, as run building and
/// matching read it: its one-way stops, platform picks (derived from `runs`), and waypoints. Passed whole, so a
/// reader is never handed one without the other.
#[derive(Clone, Copy, Debug, Default)]
pub struct StopRules<'a> {
    pub ones: &'a [(u32, u8)],
    pub plats: &'a [(u32, u8, u8)],
    /// The line whose rules these are (a hidden twin is its parent). None: a line that does not exist yet.
    pub line: Option<u32>,
    /// The line, for its waypoints.
    pub vias: Option<&'a Circuit>,
    /// T-5175: which run is being routed (0 = forward along `stops`, 1 = return along `back_run`).
    pub run: u8,
}

impl<'a> StopRules<'a> {
    /// A line that does not exist yet: none of them.
    pub const NONE: StopRules<'static> = StopRules { ones: &[], plats: &[], vias: None, line: None, run: 0 };
    /// These for line `line`.
    pub fn for_line(self, line: u32) -> StopRules<'a> {
        StopRules { line: Some(line), ..self }
    }
    /// These for run `run` (0 = forward, 1 = return).
    pub fn for_run(self, run: u8) -> StopRules<'a> {
        StopRules { run, ..self }
    }
    /// These with `ones` for the one-way stops (a stop edit's, before it is made).
    pub fn with_ones(self, ones: &'a [(u32, u8)]) -> StopRules<'a> {
        StopRules { ones, ..self }
    }
}

/// T-3542: a line's midday and afternoon rows (places 3 and 4, `params::places`): its rates, trains
/// and headways as `LineData::tph`, `trains` and `auto` (read only beside those), and its weekend
/// counts and headways set by hand as `Weekend::counts` and `headways`. Saved in `LPD1`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Extra {
    pub tph: [f32; 2],
    pub trains: [u32; 2],
    pub auto: [u32; 2],
    pub weekend_counts: [u32; 2],
    pub weekend_headways: [u32; 2],
    /// T-3542: the line's own hours (`params::Cuts`), all 0 for the game's (`Network::hours`).
    /// Saved in `LHR1`.
    pub hours: Cuts,
}

impl Extra {
    /// Midday and afternoon as the high row of `d` (a new line, a row split off high).
    pub fn of_high(d: &LineData) -> Extra {
        let h = |a: Option<[u32; 3]>| [a.map_or(0, |a| a[0]); 2];
        Extra { tph: [d.tph[0]; 2], trains: h(d.trains), auto: h(d.auto), weekend_counts: h(d.weekend.counts), weekend_headways: [d.weekend.headways[0]; 2], hours: d.x.hours }
    }
}

/// T-3521: how a line runs on weekends and public holidays. The default, 100% and no counts of its
/// own, runs the weekdays' trains and costs no settle of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weekend {
    /// A percent of the weekdays': counts rounded up, a headway line's headway divided by it and
    /// rounded down to a whole minute (`TrackWorld::weekend_counts`). Kept under `counts`, so the
    /// panel shows the percent the line had.
    pub share: u16,
    /// Whole trains at high, medium and low demand set by hand, in place of the share.
    pub counts: Option<[u32; 3]>,
    /// T-3557: the headway the player stepped a headway line's weekends to, seconds per level, 0 where
    /// none; read only beside `counts`, which then hold the trains that run it.
    pub headways: [u32; 3],
}

impl Default for Weekend {
    fn default() -> Self {
        Weekend { share: 100, counts: None, headways: [0; 3] }
    }
}

/// T-4227: what a line runs on one kind of day, as a slot its hours share between rows shares its
/// rate out by (`Network::place_tph_in`): its whole trains and headways at its five places, and its
/// rates per slot. The weekdays' (or what a weekend settle swaps in) are
/// `Network::fleet`, the weekends' `Service::rest_fleet`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DayFleet {
    pub trains: [u32; 5],
    pub auto: Option<[u32; 5]>,
    pub tph: [f32; SLOTS],
}

/// T-3542: the slots `period_slot` uses, in order, and how many (`Network::slots`).
fn slot_list(p: [usize; 5]) -> ([usize; SLOTS], usize) {
    let (mut l, mut n) = ([0; SLOTS], 0);
    for s in (0..SLOTS).filter(|s| p.contains(s)) {
        l[n] = s;
        n += 1;
    }
    (l, n)
}

/// T-3542: how a line's hours (`Network::hours`) fall into the slots, kept where they differ from
/// the default hours' (one row alone in each slot, its periods' own).
#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    /// Per slot, each place's share of the slot's hours.
    pub w: [[f64; 5]; SLOTS],
    /// Per slot, whether more than one place runs some of its hours.
    pub mixed: [bool; SLOTS],
    /// Per slot, the place with the most of its hours (the first in the day of equals).
    pub main: [u8; SLOTS],
    /// The line's day in pieces (`params::day_pieces`).
    pub pieces: [DayPiece; PIECES_MAX],
    pub n_pieces: usize,
    /// Half the shortest row, seconds (`params::shortest_row_h`).
    pub lead_max_s: f64,
}

impl Mix {
    /// The mix of hours `c` on a line of `n` rows with the game's `period_slot`, None where its day
    /// splits into the pieces the default hours give.
    pub fn of(c: Cuts, n: usize, period_slot: [usize; 5]) -> Option<Mix> {
        // (every edit asks for every line's: the default hours answer at once)
        if c == CUTS_DEFAULT {
            return None;
        }
        let (pieces, m) = day_pieces(c, n);
        if (pieces, m) == day_pieces(CUTS_DEFAULT, n) {
            return None;
        }
        let mut hrs = [[0u32; 5]; SLOTS];
        let mut first = [[usize::MAX; 5]; SLOTS];
        for (i, p) in pieces[..m].iter().enumerate() {
            let s = period_slot[p.q as usize];
            hrs[s][p.k as usize] += (p.b - p.a) as u32;
            first[s][p.k as usize] = first[s][p.k as usize].min(i);
        }
        let mut w = [[0.0; 5]; SLOTS];
        let mut mixed = [false; SLOTS];
        let mut main = [0u8; SLOTS];
        for s in 0..SLOTS {
            let all: u32 = hrs[s].iter().sum();
            if all == 0 { continue; }
            for k in 0..5 { w[s][k] = hrs[s][k] as f64 / all as f64; }
            mixed[s] = hrs[s].iter().filter(|&&h| h > 0).count() > 1;
            main[s] = (0..5).filter(|&k| hrs[s][k] > 0).max_by(|&a, &b| hrs[s][a].cmp(&hrs[s][b]).then(first[s][b].cmp(&first[s][a]))).unwrap_or(0) as u8;
        }
        Some(Mix { w, mixed, main, pieces, n_pieces: m, lead_max_s: 0.5 * shortest_row_h(c, n) as f64 * 3600.0 })
    }
}

/// T-3521: a headway on weekends at `share` percent of the weekdays': `headway_s` divided by the
/// share, rounded down to a whole minute (a headway under a minute to the second); 0 stays none. At 100%
/// or under never shorter than the weekdays' (T-4238: a 90 s headway rounds down to 60 s at 100%).
pub fn weekend_headway(headway_s: u32, share: u16) -> u32 {
    if headway_s == 0 || share == 0 { return 0; }
    let raw = headway_s as u64 * 100 / share as u64;
    let tidy = if raw >= 60 { raw / 60 * 60 } else { raw.max(1) };
    (if share <= 100 { tidy.max(headway_s as u64) } else { tidy }).min(u32::MAX as u64) as u32
}

/// A line group's bullet set by hand (T-1813): its text (empty for the name's own) and its colour
/// (None for the colour most of its lines share).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct GroupLook {
    pub symbol: String,
    pub colour: Option<u32>,
}

/// T-3423: a group a line's own group sits in, with its name (empty for its oldest line's) and bullet.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct OuterGroup {
    pub group: u32,
    pub name: String,
    pub look: GroupLook,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CrossKind {
    /// Same whole level: a flat crossing, with its delay and cost.
    Flat(Lv),
    /// Heights differ by less than a level, or one is on a ramp.
    Bad,
    /// The two alignments run on top of each other.
    Overlap,
}

impl CrossKind {
    /// How two tracks pass at chainages `s1` and `s2`, where their lines cross, by their heights `v1` and `v2`
    /// (`Fit::vert`): None a full level apart (R11).
    pub(crate) fn at(v1: &[[f64; 2]], s1: f64, v2: &[[f64; 2]], s2: f64) -> Option<CrossKind> {
        let z = geom::height_at(v1, s1);
        let dz = (z - geom::height_at(v2, s2)).abs();
        if dz >= LEVEL_H - 1e-6 {
            return None;
        }
        let level = dz < 1e-6 && !geom::on_ramp(v1, s1 - 1.0, s1 + 1.0) && !geom::on_ramp(v2, s2 - 1.0, s2 + 1.0);
        Some(if level { CrossKind::Flat(cost::level_of(z)) } else { CrossKind::Bad })
    }
}

/// Where two edges cross without being separated by a level. Derived from geometry, never saved.
#[derive(Clone, Copy, Debug)]
pub struct Crossing {
    pub e1: u32,
    pub s1: f64,
    pub e2: u32,
    pub s2: f64,
    pub x: f64,
    pub y: f64,
    pub kind: CrossKind,
}

/// T-6067: what stops a platform's walk along its tracks (`Network::platform_walk_from`, R1/R42): a loose end (or a
/// loop of track shorter than the platform), another station, a junction, or a joint its tracks do not run on across,
/// named by what changes there (`Joint` where nothing names it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Meets {
    End,
    Station,
    Junction,
    Family,
    Joint,
}

impl Issue {
    /// `PlatformRoom` with no node reached and no figures: where nothing was walked.
    pub fn room(node: u32, meets: Meets) -> Issue {
        Issue::PlatformRoom { node, meets, at: u32::MAX, room: -1.0 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Issue {
    Geom { edge: u32, issue: GeomIssue },
    GroundOverWater { edge: u32, s: f64 },
    /// A segment drawn at ground level over water that has no room on land for a bridge's
    /// ramps (T-656); the drawing tool words it in place of `GroundOverWater`.
    BridgeNoRoom,
    /// `BridgeNoRoom` where the water is too near a station the segment starts or ends at (T-2414).
    BridgeNoRoomStation,
    /// `BridgeNoRoom` where the water is too near a junction, or track the segment branches off.
    BridgeNoRoomJunction,
    /// `BridgeNoRoom` where the water is too near the end of built track.
    BridgeNoRoomBuilt,
    /// A viaduct or cut and cover tunnel over more than `WATER_SPAN_MAX` of unbroken water (T-1930).
    WaterTooLong { edge: u32 },
    Crossing { e1: u32, e2: u32, x: f64, y: f64, overlap: bool },
    /// A crossing of a cable less than a level apart (`TrackSpec::ring`, `crossing_issue`).
    FlatCrossing { e1: u32, e2: u32 },
    NoSuchNode { node: u32 },
    NoSuchEdge { edge: u32 },
    /// T-4080: no such kept bus stop, or one placed outside the world.
    NoSuchKeep { keep: u32 },
    /// T-2797: the piece is only the track a station stands on; removing it would lay it back.
    StationTrack { edge: u32 },
    NoSuchLine { line: u32 },
    EdgeLoop { edge: u32 },
    Tracks { edge: u32 },
    Cable { edge: u32, why: &'static str },
    /// An edge end does not leave along the node's heading.
    NodeHeading { node: u32, edge: u32 },
    /// A station's two ends leave on one side (its track does not run through).
    NodeOneSided { node: u32 },
    NodeLevel { node: u32 },
    /// Removing a node that still has edges or a station.
    NodeInUse { node: u32 },
    /// A station on a node that has one already.
    StationPorts { node: u32 },
    /// T-3889: a station where tram track meets rail.
    StationFamily { node: u32 },
    JoinsOwnOnly { node: u32, kind: TrackKind },
    /// T-3378: a station on a busway (BRT stations go beside one).
    BuswayStation { node: u32 },
    KeepsKind { edge: u32, kind: TrackKind },
    /// A blueprint level change under a constructed station on piece `edge` (R78).
    BuiltStationLevel { edge: u32 },
    /// A station on a node where more than two pieces of track meet.
    StationJunction { node: u32 },
    PlatformLength { node: u32 },
    /// T-6067: station `node`'s platform runs into `meets` at node `at` (u32::MAX for none); `room`, the longest
    /// platform that fits between what stops it either way, m, or -1 where moving the station far enough would fit it
    /// (`Network::room_issue`).
    PlatformRoom { node: u32, meets: Meets, at: u32, room: f32 },
    PlatformNotLevel { node: u32 },
    PlatformCrossing { node: u32 },
    /// T-6945: track drawn, moved or reshaped across an existing platform on the same level, or a branch that
    /// would start beside one.
    TrackPlatformBlock { node: u32 },
    /// T-4037: a station's platform is not on a track of its piece (the piece or the track is gone).
    PlatformOffTrack { node: u32 },
    StationGroundOverWater { node: u32 },
    /// A line with fewer than two stops that has a path to run.
    LineStops { line: u32 },
    /// T-4374: a line stopping at one station twice in a row.
    StopTwice { line: u32, node: u32 },
    /// T-4374: a stop of a line that is no station (a ferry line's: no port).
    StopNotStation { line: u32, node: u32 },
    /// T-4374: a line's stops not along its path in order, or a path that does not start at the
    /// first stop and end at the last (a ferry route not calling at its ports).
    StopsOffPath { line: u32 },
    LinePath { line: u32 },
    /// T-3889: a line with no tram stop (a train line) would run on tram track.
    TramTrack { line: u32 },
    /// A port or BRT station among a train or tram line's stops.
    NoTrackStop { line: u32, node: u32 },
    /// A line's return run has no track to come back on: one-way track runs against it (T-3094).
    NoWayBack { line: u32 },
    /// A loop set both ways has no valid return lap (E26, T-6122).
    NoLapBack { line: u32 },
    /// T-5193: track joins the station to the line, but one-way track direction prevents reaching it.
    OneWayReach { line: u32 },
    PlatformTwice { line: u32 },
    /// T-3332: a line stops at a one-track station only on runs that pass it on the other track, or
    /// ends there arriving on the other track.
    OneTrackStop { line: u32, node: u32 },
    /// T-7496: a line's end asked to be served one way, but its trains can't run straight through it.
    TurnsBackHere { line: u32 },
    /// T-3332: a one-track station placed or switched where it cannot go: anywhere but track running
    /// through with the same tracks both sides, or on one-way single track.
    OneTrackHere { node: u32 },
    /// T-4765: passing tracks asked for at station `node`, where a way already stops at two platforms.
    PassingHere { node: u32 },
    /// T-3964, T-5273: Join to station refused at station `node`: no stop node of the other within the change walk
    /// (`JOIN_M`); one built and one a blueprint (they would share one); a port or a BRT station.
    JoinFar { node: u32 },
    JoinBuilt { node: u32 },
    JoinKind { node: u32 },
    /// T-3964: a stop node of a station of several going to one track while the station has a terminal or passing
    /// tracks (shared, so the others would lose them).
    OneTrackJoined { node: u32 },
    LineSchedule { line: u32 },
    DailyTaken { line: u32, sec: u32 },
    DailyFull { line: u32 },
    DailyGone { line: u32 },
    /// A split point too near a node or outside the edge.
    CutRoom { edge: u32 },
    PointOnCrossover { edge: u32 },
    /// T-3974: a crossover on piece `edge` that would be shorter than the S of 40 km/h or would lie on a station's platform.
    NoRoomForCrossover { edge: u32 },
    /// T-3975: line `line` cannot reach a stop or platform without crossovers; the placer has planned them as a pending offer.
    NeedCrossovers { line: u32 },
    /// T-3975: line `line` needs a crossover between stations `from` and `to`, but no free spot fits between them;
    /// `from == to` only for a turnback at one of the line's end stops; `to == u32::MAX` names no second station.
    NoRoomForCrossovers { line: u32, from: u32, to: u32 },
    /// A cut that would fall on a ramp: a node has one level, so a ramp is not split.
    SplitRamp { edge: u32, what: Placing },
    /// A node or PI nearer the poles than 85 degrees or past the antimeridian (Mercator frame,
    /// docs/world.md).
    OutsideWorld { x: f64, y: f64 },
    /// T-4024: Add a track refused on piece `edge`'s segment: `why`
    /// "Tight" (a curve too tight for the new outer track), "NoFit" (anything else, the most tracks a piece holds
    /// among them, T-4085), "Crossover" (a crossover's own track).
    AddTrack { edge: u32, why: &'static str },
    /// Construct with nothing left to construct (T-849).
    NothingToConstruct,
    /// A station building (T-2217, `building.rs`) with fewer than `building::MIN_CORNERS` or more than `building::MAX_CORNERS` corners, two
    /// corners in one place, or one outside the world.
    BuildingCorners,
    /// Two of a building's edges cross.
    BuildingEdgesCross,
    /// Two of a building's corners further apart than `building::REACH_M`.
    BuildingTooWide,
    /// Less floor than `building::MIN_M2`.
    BuildingTooSmall,
    /// A building over another one.
    BuildingOverlap { building: u32 },
    /// No constructed station's platform touches the building.
    BuildingNoStation,
    NoSuchBuilding { building: u32 },
    /// Track or a station upgrade at a port (T-2193): a port has neither.
    NotAtPort { node: u32 },
    /// A port's berth missing, outside the world or too far from its landing (T-2193).
    PortBerth { node: u32 },
    /// Track, a level, water or an upgrade other than Park and ride (kept from older saves) at a BRT station (T-3378).
    NotAtBrtStation { node: u32 },
    /// T-3963: the station tool's Island placed on single track (it goes between two tracks).
    IslandHere { node: u32 },
    /// T-7900: the station tool's Island on single track whose nearest other track is too far for one platform.
    IslandTooFar { node: u32 },
    /// T-3963: a platform placed over station `node` on 3 or more tracks, on tracks that all have one of its platforms.
    PlatformsThere { node: u32 },
    /// T-3976: station `node`'s platforms between tracks have no room to push them apart (`Network::station_spread`).
    NoRoomToSpread { node: u32, split: bool },
    /// T-4864: moving a station would stretch an existing passage past `PASSAGE_MAX_M`.
    PassageTooLong { a: u32, b: u32 },
    /// T-4864: placing a station on a node/edge with a pending `MovePlan`.
    PendingMove,
    /// T-7546: discarding a move whose planned track doesn't fit where the moved track is now.
    MoveKeepsTrack,
    /// T-5164: a manual crossover would overlap a station platform.
    CrossoverOnPlatform { edge: u32 },
    /// T-8607: only some of a piece's tracks were to be a railway of their own, and crossover `edge` runs over the others.
    CrossoverBetween { edge: u32 },
}

pub(crate) enum IssueTarget {
    Piece(u32),
    Pair([u32; 2]),
    Joint { node: u32, edge: Option<u32> },
    Station(u32),
    Passage([u32; 2]),
    Line(u32),
    Other,
}

impl IssueTarget {
    pub(crate) fn pieces(&self) -> &[u32] {
        match self {
            Self::Piece(e) | Self::Joint { edge: Some(e), .. } => std::slice::from_ref(e),
            Self::Pair(pair) => pair,
            Self::Joint { edge: None, .. } | Self::Station(_) | Self::Passage(_) | Self::Line(_) | Self::Other => &[],
        }
    }

    pub(crate) fn nodes(&self) -> &[u32] {
        match self {
            Self::Station(n) | Self::Joint { node: n, .. } => std::slice::from_ref(n),
            Self::Passage(pair) => pair,
            Self::Piece(_) | Self::Pair(_) | Self::Line(_) | Self::Other => &[],
        }
    }

    // Copy and rebuild can leave out the piece with a bad heading without losing the rest of its joint.
    #[cfg(feature = "track-api")]
    pub(crate) fn blamed_nodes(&self) -> &[u32] {
        if self.pieces().is_empty() { self.nodes() } else { &[] }
    }
}

/// What a refused cut was placing (`Issue::SplitRamp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placing {
    Station,
    Junction,
    Branch,
    Crossover,
    Point,
}

impl Issue {
    pub(crate) fn named(&self) -> IssueTarget {
        use Issue::*;
        use IssueTarget as Target;
        match *self {
            Geom { edge, .. } | GroundOverWater { edge, .. } | WaterTooLong { edge } | NoSuchEdge { edge }
            | StationTrack { edge } | EdgeLoop { edge } | Tracks { edge } | Cable { edge, .. } | KeepsKind { edge, .. }
            | BuiltStationLevel { edge } | CutRoom { edge } | PointOnCrossover { edge } | NoRoomForCrossover { edge }
            | CrossoverOnPlatform { edge } | CrossoverBetween { edge } | SplitRamp { edge, .. } | AddTrack { edge, .. } => Target::Piece(edge),
            Crossing { e1, e2, .. } | FlatCrossing { e1, e2, .. } => Target::Pair([e1, e2]),
            NodeHeading { node, edge } => Target::Joint { node, edge: Some(edge) },
            JoinsOwnOnly { node, .. } | NoSuchNode { node } | NodeLevel { node } | NodeInUse { node } => Target::Joint { node, edge: None },
            NodeOneSided { node } | StationPorts { node } | StationFamily { node } | BuswayStation { node }
            | StationJunction { node } | PlatformLength { node } | PlatformRoom { node, .. } | PlatformNotLevel { node }
            | PlatformCrossing { node } | TrackPlatformBlock { node } | StationGroundOverWater { node } | OneTrackHere { node }
            | PassingHere { node } | NotAtPort { node } | PortBerth { node } | NotAtBrtStation { node } | PlatformOffTrack { node }
            | NoRoomToSpread { node, .. } | PlatformsThere { node } | IslandHere { node } | IslandTooFar { node }
            | JoinFar { node } | JoinBuilt { node } | JoinKind { node } | OneTrackJoined { node } => Target::Station(node),
            PassageTooLong { a, b } => Target::Passage([a, b]),
            NoSuchLine { line } | LineStops { line } | StopTwice { line, .. } | StopNotStation { line, .. } | StopsOffPath { line }
            | LinePath { line } | TramTrack { line } | NoTrackStop { line, .. } | NoWayBack { line } | NoLapBack { line }
            | OneWayReach { line } | PlatformTwice { line } | OneTrackStop { line, .. } | TurnsBackHere { line } | LineSchedule { line }
            | DailyTaken { line, .. } | DailyFull { line } | DailyGone { line }
            | NeedCrossovers { line } | NoRoomForCrossovers { line, .. } => Target::Line(line),
            BridgeNoRoom | BridgeNoRoomStation | BridgeNoRoomJunction | BridgeNoRoomBuilt | NoSuchKeep { .. }
            | OutsideWorld { .. } | NothingToConstruct | BuildingCorners | BuildingEdgesCross | BuildingTooWide
            | BuildingTooSmall | BuildingOverlap { .. } | BuildingNoStation | NoSuchBuilding { .. }
            | PendingMove | MoveKeepsTrack => Target::Other,
        }
    }

    /// Every piece and node `named` gives, by another name.
    pub(crate) fn rename(&mut self, piece: impl Fn(u32) -> u32, node: impl Fn(u32) -> u32) {
        use Issue::*;
        match self {
            Geom { edge, .. } | GroundOverWater { edge, .. } | WaterTooLong { edge } | NoSuchEdge { edge }
            | StationTrack { edge } | EdgeLoop { edge } | Tracks { edge } | Cable { edge, .. } | KeepsKind { edge, .. }
            | BuiltStationLevel { edge } | CutRoom { edge } | PointOnCrossover { edge } | NoRoomForCrossover { edge }
            | CrossoverOnPlatform { edge } | CrossoverBetween { edge } | SplitRamp { edge, .. } | AddTrack { edge, .. } => *edge = piece(*edge),
            Crossing { e1, e2, .. } | FlatCrossing { e1, e2, .. } => (*e1, *e2) = (piece(*e1), piece(*e2)),
            NodeHeading { node: n, edge } => (*n, *edge) = (node(*n), piece(*edge)),
            PlatformRoom { node: n, at, .. } => (*n, *at) = (node(*n), node(*at)),
            JoinsOwnOnly { node: n, .. } | NoSuchNode { node: n } | NodeLevel { node: n } | NodeInUse { node: n }
            | NodeOneSided { node: n } | StationPorts { node: n } | StationFamily { node: n } | BuswayStation { node: n }
            | StationJunction { node: n } | PlatformLength { node: n } | PlatformNotLevel { node: n }
            | PlatformCrossing { node: n } | TrackPlatformBlock { node: n } | StationGroundOverWater { node: n } | OneTrackHere { node: n }
            | PassingHere { node: n } | NotAtPort { node: n } | PortBerth { node: n } | NotAtBrtStation { node: n } | PlatformOffTrack { node: n }
            | NoRoomToSpread { node: n, .. } | PlatformsThere { node: n } | IslandHere { node: n } | IslandTooFar { node: n }
            | JoinFar { node: n } | JoinBuilt { node: n } | JoinKind { node: n } | OneTrackJoined { node: n } => *n = node(*n),
            PassageTooLong { a, b } => (*a, *b) = (node(*a), node(*b)),
            _ => {}
        }
    }

    /// Name what was being placed on a refused cut on a ramp.
    pub(crate) fn placing(mut self, w: Placing) -> Self {
        match &mut self {
            Issue::CutRoom { edge } if w == Placing::Crossover => return Issue::NoRoomForCrossover { edge: *edge },
            Issue::SplitRamp { what, .. } => *what = w,
            _ => {}
        }
        self
    }
}

/// What the raw setters touched since the last `take_touch`.
#[derive(Clone, Debug, Default)]
pub struct Touch {
    pub joined: Vec<[u32; 3]>,
    pub built_edges: Vec<u32>,
    pub built_nodes: Vec<u32>,
    pub built_lines: Vec<u32>,
    pub nodes: Vec<u32>,
    pub edges: Vec<u32>,
    pub stations: Vec<u32>,
    pub lines: Vec<u32>,
    /// T-7203: of `lines`, those made or brought back, or whose stops, route or run times changed (`LineData::same_route`)
    pub route_lines: Vec<u32>,
    pub schedules: Vec<u32>,
    /// T-3521: lines whose weekend setting changed (`set_weekend`), which settle only the weekends
    pub weekend: Vec<u32>,
    /// T-3954: lines whose kept return run changed in `set_line`
    pub backs: Vec<u32>,
    pub paths_changed: bool,
    /// T-3378: a busway was added, changed or removed, so every bus line is timed again
    pub busways: bool,
    /// T-4080: where kept bus stops were made, moved or removed: the bus lines passing near place their stops again
    pub keeps: Vec<[f64; 2]>,
    /// T-4249: where a station was made or removed, built, made a BRT station or moved (from and to), and whether it
    /// was constructed or a BRT station before or after: what a bus line's stops read of it (`bus::lines_touched`)
    pub station_places: Vec<([f64; 2], bool, bool)>,
    /// T-4249: the routes of bus lines set, as they were and as they are, where the route or its stops' rules
    /// changed or the line came or went: the bus lines crossing one place their stops again
    pub bus_routes: Vec<Vec<[f64; 2]>>,
    /// T-4249: each node's ends as the last `derive` left them, and how many were constructed, kept at the first
    /// `set_edge` that changes them: what `derive` compares to tell the ends whose lines see a change, and where
    /// `set_edge` reads a returning end's side and rank (T-6253).
    pub ports_before: std::collections::HashMap<u32, (Ports, usize)>,
    /// T-5170: pieces whose stored station spreads changed since the last derive (old and new push pieces), so lines
    /// running on them are re-timed.
    pub spread_edges: Vec<u32>,
    /// What this edit laid (`Op::Laid`), moved in place by each `Op::Split` that follows it.
    pub laid: crate::track::ends::LaidEnds,
    /// `apply_host_edit`'s own splits, so notes taken before the edit can follow them once.
    pub(crate) cuts: Vec<crate::track::world::TrackRemap>,
    /// The splits in the op itself, made before those: for a note that hasn't counted them by reading the op.
    pub(crate) op_cuts: Vec<crate::track::world::TrackRemap>,
    /// The joins this edit made (`Op::JoinSpread`).
    pub(crate) joins: Vec<crate::track::world::TrackRemap>,
    /// What the tracks it took out of their pieces (`Op::Carve`) were part of.
    pub(crate) carved: crate::track::world::CarvedFrom,
}

/// What `derive` rebuilt.
#[derive(Clone, Debug, Default)]
pub struct Derived {
    /// Only these sorted line ids have a fresh `line_broken` for this pass.
    pub(crate) checked: Vec<u32>,
    /// A held build cannot refund a decrease in the neighbours' built spread value.
    pub(crate) refresh_delta: f64,
    pub built_moved: Vec<u32>,
    pub built_crossings: bool,
    pub edges: Vec<u32>,
    pub nodes: Vec<u32>,
    /// Positions of crossings removed or added, and their tram tracks (`crossing_trams`).
    pub crossings: Vec<[f64; 3]>,
    /// Single track whose way (`Network::edge_way`) changed (T-3137); also in `edges`.
    pub ways: Vec<u32>,
    /// T-4249: of `edges`, those a line on them reads a change of: set (`Touch::edges`), of another shape or time,
    /// a way changed, or with an end where the ports or moves a line through it reads changed. A station on track no
    /// line runs over re-derives every edge at that track's ends, and leaves them all as they were.
    pub moved: Vec<u32>,
    /// T-4037: of `edges`, the pieces only cut again (an anchor placed or removed on them): their shape and tracks as
    /// they were, only their parts new. Sorted.
    pub recut_only: Vec<u32>,
    /// T-6480: pieces whose drawn rails (spreads and end-node neighbours carrying lead ramps) may
    /// have moved. Sorted.
    pub rails: Vec<u32>,
    /// The lines an edit has to rebuild, sorted: found once, as each step of the edit applies (`TrackWorld::note_lines`).
    /// Empty on a trial.
    pub(crate) lines: Vec<u32>,
}

pub struct Network {
    /// The frame's origin (T-125, `frame.rs`).
    pub origin_lon: f64,
    pub origin_lat: f64,
    /// Which frame the metres are in: `Equirect` for every network made before T-125.
    pub frame_kind: FrameKind,
    frame: Frame,
    /// Running side from the city pack: right in the US, left in Japan and the UK.
    pub right_hand: bool,

    pub node_alive: Vec<bool>,
    pub node_x: Vec<f64>,
    pub node_y: Vec<f64>,
    pub node_level: Vec<Lv>,
    pub node_flying: Vec<bool>,
    /// T-3959: the stations by id (`Station`, T-4043: `StationId`), None where free (`net/stations.rs`).
    pub(crate) stations: Vec<Option<Station>>,
    station_free: Vec<u32>,
    /// T-4043: per node, the station it is a stop node of (`NO_STATION` none).
    pub(crate) node_station: Vec<u32>,
    /// T-3959: the platforms by id (`PlatformId`, T-4517), None where free.
    pub(crate) platforms: Vec<Option<Platform>>,
    platform_free: Vec<u32>,
    /// T-4517: per node, its platforms' ids: along its axis, against it, then the rest.
    pub(crate) node_platforms: Vec<Vec<u32>>,
    pub node_ports: Vec<Ports>,
    /// Derived: the compile (`compile.rs`): every piece's tracks, each track end's place across its node, the moves.
    pub dg: Compiled,
    /// Derived: the derived edges runs read where a track is cut inside its piece (`derived.rs`).
    pub dedges: super::derived::DerivedEdges,
    /// Derived: the stub turns, reversing on one-way multi-track down to the next crossover (`stubturn.rs`, T-5415).
    pub stubs: super::stubturn::StubTurns,
    pub(super) stub_parts: std::collections::BTreeMap<u32, super::stubturn::StubTurns>,
    /// Derived: the track heading through the node.
    pub node_heading: Vec<f64>,
    node_free: Vec<u32>,

    pub edge_alive: Vec<bool>,
    pub edge_a: Vec<u32>,
    pub edge_b: Vec<u32>,
    pub edge_tracks: Vec<u8>,
    /// Constructed; false = blueprint.
    pub edge_built: Vec<bool>,
    pub edge_day: Vec<u32>,
    /// The blueprint edge is switched off (T-333).
    pub edge_off: Vec<bool>,
    pub edge_pis: Vec<Span>,
    pub edge_kind: Vec<TrackKind>,
    pub edge_sep: Vec<bool>,
    /// T-4031: `EdgeData::tracks`; `edge_tracks` is their count.
    pub edge_recs: Vec<Tracks>,
    /// T-3405: `EdgeData::limit`.
    pub edge_limit: Vec<u16>,
    /// T-3027: `EdgeData::ramp`.
    pub edge_ramp: Vec<u16>,
    /// `EdgeData::shift`.
    pub edge_shift: Vec<[EndShift; 2]>,
    /// T-3949: `EdgeData::bundle`.
    pub edge_bundle: Vec<Bundle>,
    /// Derived with `edge_bundle`: each bundle's live pieces.
    pub(crate) bundle_members: std::collections::HashMap<u32, Vec<u32>>,
    /// The next id `new_bundle` gives out.
    pub(crate) next_bundle: u32,
    /// T-3949: the pieces' bundles are the player's, as drawn and saved (`LBN1`). False for a network decoded from a
    /// save from before bundles until its load finds them (`legacy::find_bundles`), and for one a tool builds
    /// (`realsave`), whose save then carries no `LBN1`, so its load finds them too.
    pub bundles_known: bool,
    /// T-3974: the pieces a save from before drawn crossovers marked as a crossover's diagonal (T-338), kept only
    /// until `TrackWorld::reload_with` has found bundles without them. They loaded as plain pieces limited to 50 km/h.
    pub loaded_crossovers: Vec<u32>,
    /// The crossovers the game laid (`net/planned_xo.rs`), each by its piece and the end id its track starts with, which no
    /// other gets: only these go when unused, never one the player drew. Saved as TWT7 bundle flag bit 9 (`name_loaded_turnbacks`).
    pub(crate) placed_turnbacks: std::collections::HashSet<(u32, u32)>,
    /// T-5049: whether an edit to a line's stops lays the crossovers it needs, planned (the player's setting). On by default
    /// in tests too, so they route as the game does; tests of bare routing call `set_auto_crossovers(false)`.
    pub(crate) auto_crossovers: bool,
    /// T-4798: with `auto_crossovers` off, still lay the crossovers lines turn back over (tests of that layer alone).
    #[cfg(test)]
    pub(crate) auto_turnbacks: bool,
    /// Set only while `TrackApi::load` derives a save from before full cycles were checked (`save::OLD_CYCLES`),
    /// so its lines are judged as that save's build judged them until the load mends them. Never saved.
    pub(crate) cycle_lenient: bool,
    /// Derived (T-3137): the way single track's run takes by itself (`ways.rs` `derive_ways`): 0
    /// both, 1 a to b, 2 b to a.
    pub edge_infer: Vec<u8>,
    pub edge_len: Vec<f64>,
    pub edge_pieces: Vec<Span>,
    pub edge_vert: Vec<Span>,
    pub edge_water: Vec<Span>,
    /// Derived: chainage spans of ground that is not flat, `[s0, s1, class]` (T-1270).
    pub edge_terrain: Vec<Span>,
    /// Derived: chainages of the roads the alignment crosses, `[s, weight]` (T-1929).
    pub edge_roads: Vec<Span>,
    pub edge_cost: Vec<f64>,
    /// Time to run the edge at its speed limits, no acceleration (for routing). On a high-speed piece, its high-speed
    /// tracks'.
    pub edge_time: Vec<f64>,
    /// Derived with `edge_time`: the time on the ordinary tracks of each high-speed piece that has some.
    ordinary_time: std::collections::HashMap<u32, f64>,
    edge_free: Vec<u32>,
    pub pis: Pool<Corner>,
    pub(crate) edge_laid_ramps: Vec<Span>,
    pub(crate) laid_ramps: Pool<LaidRamp>,
    pub pieces: Pool<Piece>,
    pub verts: Pool<[f64; 2]>,
    pub water: Pool<[f64; 2]>,
    pub terrain_spans: Pool<[f64; 3]>,
    pub road_spans: Pool<[f64; 2]>,

    pub line_alive: Vec<bool>,
    pub line_day: Vec<u32>,
    /// T-3980: per line, whether it is on exact stops (`LineData::exact`).
    pub line_exact: Vec<bool>,
    /// Per line, its `LineData::circuit`.
    pub line_circuit: Vec<Circuit>,
    /// T-5834: per line, a point on each removed auto-laid crossover (`LineData::xo_drops`).
    pub line_xo_drops: Vec<Vec<[f64; 2]>>,
    /// Per line, `LineData::xo_taken`.
    pub line_xo_taken: Vec<Vec<u32>>,
    /// Read cache of the runs' one-way stops (`write_line_views`).
    pub line_ones: Vec<Vec<(u32, u8)>>,
    pub(super) line_beside: Vec<bool>,
    /// Read cache of the runs' platform picks (`write_line_views`), read by `plat_uses` and run matching.
    pub line_plats: Vec<Vec<(u32, u8, u8)>>,
    pub load_table: LoadTable,
    /// T-4013: per line, its boarding-only and getting-off-only stops (`LineData::only`).
    pub line_only: Vec<Vec<(u32, u8)>>,
    /// T-3954 (05-sim section 6): per rail line, its return run where the partner lookup fails, routed once and kept
    /// (`Network::back_run`) until an edit touches the line, a stop of it, or a piece either run runs over; None where
    /// the return is the lookup, or none was found (then it is looked for again after every edit). Saved with the
    /// line; stored as `LineData::back` so an undo puts it back with the line.
    pub line_back: Vec<Option<RoutedBack>>,
    pub line_one_way: Vec<bool>,
    /// T-5729 / T-5667: `LineData::loop_kind`.
    pub line_kind: Vec<LoopKind>,
    pub line_limit: Vec<u16>,
    /// T-3758: `LineData::fare_dist`.
    pub line_fare_dist: Vec<bool>,
    /// T-3521: `LineData::weekend`.
    pub line_weekend: Vec<Weekend>,
    /// By line id, what full track took off the lines it cut. A deleted line keeps its entry, for the undo: no id is given
    /// out twice. Saved in `LWT1`.
    pub(crate) line_lost: LostLines,
    /// T-3521: each line's settled rates on weekends, as `line_tph` on weekdays
    /// (`TrackWorld::settle_counts`): every line's, since a line running its weekday trains then
    /// still shares the track with lines that do not. Read only where `rest_solved` says so.
    pub line_tph_rest: Vec<[f32; SLOTS]>,
    /// T-3521: weekends were settled on their own, as some line runs other trains then. Otherwise
    /// every line runs its weekday rates then, at no settle's cost.
    pub rest_solved: bool,
    /// `settle_kept` of the weekend settle.
    pub settle_kept_rest: Vec<(u32, usize, u32, u64, u32)>,
    pub line_name: Vec<String>,
    pub line_symbol: Vec<String>,
    pub next_line_number: u32,
    /// What is stamped on an element constructed now (T-2871): `DAY_UNKNOWN` until the clock
    /// worker sets it (`TrackApi::set_game_day`).
    pub today: u32,
    pub line_colour: Vec<u32>,
    pub line_stops: Vec<Span>,
    pub line_path: Vec<Span>,
    pub line_tph: Vec<[f32; SLOTS]>,
    pub line_trains: Vec<Option<[u32; 3]>>,
    pub line_auto: Vec<Option<[u32; 3]>>,
    /// T-1787: `line_tph` holds settled rates (a settle has run, or a save carried them), so a save
    /// writes them to the bit in `LRT1`
    pub rates_settled: bool,
    /// T-1787: the rates came from a save's `LRT1`, so loading settles from them with an edit's
    /// quick settle, a no-op when nothing changed; without it a load settles fully, as before
    pub rates_from_save: bool,
    /// The lines and levels the last settle left circling (`TrackWorld::settle_counts`): line, level,
    /// rate and round trip bits, trains. Saved with the rates, so a load keeps them settled.
    pub settle_kept: Vec<(u32, usize, u32, u64, u32)>,
    pub line_cars: Vec<u8>,
    pub line_pick: Vec<TrainType>,
    /// Per line: its bus route (T-1464), None for a rail line.
    pub line_bus: Vec<Option<BusRoute>>,
    /// One-based marks survive undo even when the answer arrives after another edit.
    pub stop_names: Vec<String>,
    /// Per line: its ferry route (T-2193), None for any other line.
    pub line_ferry: Vec<Option<FerryRoute>>,
    pub line_group: Vec<u32>,
    pub line_group_name: Vec<String>,
    pub line_group_look: Vec<GroupLook>,
    pub line_group_outer: Vec<Vec<OuterGroup>>,
    /// T-1813: the Lines and Stations tabs' hand order, by line and by node id: 1 first, 0 for none.
    /// Outside the undo history, like the sort it replaces.
    pub line_rank: Vec<u32>,
    pub node_rank: Vec<u32>,
    /// T-1925: by line id, how many seconds after its pattern's own times each level's departures
    /// leave, so lines sharing track or a flat junction do not leave together (`spacing::place`);
    /// shorter than a missing entry is 0. Outside the undo history; saved in `LPH1`.
    pub line_phase: Vec<[f32; SLOTS]>,
    /// T-2972: by line id, the share of a headway line's spare time (`Service::spare`) its trains
    /// stand at the end of run 0 (its last stop) per level, the rest at its first: where it stands
    /// times the reverse departures (`spacing::place`); 0.5 where none is set. Outside the undo
    /// history; saved in `LSP1`.
    pub line_split: Vec<[f32; SLOTS]>,
    /// T-3735: `line_phase` and `line_split` of the weekends, placed on the weekends' rates where a
    /// line's differ from its weekdays' (`TrackWorld::place_weekend`), a copy of the weekdays' for
    /// every other line. Read only where `rest_solved` says so; empty (or short): the weekdays'.
    /// Saved in `LWP1`.
    pub line_phase_rest: Vec<[f32; SLOTS]>,
    pub line_split_rest: Vec<[f32; SLOTS]>,
    /// The lines a save from an older version holds to another line's headway at a merge on weekends (`LPC1`, `LPD1`,
    /// `LWP1`), whose weekends the load settles again (`TrackWorld::stale_weekend_lines`); empty after it.
    pub held_rest_old: std::collections::BTreeSet<u32>,
    /// T-3742: by line id, the offset (s) a player nudged each slot's departures by from where the spacing placed them,
    /// None where not held. A held slot is never placed again (`spacing::place`): its `line_phase` (and on weekends
    /// `line_phase_rest`) already includes the offset, which is kept raw (wrapped by the headway only when shown). In
    /// the undo history (`Op::Nudge`); saved in `LOF1`.
    pub line_offset: Vec<[Option<f32>; SLOTS]>,
    /// T-4510: `line_offset` for weekends: the offset a weekend row is held at, and in `line_hold_rest` the weekend
    /// departure phase it is held at (`weekend_phase_of`: read over whatever the weekend would run otherwise, so a
    /// line running its weekday departures on weekends has its own weekend phase only for the slots held). Held
    /// through edits like the weekdays'; undone with `Op::Nudge`; saved in `LOF1` too.
    pub line_offset_rest: Vec<[Option<f32>; SLOTS]>,
    pub line_hold_rest: Vec<[f32; SLOTS]>,
    /// T-4550: by line id, the trains the player moved off their pattern (`moves::Move`: their own and those moved with
    /// another train, T-4545 and T-4548), sorted, waiting ones included: what an edit keeps and an undo gives back
    /// (`Op::MoveTrain`, `TrackWorld::set_moves`). The service runs them clamped to the room each train has now
    /// (`Service::moves`, `TrackWorld::clamp_moves`). Saved in `LMV1`.
    pub line_moves: Vec<super::moves::Moves>,
    /// T-4550: by line id, auto-space on (T-4554: the line's trains moved to even out the gaps at the stops it shares).
    /// Saved in `LMV1`; until T-4554 only a load sets it.
    pub line_autospace: Vec<bool>,
    /// T-5116: by line id, exact daily departure lists (`daily::DailySchedule`), when the line is in Exact mode.
    /// In the undo history (`Op::DailySchedule`); saved in `LEX1`.
    pub line_daily: Vec<Option<std::rc::Rc<super::daily::DailySchedule>>>,
    /// While the weekends' departures are placed (`TrackWorld::place_weekend`): `offset_at` reads the weekend holds,
    /// the spacing keeping those slots where they stand, and no weekend phase is read over the weekdays'.
    pub placing_rest: bool,
    /// T-1925: `line_phase` is placed (a save carried it, or a load placed every line), so a
    /// reload keeps it rather than placing every line
    pub phases_placed: bool,
    /// T-7192/T-7202: by line id and slot, whole gaps a line stands longer at each run's end
    /// (`Some([k0, k1])`), or `None` (no gaps on headway slots; `floor` on count slots). Written
    /// only by the search an edit owes (`TrackWorld::retime`), read unchanged by everything else;
    /// saved in `LEK1`.
    pub line_end_k: Vec<[Option<[u32; 2]>; SLOTS]>,
    /// T-7192/T-7202: loaded from a save below `save::END_GAPS_LEVEL`; `rebuild_service` takes it
    /// and owes every line one search on its first load.
    pub end_k_old: bool,
    /// T-3542: the slot serving each period (`period_slot`). Every line sets three rows, so it is
    /// `PERIOD_SLOT_3`; a test may set every period its own slot to work all five out
    /// (`set_period_slot`). With the slots it uses, in order, and how many, as `slots` reads them.
    period_slot: [usize; 5],
    slot_list: ([usize; SLOTS], usize),
    /// T-3542: the rows (3, 4 or 5) a line following the game's sets its trains in.
    pub rows_default: u8,
    /// `LineData::rows` and `x` by line.
    pub line_rows: Vec<u8>,
    pub line_x: Vec<Extra>,
    /// T-3542: the hours (`params::Cuts`) a line following the game's splits its day at.
    pub hours_default: Cuts,
    /// Derived (`refresh_slots`), by line: how its hours fall into the slots, None where every slot
    /// is one of its rows alone, the one its periods have at the default hours (the default hours
    /// always), so those lines take the paths they took before hours could move.
    line_mix: Vec<Option<Box<Mix>>>,
    /// The lines whose `Mix` the last `refresh_slots` changed.
    pub mix_moved: Vec<u32>,
    #[cfg(test)]
    slots_pinned: bool,
    /// The lines a test gave other times than their type's (`stands`).
    #[cfg(test)]
    odd_stands: std::collections::HashMap<u32, (f32, f32)>,
    /// Derived: the path uses a deleted edge or no longer fits the stops.
    pub line_broken: Vec<bool>,
    pub stops: Pool<u32>,
    pub paths: Pool<PathEntry>,

    /// Stations the player linked into one complex by hand (T-197): node pairs, smaller id first.
    /// Not part of the undo history (a setting, like fares); a pair whose node is no longer a
    /// station is ignored (`links_live`) and not saved.
    pub links: Vec<[u32; 2]>,
    /// Stations the player separated (T-4048): node pairs, smaller id first, that the distance rule
    /// (`near_enough`) does not join; a link or a building still does. In the undo history
    /// (`Op::Apart`); a pair whose node is no longer a station is ignored (`apart_live`) and not saved.
    pub apart: Vec<[u32; 2]>,
    /// T-4826: the track connections at each node, by node id: pairs of track end ids (`TrackRec::end`), the lower first,
    /// set whole by `Op::Conns`. A pair naming an end no longer at its node is inert (`net/conns.rs`).
    pub node_conns: Vec<Vec<(u32, u32)>>,
    /// T-4826: one past the largest track end id ever seen (raised by `set_edge` and `set_conns`), where a tool starts
    /// taking new ids; never lowered, so an id is not used for two ends.
    pub next_end: u32,
    /// The station buildings (T-2217, `building.rs`) by id, None where one was removed. Outside the
    /// undo history, like the links; saved in `BLD1`, renumbered densely.
    pub buildings: Vec<Option<super::building::Building>>,
    /// T-4080: the kept bus stops (`bus::keep`) by id, None where one was removed; set only through `set_keep`.
    /// Saved in `LBK1`, renumbered densely.
    pub keeps: Vec<Option<super::bus::keep::KeptStop>>,
    keep_free: Vec<u32>,
    /// T-4080: counts the changes to the kept stops (names and connections too), for the clock worker to read
    /// them again after an edit, undo or redo; not saved.
    pub keep_epoch: u32,

    pub crossings: Vec<Crossing>,
    pub grid: Grid,
    /// CSR by edge id: lines whose path uses the edge, ascending.
    pub edge_lines_off: Vec<u32>,
    pub edge_lines: Vec<u32>,
    pub water_mask: Box<dyn WaterMask>,
    /// The terrain grids installed (T-1270): from the clock worker, not saved, and carried over to a
    /// loaded network like the water mask.
    pub terrain: Terrain,
    /// The road tiles installed (T-1929): from the clock worker, not saved, and carried over to a
    /// loaded network like the terrain.
    pub roads: Roads,
    /// The street speeds installed (T-1577, `streets.rs`): from the clock worker, not saved, and carried
    /// over to a loaded network like the terrain.
    pub streets: super::streets::Streets,
    /// Each region's local time (T-309, `localtime.rs`): from the clock worker, not saved, and
    /// carried over to a loaded network like the water mask.
    pub time_zones: super::localtime::TimeZones,
    pub touch: Touch,
    /// None until the worker has read the whole network. Trials may over-report pieces.
    pub(crate) track_changes: Option<std::collections::BTreeSet<u32>>,
    /// T-1382: the nodes whose station name was set since `take_name_changes`, for the clock
    /// worker's cache of names; `names_all` while nothing has been taken from this network yet.
    names_changed: Vec<u32>,
    names_all: bool,
    /// Edge prices moved by a water mask installed, since `take_repriced`: every line's row is read again.
    repriced: bool,
    /// T-4299: the edges whose price moved outside an edit (a road tile, water, terrain), since `take_priced`
    priced: Vec<u32>,
    /// T-1540: whether each node lies on water, kept as (x, y, mask epoch, answer) and used only
    /// while the node is where it was and the mask the one it was asked of (`node_is_wet`).
    node_wet: std::cell::RefCell<Vec<(f64, f64, u32, bool)>>,
    /// Counts the masks installed, so a kept answer from an earlier mask is not used.
    mask_epoch: u32,
    /// Off: every node is asked of the mask each time (the rows check compares the two).
    pub wet_cache: bool,
    /// T-3378: every BRT line's lanes (`brt_lanes`), kept with a hash of everything it was worked out from.
    brt_lanes: std::cell::RefCell<Option<(u64, std::sync::Arc<(super::bus::lanes::Lanes, u32)>)>>,
    /// The same grid serves construction and speed, including during blueprint pricing.
    busways: std::cell::RefCell<Option<(u64, std::sync::Arc<super::bus::busway::Busways>)>>,
    /// Set while the blueprint is priced so its active busways count as built.
    busways_planned: std::cell::Cell<bool>,
    /// T-5170: flat index over stored `Station::spread` pushes (`spread_all`), rebuilt lazily in O(pushes).
    spread_index: std::cell::RefCell<Option<std::sync::Arc<spread::Spreads>>>,
    /// What Construct will store there for the platforms waiting for it. Never saved, and only drawing reads it.
    held: spread::HeldSpreads,
    /// What a hover on this network has worked out so far. Dropped wherever `StopMemo` is.
    pub(in crate::track) hover: super::hover::Hover,
    /// T-5170: whether stored station spreads are populated (true for new networks and saves with `LSS1`; false for
    /// older saves until `init_legacy_spreads` computes them once on load).
    pub spreads_known: bool,
    /// Whether the loader still has to store the drawn ends. Never saved.
    pub ends_state: EndsState,
    /// T-5600: whether its stored sides and slots read node axes as a save below `save::AXIS_LEVEL` did (the lowest
    /// end's), until `remap::home_saved` turns them once on load. Never saved.
    pub axes_old: bool,
    /// T-5600: what that load found: station nodes it turned, and nodes whose sides changed other than by turning.
    pub axes_turned: [u32; 2],
    /// T-5656: whether its platform faces are stored against the compass, as a save below `save::FACE_LEVEL` did,
    /// until `faces_onto_pieces` turns them once. Never saved.
    pub faces_old: bool,
    /// T-5729: whether `line_balloon` still needs filling once from `lap_kind` on the next derive: an older save below
    /// `save::BALLOON_LEVEL`, or lines laid before the first derive (`real_finish::loop_kinds`). Never saved.
    pub balloons_old: bool,
    pub single_balloons_old: bool,
    pub legacy_old: bool,
    /// Save written by a 0.4 build (`OLD_STATION_WAYS < level <= LEGACY_04_LEVEL`). Never saved.
    pub legacy_04: bool,
    /// Save or clip at `OLD_STATION_WAYS` (18) or below, where `pin_station_runs` pins station runs two-way. Never saved.
    pub station_ways_old: bool,
    /// A save or clip below `save::STORED_JOINS_LEVEL` still using its original joins. Never saved.
    pub conns_old: bool,
    /// Opened from a save below `save::LIT_LEVEL`, whose lines' ends have no list of their own yet, until `light_old_ends`.
    /// Never saved.
    pub ends_old: bool,
    /// Until the first settle, older runs still distinguish a one-way call from a pass.
    pub one_way_marks_old: bool,
    /// Below `save::LINKED_ENDS_LEVEL` until the first resettle or paste.
    pub links_old: bool,
    /// Legacy Left/Right side joins decoded from older saves (`edge << 1 | end`, `left`), used only by the load pair
    /// repair (`pair_window`/`off_track_in`) and split-direction migration (`store_old_side_ways`),
    /// then cleared right after. Never saved.
    pub old_side_joins: Vec<(u32, bool)>,
    /// T-4864: pending geometry moves for constructed track and stations, held until Construct (`LMP1`).
    pub move_plan: move_plan::MovePlan,
    /// Older saves need the restored joins to identify crossovers once on load. Never saved.
    pub(crate) unmarked_crossovers: bool,
    /// Saves below `BRANCH_BODY_LEVEL` need single-track branch ends marked once on load. Never saved.
    pub(crate) unmarked_branches: bool,
}

/// Only saves from before stored track ends need a first pass in the drawn frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndsState {
    /// Below `save::ENDS_LEVEL`, until `TrackWorld::store_missing_ends` runs.
    None,
    /// Ready for edits. A stored ramp from an older save may still include a station push.
    PushFree,
}

/// T-798: a line whose last stop is its first is a loop. A circle carries straight on through
/// the first stop; a balloon turns back there.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LoopKind {
    #[default]
    None,
    Circle,
    Balloon,
}

/// The `LoopKind` of `stops` given a line's stored `balloon` flag (open stops are always `LoopKind::None`).
pub fn stops_loop_kind(stops: &[u32], balloon: bool) -> LoopKind {
    if stops_closed(stops) {
        if balloon { LoopKind::Balloon } else { LoopKind::Circle }
    } else {
        LoopKind::None
    }
}

/// A line path entry (T-4033, T-4037): a piece, one of its tracks by key (`TrackRec::key`), a part of that track and a
/// direction (0 a to b), as `TAG | piece << 21 | part << 5 | key << 1 | dir`. Part k is the window between the k-th
/// and (k + 1)-th cut along the piece (`Network::recut`; an anchor cuts every track of its piece, so part k is the
/// same window on every track); part 0 is the whole track where the piece is not cut. A newtype, so port codes
/// (`Ports::end`, `edge << 1 | end`) and the app's entries (`app_entry`) cannot be taken for one; the tag stays for the
/// raw value (`raw`) the save and fingerprints see. Ordered by piece, part, key, dir: where every part is 0, the
/// order of the `u32` entries before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PathEntry(u64);

pub const ENTRY_TAG: u64 = 1 << 63;
/// Parts per piece a path entry can name.
pub const MAX_PARTS: u32 = 1 << 16;

impl PathEntry {
    /// The packed value (for hashes and tests); `from_raw` takes it back.
    pub fn raw(self) -> u64 {
        self.0
    }
    pub fn from_raw(v: u64) -> PathEntry {
        if cfg!(test) {
            assert!(v & ENTRY_TAG != 0, "{v:#x} is not a path entry");
        }
        PathEntry(v)
    }
    /// A key ordering entries by their app entry (`app_entry`), then as entries (part, then key): the route search's
    /// tie order, so equal-time routes come out as when entries named only a piece. `from_app_order` takes it back.
    pub fn app_order(self) -> u64 {
        (path_edge(self) as u64) << 21 | (path_dir(self) as u64) << 20 | (part_field(self) as u64) << 4 | path_key(self) as u64
    }
    pub fn from_app_order(k: u64) -> PathEntry {
        entry_field((k >> 21) as u32, (k & 15) as u8, (k >> 4 & (MAX_PARTS as u64 - 1)) as u32, (k >> 20 & 1) as u32)
    }
}

pub fn entry(piece: u32, key: u8, dir: u32) -> PathEntry {
    entry_part(piece, key, 0, dir)
}

pub fn entry_part(piece: u32, key: u8, part: u32, dir: u32) -> PathEntry {
    assert!(part < 256);
    entry_field(piece, key, part, dir)
}

pub(super) fn entry_field(piece: u32, key: u8, part: u32, dir: u32) -> PathEntry {
    if cfg!(test) {
        assert!(piece < 1 << 26 && key < 16 && part < MAX_PARTS && dir < 2, "entry_part({piece}, {key}, {part}, {dir})");
    }
    PathEntry(ENTRY_TAG | (piece as u64) << 21 | (part as u64) << 5 | (key as u64) << 1 | dir as u64)
}

pub fn path_edge(p: PathEntry) -> u32 {
    ((p.0 & !ENTRY_TAG) >> 21) as u32
}
pub fn path_dir(p: PathEntry) -> u32 {
    (p.0 & 1) as u32
}
/// The key of the track a path entry runs on.
pub fn path_key(p: PathEntry) -> u8 {
    (p.0 >> 1 & 15) as u8
}
/// The part of its track a path entry runs over (0 on a piece no anchor cuts).
pub fn path_part(p: PathEntry) -> u32 {
    part_field(p) & 255
}

pub(super) fn part_field(p: PathEntry) -> u32 {
    (p.0 >> 5 & (MAX_PARTS as u64 - 1)) as u32
}

/// In piece order, independent of travel direction. Zero keeps the anchor part's own end.
pub(super) fn path_span(p: PathEntry) -> [u32; 2] {
    let span = part_field(p) >> 8;
    [span >> 4, span & 15]
}

pub(super) fn with_span(p: PathEntry, [a, b]: [u32; 2]) -> PathEntry {
    assert!(a.max(b) <= super::tracks::MAX_BLUEPRINT_NODES as u32);
    entry_field(path_edge(p), path_key(p), path_part(p) | (a << 12) | (b << 8), path_dir(p))
}

pub(super) fn with_field(p: PathEntry, field: u32) -> PathEntry {
    entry_field(path_edge(p), path_key(p), field, path_dir(p))
}

/// The same track, part and direction on piece `e` (a piece renumbered).
pub fn with_piece(p: PathEntry, e: u32) -> PathEntry {
    entry_field(e, path_key(p), part_field(p), path_dir(p))
}

/// The same piece, part and direction on the track keyed `key` (a rekey: part k is the same window on every track).
pub fn with_key(p: PathEntry, key: u8) -> PathEntry {
    entry_field(path_edge(p), key, part_field(p), path_dir(p))
}

/// The same piece, track and direction on part `part`.
pub fn with_part(p: PathEntry, part: u32) -> PathEntry {
    entry_part(path_edge(p), path_key(p), part, path_dir(p))
}

/// A path entry as the app and the fingerprints read it, `edge << 1 | dir`: the track and part go (stage d sends the
/// track apart, `line_path` the part's window).
pub fn app_entry(p: PathEntry) -> u32 {
    path_edge(p) << 1 | path_dir(p)
}

/// A path as the app's entries, the parts of a track run in a row as one (`app_groups`).
pub fn app_path(path: &[PathEntry]) -> Vec<u32> {
    app_groups(path).into_iter().map(|r| app_entry(path[r.start])).collect()
}

/// T-4037: the entries of `path` each of `app_path`'s entries stands for, as index ranges: the parts of a track a
/// path runs over in a row are one app entry, since the app draws whole pieces (until it clips lines to their
/// windows, `TrackApi::line_path_windows`).
pub fn app_groups(path: &[PathEntry]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = vec![];
    for (i, &p) in path.iter().enumerate() {
        match out.last_mut() {
            Some(r) if app_entry(path[r.end - 1]) == app_entry(p) => r.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

/// Where each stop falls in a path's node list: the earliest matching that stops at every index
/// in `must` (the nodes where the path turns back, T-797: a train reverses only at a stop). None
/// if there is none. Without `must`, the plain greedy match.
pub fn match_stops(nodes: &[u32], stops: &[u32], must: &[usize]) -> Option<Vec<usize>> {
    let (n, m) = (nodes.len(), stops.len());
    if must.is_empty() {
        let mut out = Vec::with_capacity(m);
        let mut k = 0;
        for &s in stops {
            while k < n && nodes[k] != s {
                k += 1;
            }
            if k == n {
                return None;
            }
            out.push(k);
            k += 1;
        }
        return Some(out);
    }
    if m == 0 || n == 0 {
        return None;
    }
    let mut is_must = vec![false; n];
    for &k in must {
        if k < n {
            is_must[k] = true;
        }
    }
    // suf[j * n + k]: stop j at node k, and stops j.. can all be matched after it, no must skipped
    let mut suf = vec![false; m * n];
    suf[(m - 1) * n + n - 1] = nodes[n - 1] == stops[m - 1];
    for j in (0..m - 1).rev() {
        let mut avail = false;
        for k in (0..n).rev() {
            suf[j * n + k] = avail && nodes[k] == stops[j];
            let next = suf[(j + 1) * n + k];
            avail = if is_must[k] { next } else { avail || next };
        }
    }
    if !suf[0] {
        return None;
    }
    let mut out = vec![0usize];
    for j in 1..m {
        let prev = out[j - 1];
        let mut k = prev + 1;
        while k < n && !suf[j * n + k] {
            if is_must[k] {
                return None;
            }
            k += 1;
        }
        if k == n {
            return None;
        }
        out.push(k);
    }
    Some(out)
}

// the track-level modules the methods name as `super::x`, now one level down
use super::{building, bus, ferry, frame, streets, upgrades};

mod service;
pub(crate) use service::{at_least, kept_slice, row_numbers, LineAsk, LineSchedule, LineTables, LostLines, LostRows};
mod store;
mod append;
pub(in crate::track) use append::Offsets;
pub(crate) mod rail_end;
pub use rail_end::{EndShift, NodePlace};
pub(crate) use rail_end::{junctions_own, parts_across, RailEnd, StraightJoint};
mod beside;
mod stations;
pub(crate) use stations::PlatformOn;
pub use stations::HomePick;
pub(crate) use stations::{END_PAD, PlatformChain, PlatformHop, PlatformStop};
mod edit;
mod derive;
pub(crate) use derive::{end_side, LineChecks, RANK_D};
mod validate;
pub(crate) use validate::FarEnd;
mod costs;
pub(crate) use costs::ConstructionBill;
mod paths;
pub mod conns;
mod split_pairs;
mod corridor;
pub use corridor::{Run, Through, Win};
mod xo_room;
pub(in crate::track) use xo_room::{slide_spot, xo_clicks};
pub(in crate::track) mod detour;
mod steps;
pub(in crate::track) use steps::{ShuntRule, StepCache, StepKind, StepRules};
mod cycle;
pub(in crate::track) use cycle::{stop_nodes_of, HopEnd};
pub use cycle::{line_runs_once, made, quicker, run_stop_nodes, Candidate, Candidates, Cycle, CycleInput, CycleRuns, EditFrom, HopBounds, LapMode, LineView, NewStop, OpposedJoint, PastStep, Place, Proposal, Reach, RouteCost, StopTurn, TurnCosts};
#[cfg(test)]
pub use cycle::{bound_mode, with_bound, Bound};
mod spread;
#[cfg(test)]
pub(crate) use spread::{CLEAR_OTHER_M, SPREAD_OPEN_CLEAR_M};
pub(crate) use spread::{add_part, split_parts, Before, Covered, Had, HeldMoved, Room, Shown, SpreadAsk, StationEdit, Turns};
pub use spread::{push_at, swap_face as spread_face_swap, Lane, Push, Spreads};

mod keeps;
pub mod move_plan;
mod turn_end;
mod planned_xo;
#[cfg(test)]
pub(in crate::track) use planned_xo::LINES_ASKED;
#[cfg(test)]
pub(in crate::track) use turn_end::WAYS_ASKED;
pub use turn_end::{AltWay, EndAlt, EndTurn, EndWhy};
pub(in crate::track) use turn_end::{EndStand, TurnNeed, TurnStart, TurnTry};
pub use move_plan::{MoveGroup, MovePlan, PlannedShape};

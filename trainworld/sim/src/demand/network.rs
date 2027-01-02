//! The player's network as the demand kernel sees it: stations, lines as ordered stops, run time
//! per hop, headway per period, seats and crush load per train. Plus a hand-made New York-ish
//! network for the synthetic city (25 lines, ~400 stations, radial, crosstown and orbital).

#[cfg(not(target_arch = "wasm32"))]
use super::api::NetIn;

/// Morning peak, midday, evening peak, evening, night: the periods of `shared::PERIOD_HOURS`,
/// the one definition schedules and demand share.
pub const PERIODS: usize = crate::shared::PERIOD_HOURS.len();

/// A Standard bus's cars in the network: its crush (`shared::BUS_CRUSH`) as a share of a train car's, so its
/// crowding counts as on a train (T-2919, T-5950; the app's `BUSES`).
pub const BUS_CARS: f32 = crate::shared::BUS_CRUSH as f32 / super::api::CRUSH_PER_CAR;
/// T-5565: a bus's cars by its size (`track::bus::BusSize` code): Standard `BUS_CARS`, Articulated half a car (the
/// app's `BUSES`).
pub const BUS_SIZE_CARS: [f32; 2] = [BUS_CARS, 0.5];
/// Where riders start to mind a crowded bus, as a share of its rated load (T-2922; 39.7 aboard a Standard bus). A
/// train's is `Params::crowd_start`, 0.7. A bus's is higher so that making it a third of a car
/// (T-2919) moves its riders little (weekday bus riders -8.9%, not -14%): players tuned their bus
/// lines to the old bus, minded from 56 and full at 80. The penalty then rises over the same share
/// of the rated load as a train's.
pub const BUS_CROWD_START: f32 = 0.85;
/// Perceived minutes per real minute in a bus's or BRT bus's seat, against 1 on a train or tram (Anita 2026-11-24,
/// T-4224: "a 1.1x bus minute mult, can maybe adjust more later"). Crowding multiplies it.
pub const BUS_RIDE_WEIGHT: f32 = 1.1;
/// The least a bus line's expected wait counts, however often it runs (Anita 2026-11-24, T-4224: "waits at least 2
/// minutes"). A line's headway counts as at least twice this, which is also what its boarding share is worked from.
pub const BUS_MIN_WAIT_MIN: f32 = 2.0;
/// T-4079: a bus stop's walks to change reach this far, m, against `Params::xfer_walk_m` (300) between
/// stations: at 300 m a dense bus network's stops all joined (notes/T-4079.md).
pub const BUS_WALK_M: f32 = 150.0;
/// T-4079 (Anita 2026-11-23): a change on foot with no passage at a bus stop or BRT station takes this many real
/// minutes more than its walk, so a passage there saves one minute.
pub const CONNECTION_MIN: f32 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LineKind {
    Train = 0,
    Tram = 1,
    Bus = 2,
    Ferry = 3,
    Cable = 4,
}

impl LineKind {
    pub fn from_code(code: u8) -> Option<Self> {
        [Self::Train, Self::Tram, Self::Bus, Self::Ferry, Self::Cable].into_iter().find(|&k| k as u8 == code)
    }
}

use crate::shared::frame::{Frame, EARTH_R, WORLD_W};

/// Only the market spans latitudes. Local packs already use metres.
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Plane(Option<Frame>);

impl Plane {
    pub(crate) fn new(anchor: Option<Frame>) -> Self {
        Self(anchor)
    }

    fn scale(f: Frame, y: f64) -> f64 {
        f.scale_at(f.lat0 + (y / EARTH_R).to_degrees()).0
    }

    fn width(f: Frame) -> f64 {
        WORLD_W * f.scale_at(0.).0
    }

    fn short(dx: f64, width: f64) -> f64 {
        if dx.abs() > width / 2. { dx - width.copysign(dx) } else { dx }
    }

    pub(crate) fn step(self, (x, y): (f32, f32), (u, v): (f32, f32)) -> (f32, f32) {
        let dx = match self.0 {
            None => u - x,
            Some(f) => (Self::short(u as f64 - x as f64, Self::width(f)) / Self::scale(f, (y as f64 + v as f64) / 2.)) as f32,
        };
        (dx, v - y)
    }

    fn from_platform(self, a: (f32, f32), offset: (f32, f32), b: (f32, f32)) -> (f32, f32) {
        // Preserve local rounding. In the market the offset is already in ground metres.
        if self.0.is_none() {
            self.step((a.0 + offset.0, a.1 + offset.1), b)
        } else {
            let (dx, dy) = self.step(a, b);
            (dx - offset.0, dy - offset.1)
        }
    }

    /// A mean straddling 180 must stay with its members.
    pub(crate) fn add_x(self, sum: &mut f32, count: f32, x: f32) {
        let mut next = x;
        if let Some(f) = self.0 {
            if count > 0. {
                let near = *sum as f64 / count as f64;
                next = (near + Self::short(x as f64 - near, Self::width(f))) as f32;
            }
        }
        *sum += next;
    }

    /// Keep cells local to avoid widening every search for one northern station.
    pub(crate) fn columns(self, x: f32, y: f32, origin: f32, size: f32) -> impl Iterator<Item = i32> {
        let col = |x: f32| ((x - origin) / size).floor() as i32;
        let mut rx = 1;
        let mut across = None;
        if let Some(f) = self.0 {
            rx = Self::scale(f, y as f64).ceil() as i32;
            let width = Self::width(f);
            let from_centre = x as f64 + width * f.lon0 / 360.;
            if from_centre.abs() + rx as f64 * size as f64 >= width / 2. {
                across = Some(col((x as f64 - width.copysign(from_centre)) as f32));
            }
        }
        let bx = col(x);
        (bx - rx..=bx + rx).chain(across.into_iter().flat_map(move |b| b - rx..=b + rx))
    }
}

#[derive(Clone)]
pub struct Network {
    pub(crate) plane: Plane,
    /// Station position, metres from the pack origin.
    pub st_x: Vec<f32>,
    pub st_y: Vec<f32>,
    pub line_name: Vec<String>,
    /// CSR: stops of line l are `line_stops[line_off[l]..line_off[l+1]]`.
    pub line_off: Vec<u32>,
    pub line_stops: Vec<u32>,
    /// Minutes from stop k to stop k+1 (parallel to `line_stops`; 0 on the last stop).
    pub hop_min: Vec<f32>,
    /// Minutes from stop k to stop k-1, the reverse run (parallel to `line_stops`; 0 on the first
    /// stop). Empty: the reverse run takes `hop_min`'s times.
    pub hop_back: Vec<f32>,
    pub line_speed_kmh: Vec<f32>,
    pub line_headway_min: Vec<[f32; PERIODS]>,
    pub line_seats: Vec<f32>,
    /// Riders a train holds at its rated load, 100% (T-2186), which crowding is counted against
    /// (`kernel::crowd_factors`). Empty: the crush load.
    pub line_rated: Vec<f32>,
    /// Riders a train holds at crush, the most it takes (the queue, the wait for room).
    pub line_crush: Vec<f32>,
    /// The station complex of each station (T-161): stations with the same number are one complex
    /// (sim/src/track/complexes.rs, including the player's links, T-197), and a rider may change between any
    /// two of them on foot whatever the distance (`kernel::build_graph`). Empty: no complexes.
    pub st_group: Vec<u32>,
    /// Where each stop's platform is (parallel to `line_stops`): the snapshot station the stop is
    /// at, which for a demand station of several merged platforms is not its mean position. A
    /// change of trains walks between platforms (T-717). Empty: every platform at its station.
    pub stop_x: Vec<f32>,
    pub stop_y: Vec<f32>,
    /// T-6632: per line and direction (0, 1), the packed `(2 * line + dir)` whose first stop
    /// trains carry on into from this direction's last stop (`u32::MAX` where they turn back);
    /// `hop_min` at run 0's last stop and `hop_back` at run 1's first are the stand there. Empty: none.
    pub line_on: Vec<[u32; 2]>,
    /// T-842: per period and route node (`q * route nodes + r`, route nodes as `kernel::build_graph`
    /// numbers them), the share of the riders arriving there whose wait for the next train is within
    /// their tolerance (`track::span`). Empty: 1 everywhere.
    pub span: Vec<f32>,
    /// T-4514: per period and route node (as `span`), the factor on the evenly spaced wait of the shared stretch the
    /// route node leaves on (`track::span::gaps`: the real gaps between its lines' departures), 1 or more. Empty: 1
    /// everywhere.
    pub gap_f: Vec<f32>,
    /// Per period and route node (as `span`), the seconds the trains stand at its stop beyond their type's normal stop,
    /// in `hop_min` and `hop_back` too: only riders staying aboard pay them (demand-rules.md M211). Empty: 0 everywhere.
    pub stay_s: Vec<f32>,
    /// T-3978: per route node (as `kernel::build_graph` numbers them), its island platform id (0 where the platform
    /// has tracks on one edge only); a change between two route nodes with the same non-zero id counts 0 fixed minutes
    /// instead of 2 (decision 23). Empty: none.
    pub rn_island: Vec<u32>,
    /// Each station's upgrades, `track::upgrades` bits (T-1281): park and ride cuts a ride's fixed
    /// cost (`access_options`), a waiting room the perceived wait (`build_graph`). Empty: none.
    pub st_ups: Vec<u8>,
    /// Station pairs joined by a passage (T-1281), smaller first, sorted: a change between them
    /// walks the straight line at `PASSAGE_MPS` (`build_graph`). Empty: none.
    pub st_passage: Vec<[u32; 2]>,
    /// Station pairs the player separated (T-4048), smaller first, sorted: no walk joins them
    /// (`build_graph`). Empty: none.
    pub st_apart: Vec<[u32; 2]>,
    /// Bus corridors (T-1464): per bus stop that is no train station, the stretch of its route whose
    /// homes walk to the route and ride from it (`Catch`). Empty: no buses.
    pub catches: Vec<Catch>,
    /// Per station, whether it is a bus stop only (reached through `catches`, never by a plain walk).
    /// Empty: none is.
    pub st_bus: Vec<bool>,
    /// Per station, whether only tram lines serve it (T-2926): a cell keeps at most `TRAM_SLOTS` of them among its nearest. Empty: none is.
    pub st_tram: Vec<bool>,
    /// T-3348: per stop (parallel to `line_stops`), the station the reverse run stops at, where a
    /// line's two directions stop at different platforms (one-way track): the platform on the
    /// return run's own track. Empty: every reverse stop at the listed stop's station.
    pub back_stops: Vec<u32>,
    /// Empty when all lines are trains.
    pub line_kind: Vec<LineKind>,
    /// T-4041: per stop (parallel to `line_stops`), whether it is a tram stop on the street, where a
    /// trip pays no boarding cost (both runs take the listed stop's). Empty: none is.
    pub stop_street: Vec<bool>,
    /// T-4094: the walks of bus stops merged along lines (`busmerge::Walks`), measured between their real
    /// stops; None with none merged.
    pub bus_walks: Option<std::sync::Arc<super::busmerge::Walks>>,
}

/// A bus stop's stretch of route (T-1464): its demand station and the stretch as points in the
/// network's frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Catch {
    pub st: u32,
    pub pts: Vec<[f32; 2]>,
}

impl Network {
    /// Station `s`'s upgrade bits (T-1281).
    #[inline]
    pub fn ups(&self, s: usize) -> u8 {
        self.st_ups.get(s).copied().unwrap_or(0)
    }
    /// Line `l`'s riders a train at its rated load (T-2186).
    #[inline]
    pub fn rated(&self, l: usize) -> f32 {
        self.line_rated.get(l).copied().unwrap_or(self.line_crush[l])
    }
    /// Line `l`'s vehicles an hour in `period` by its timetable, the one figure its room is counted
    /// from. A bus's wait floor (`BUS_MIN_WAIT_MIN`, T-4224) is a rider's wait only and never sets
    /// room: adding buses still adds room.
    #[inline]
    pub fn line_tph(&self, l: usize, period: usize) -> f32 {
        60.0 / self.line_headway_min[l][period]
    }
    /// Whether line `l` has trains in `period`.
    #[inline]
    pub fn runs(&self, l: usize, period: usize) -> bool {
        let h = self.line_headway_min[l][period];
        h > 0.0 && h.is_finite()
    }
    /// What riders can do at route node `r` in `period` (`stop_span`): the share with a train due within their
    /// tolerance, whether they board, whether they get off.
    #[inline]
    pub fn stop_use(&self, period: usize, r: usize) -> (f32, bool, bool) {
        let nr = 2 * self.line_stops.len();
        stop_span(if self.span.len() == PERIODS * nr { self.span[period * nr + r] } else { 1.0 })
    }
    /// Whether station `s` is a bus stop only (T-1464).
    #[inline]
    pub fn bus_only(&self, s: usize) -> bool {
        self.st_bus.get(s).copied().unwrap_or(false)
    }
    /// T-4079: how far riders walk to change between stations `a` and `b` outside a complex: `xfer_walk_m`,
    /// or `BUS_WALK_M` where either is a bus stop only.
    #[inline]
    pub fn walk_reach_m(&self, a: usize, b: usize, xfer_walk_m: f32) -> f32 {
        if self.bus_only(a) || self.bus_only(b) { xfer_walk_m.min(BUS_WALK_M) } else { xfer_walk_m }
    }
    /// T-4079: the real minutes a change on foot between `a` and `b` with no passage adds to its walk:
    /// `CONNECTION_MIN` where either is a bus stop only or a BRT station, else none.
    #[inline]
    pub fn connection_min(&self, a: usize, b: usize) -> f32 {
        let bus = |s: usize| self.bus_only(s) || self.ups(s) & crate::shared::BRT_STATION != 0;
        if bus(a) || bus(b) { CONNECTION_MIN } else { 0.0 }
    }
    /// Whether station `s` is served by tram lines only (T-2926).
    #[inline]
    pub fn tram_only(&self, s: usize) -> bool {
        self.st_tram.get(s).copied().unwrap_or(false)
    }
    /// T-3348: the station the reverse run stops at for stop `k` (`back_stops`).
    #[inline]
    pub fn back_stop(&self, k: usize) -> u32 {
        self.back_stops.get(k).copied().unwrap_or(self.line_stops[k])
    }
    #[inline]
    pub fn kind(&self, l: usize) -> LineKind {
        self.line_kind.get(l).copied().unwrap_or(LineKind::Train)
    }
    #[inline]
    pub fn bus_line(&self, l: usize) -> bool {
        self.kind(l) == LineKind::Bus
    }
    /// T-4041: whether stop `k` (an index into `line_stops`) is a tram stop on the street (`stop_street`).
    #[inline]
    pub fn street_stop(&self, k: usize) -> bool {
        self.stop_street.get(k).copied().unwrap_or(false)
    }
}

/// `Network::span`'s marks (T-3332, T-4013), written by the clock worker's `track::span::line_span`.
pub use crate::shared::{span_clamped, stop_span};


#[derive(Clone, Copy)]
enum Kind {
    Subway,
    Light,
    Commuter,
    Orbital,
}

impl Kind {
    /// Stop spacing in km at distance r from the centre.
    fn spacing(self, r: f64) -> f64 {
        match self {
            Kind::Subway => {
                if r < 8.0 {
                    0.9
                } else {
                    1.4
                }
            }
            Kind::Light => 1.1,
            Kind::Commuter => 5.0,
            Kind::Orbital => 1.8,
        }
    }
    /// Average speed including dwell.
    fn speed(self) -> f32 {
        match self {
            Kind::Subway | Kind::Orbital => 35.0,
            Kind::Light => 25.0,
            Kind::Commuter => 55.0,
        }
    }
    fn headways(self) -> [f32; PERIODS] {
        match self {
            Kind::Subway => [4.0, 8.0, 4.0, 10.0, 20.0],
            Kind::Light => [7.0, 12.0, 7.0, 15.0, 30.0],
            Kind::Commuter => [12.0, 30.0, 12.0, 30.0, 60.0],
            Kind::Orbital => [6.0, 10.0, 6.0, 12.0, 20.0],
        }
    }
    /// (seats, rated load) per train, crush 1.5 times rated. Subway: 10 cars x ~44 seats, ~160 rated.
    fn capacity(self) -> (f32, f32) {
        match self {
            Kind::Subway => (440.0, 1600.0),
            Kind::Light => (150.0, 400.0),
            Kind::Commuter => (1100.0, 1800.0),
            Kind::Orbital => (300.0, 1100.0),
        }
    }
}

/// Waypoints in km from Times Square (the T-004 pack origin), from real places.
#[rustfmt::skip]
const LINES: &[(&str, Kind, &[(f64, f64)])] = &[
    ("Broadway-7 Av", Kind::Subway, &[(6.3, 13.6), (4.6, 8.5), (2.2, 3.0), (0.0, 0.0), (-2.0, -5.8), (-0.4, -7.3), (3.0, -10.0), (6.5, -11.5)]),
    ("Lexington", Kind::Subway, &[(12.0, 16.0), (8.0, 11.4), (4.0, 5.1), (0.7, -0.7), (-1.6, -5.5), (-0.4, -7.3), (4.0, -8.5), (8.0, -10.0)]),
    ("8 Av", Kind::Subway, &[(5.5, 11.0), (3.5, 6.0), (-0.3, -0.5), (-2.3, -4.5), (-0.6, -7.0), (5.0, -8.0), (11.0, -9.5), (19.4, -17.0)]),
    ("6 Av-Queens Blvd", Kind::Subway, &[(14.8, -6.4), (9.0, -2.5), (3.3, -1.2), (0.3, -0.3), (-1.2, -4.0), (-0.9, -8.0), (-0.5, -13.0), (0.3, -20.1)]),
    ("Broadway BMT", Kind::Subway, &[(5.5, 1.8), (3.3, -1.2), (0.1, 0.1), (-1.8, -5.0), (-1.2, -7.5), (-3.2, -13.8)]),
    ("Flushing", Kind::Subway, &[(13.1, 0.1), (6.5, -0.5), (3.3, -1.2), (0.6, -0.6), (-0.6, -0.2)]),
    ("Second Av-Bronx", Kind::Subway, &[(11.0, 16.0), (9.0, 9.0), (3.8, 4.2), (1.5, -1.5), (-1.0, -5.0)]),
    ("Canarsie", Kind::Subway, &[(-1.8, -2.6), (1.2, -2.4), (3.5, -6.0), (6.0, -8.5), (9.0, -11.0)]),
    ("Brooklyn-Queens", Kind::Subway, &[(-0.4, -7.3), (2.0, -4.5), (3.3, -1.2), (5.2, 2.4)]),
    ("PATH Newark", Kind::Subway, &[(-15.1, -2.7), (-10.5, -3.0), (-6.6, -2.8), (-3.8, -2.6), (-2.2, -5.6)]),
    ("Hudson light rail", Kind::Light, &[(-12.0, -11.0), (-8.5, -7.0), (-6.6, -3.5), (-4.5, 0.5), (-4.0, 6.0)]),
    ("Staten Island", Kind::Light, &[(-7.5, -12.8), (-13.0, -18.0), (-22.3, -27.4)]),
    ("Hudson", Kind::Commuter, &[(0.7, -0.7), (4.0, 5.1), (6.3, 13.6), (7.2, 19.8), (8.9, 48.0), (9.0, 70.0)]),
    ("Harlem", Kind::Commuter, &[(0.7, -0.7), (4.0, 5.1), (9.5, 14.0), (17.7, 30.6), (30.8, 70.0)]),
    ("New Haven", Kind::Commuter, &[(0.7, -0.7), (4.0, 5.1), (11.0, 13.0), (17.1, 17.0), (37.3, 32.1), (60.0, 42.0), (89.0, 60.0)]),
    ("LIRR Main", Kind::Commuter, &[(-0.7, -0.9), (3.3, -1.2), (8.0, -3.5), (14.8, -6.4), (29.0, -1.9), (38.5, 1.0), (74.2, 5.6)]),
    ("LIRR Babylon", Kind::Commuter, &[(-0.7, -0.9), (14.8, -6.4), (25.0, -9.0), (40.0, -8.5), (55.6, -6.4), (75.0, -2.0)]),
    ("LIRR Port Washington", Kind::Commuter, &[(-0.7, -0.9), (3.3, -1.2), (13.1, 0.1), (25.1, 7.9)]),
    ("NJ Northeast Corridor", Kind::Commuter, &[(-0.7, -0.9), (-7.6, 0.3), (-15.1, -2.7), (-19.4, -10.1), (-38.8, -29.0), (-64.8, -60.0)]),
    ("NJ Coast", Kind::Commuter, &[(-0.7, -0.9), (-7.6, 0.3), (-15.1, -2.7), (-19.4, -10.1), (-24.0, -26.0), (-10.0, -40.0), (-0.4, -51.0)]),
    ("NJ Morris", Kind::Commuter, &[(-0.7, -0.9), (-7.6, 0.3), (-15.1, -2.7), (-25.0, 1.0), (-41.7, 4.3), (-48.4, 13.6)]),
    ("NJ Bergen", Kind::Commuter, &[(-0.7, -0.9), (-7.6, 0.3), (-10.0, 10.0), (-15.6, 17.7), (-13.9, 39.0)]),
    ("Triboro", Kind::Orbital, &[(-3.2, -13.8), (2.0, -12.0), (6.0, -8.5), (10.0, -4.0), (9.5, 2.0), (8.0, 11.4), (6.3, 13.6)]),
    ("Outer ring", Kind::Orbital, &[(-19.4, -10.1), (-15.1, -2.7), (-12.0, 8.0), (-4.9, 14.2), (7.2, 19.8), (17.1, 17.0), (25.1, 7.9), (29.0, -1.9), (27.0, -12.0), (17.3, -12.5)]),
    ("Bronx-Queens", Kind::Orbital, &[(0.0, 13.0), (8.0, 11.4), (13.0, 6.0), (13.1, 0.1), (14.8, -6.4), (17.3, -12.5)]),
];

/// Stops closer than this to an existing station on another line become that station.
const MERGE_KM: f64 = 0.35;

pub fn synth_network() -> Network {
    let mut net = Network {
        plane: Plane::default(),
        st_x: vec![],
        st_y: vec![],
        line_name: vec![],
        line_off: vec![0],
        line_stops: vec![],
        hop_min: vec![],
        hop_back: vec![],
        line_speed_kmh: vec![],
        line_headway_min: vec![],
        line_seats: vec![],
        line_rated: vec![],
        line_crush: vec![],
        st_group: vec![],
        stop_x: vec![],
        stop_y: vec![],
        line_on: vec![],
        span: vec![],
        gap_f: vec![],
        stay_s: vec![],
        rn_island: vec![],
        st_ups: vec![],
        st_passage: vec![],
        st_apart: vec![],
        catches: vec![],
        st_bus: vec![],
        st_tram: vec![],
        back_stops: vec![],
        line_kind: vec![],
        stop_street: vec![],
        bus_walks: None,
    };
    for &(name, kind, pts) in LINES {
        let mut stops: Vec<u32> = vec![];
        let place =|x: f64, y: f64, net: &mut Network, stops: &mut Vec<u32>| {
            let mut found = None;
            for s in 0..net.st_x.len() {
                let d = ((net.st_x[s] as f64 / 1000.0 - x).powi(2) + (net.st_y[s] as f64 / 1000.0 - y).powi(2)).sqrt();
                if d < MERGE_KM {
                    found = Some(s as u32);
                    break;
                }
            }
            let s = found.unwrap_or_else(|| {
                net.st_x.push((x * 1000.0) as f32);
                net.st_y.push((y * 1000.0) as f32);
                (net.st_x.len() - 1) as u32
            });
            if !stops.contains(&s) {
                stops.push(s);
            }
        };
        place(pts[0].0, pts[0].1, &mut net, &mut stops);
        for w in pts.windows(2) {
            let ((x0, y0), (x1, y1)) = (w[0], w[1]);
            let len = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
            let mid_r = (((x0 + x1) / 2.0).powi(2) + ((y0 + y1) / 2.0).powi(2)).sqrt();
            let k = (len / kind.spacing(mid_r)).round().max(1.0) as usize;
            for i in 1..k {
                let f = i as f64 / k as f64;
                let (x, y) = (x0 + f * (x1 - x0), y0 + f * (y1 - y0));
                // commuter lines run express through the inner area
                if matches!(kind, Kind::Commuter) && (x * x + y * y).sqrt() < 9.0 {
                    continue;
                }
                place(x, y, &mut net, &mut stops);
            }
            place(x1, y1, &mut net, &mut stops);
        }
        net.line_name.push(name.to_string());
        net.line_stops.extend_from_slice(&stops);
        net.hop_min.extend(std::iter::repeat(0.0).take(stops.len()));
        net.line_off.push(net.line_stops.len() as u32);
        net.line_speed_kmh.push(kind.speed());
        net.line_headway_min.push(kind.headways());
        let (seats, rated) = kind.capacity();
        net.line_seats.push(seats);
        net.line_rated.push(rated);
        net.line_crush.push(rated * super::api::CRUSH_PER_CAR / super::api::RATED_PER_CAR);
    }
    net.recompute_run_times();
    net
}

impl Network {
    /// T-4094: a folded bus group's walks use the closest real stops, not the group's centre.
    pub(crate) fn walk_d2(&self, a: usize, b: usize, offset: (f32, f32)) -> f32 {
        match self.bus_walks.as_deref().filter(|w| w.merged(a) || w.merged(b)) {
            Some(w) => w.between(a as u32, b as u32).map_or(f32::INFINITY, |d| d * d),
            None => {
                let (dx, dy) = self.plane.from_platform(self.station(a), offset, self.station(b));
                dx.powi(2) + dy.powi(2)
            }
        }
    }

    pub(crate) fn station(&self, s: usize) -> (f32, f32) {
        (self.st_x[s], self.st_y[s])
    }

    pub fn n_stations(&self) -> usize {
        self.st_x.len()
    }
    pub fn n_lines(&self) -> usize {
        self.line_name.len()
    }
    pub fn stops(&self, l: usize) -> &[u32] {
        &self.line_stops[self.line_off[l] as usize..self.line_off[l + 1] as usize]
    }
    /// T-3348: the stations line `l`'s reverse run stops at that are not its listed stops' (`back_stops`).
    pub fn back_only(&self, l: usize) -> impl Iterator<Item = u32> + '_ {
        let r = if self.back_stops.is_empty() { 0..0 } else { self.line_off[l] as usize..self.line_off[l + 1] as usize };
        r.filter(|&k| self.back_stops[k] != self.line_stops[k]).map(|k| self.back_stops[k])
    }

    /// Run time per hop from straight-line distance x 1.15 (curves) at the line's average speed.
    pub fn recompute_run_times(&mut self) {
        for l in 0..self.n_lines() {
            let (a, b) = (self.line_off[l] as usize, self.line_off[l + 1] as usize);
            for k in a..b {
                self.hop_min[k] = if k + 1 < b {
                    let (s, t) = (self.line_stops[k] as usize, self.line_stops[k + 1] as usize);
                    let d = ((self.st_x[s] - self.st_x[t]).powi(2) + (self.st_y[s] - self.st_y[t]).powi(2)).sqrt();
                    d * 1.15 / 1000.0 / self.line_speed_kmh[l] * 60.0
                } else {
                    0.0
                };
            }
        }
    }
}

/// A real city's network as `pipeline/realnet.py` writes it (the file's `demand` object), in the
/// arrays `DemandApi::set_network` takes. For the native tools and tests.
#[cfg(not(target_arch = "wasm32"))]
pub struct RealNet {
    pub st_xy: Vec<f32>,
    pub line_n: Vec<u32>,
    pub stops: Vec<u32>,
    pub times: Vec<f32>,
    pub tph: Vec<f32>,
    pub cars: Vec<f32>,
}

#[cfg(not(target_arch = "wasm32"))]
impl RealNet {
    pub fn from_json(j: &serde_json::Value) -> RealNet {
        let d = &j["demand"];
        let f32s = |k: &str| d[k].as_array().unwrap_or_else(|| panic!("network: no {k}")).iter().map(|v| v.as_f64().unwrap() as f32).collect::<Vec<f32>>();
        let u32s = |k: &str| d[k].as_array().unwrap_or_else(|| panic!("network: no {k}")).iter().map(|v| v.as_u64().unwrap() as u32).collect::<Vec<u32>>();
        RealNet { st_xy: f32s("st_xy"), line_n: u32s("line_n"), stops: u32s("stops"), times: f32s("times"), tph: f32s("tph"), cars: f32s("cars") }
    }
    /// The network of the JSON file at `path`, and the file's whole JSON (stations' and lines'
    /// names are there).
    pub fn load(path: &str) -> (RealNet, serde_json::Value) {
        let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"))).unwrap();
        (RealNet::from_json(&j), j)
    }
    /// `route_nodes` of this network.
    pub fn route_nodes(&self) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
        route_nodes(&self.st_xy, &self.line_n, &self.stops)
    }
    pub fn hop_km(&self) -> Vec<f32> {
        self.route_nodes().2
    }
}

/// Per route node, in the kernel's order (each line's stops forward, then reversed): its
/// station, its line, and the km to the next stop (the fare's distance; 0 at a line's end).
/// The same rule as the app's `hopKm`.
#[cfg(not(target_arch = "wasm32"))]
pub fn route_nodes(st_xy: &[f32], line_n: &[u32], stops: &[u32]) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let (mut rn_st, mut rn_line, mut hop_km) = (vec![], vec![], vec![]);
    let mut off = 0usize;
    for (l, &n) in line_n.iter().enumerate() {
        let n = n as usize;
        for dir in 0..2 {
            for i in 0..n {
                let k = if dir == 0 { off + i } else { off + n - 1 - i };
                rn_st.push(stops[k] as usize);
                rn_line.push(l);
                hop_km.push(if i + 1 < n {
                    let next = if dir == 0 { k + 1 } else { k - 1 };
                    let (s0, s1) = (stops[k] as usize, stops[next] as usize);
                    (st_xy[2 * s0] - st_xy[2 * s1]).hypot(st_xy[2 * s0 + 1] - st_xy[2 * s1 + 1]) / 1000.0
                } else {
                    0.0
                });
            }
        }
        off += n;
    }
    (rn_st, rn_line, hop_km)
}

/// FNV-1a over 64-bit words: two runs' numbers compared to the bit.
#[cfg(not(target_arch = "wasm32"))]
pub fn hash_words(words: impl IntoIterator<Item = u64>) -> u64 {
    words.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, w| (h ^ w).wrapping_mul(0x100_0000_01b3))
}

#[cfg(not(target_arch = "wasm32"))]
mod population {
    use super::hash_words;
    use crate::demand::{api::{DemandApi, FareIn}, everyday::EverydayApi, intercity::IntercityApi};
    use serde::Deserialize;
    use serde_json::Value;
    use std::collections::BTreeMap;

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub(super) struct Zones {
        pub st: Vec<u32>,
        pub off: Vec<u32>,
        pub usd: Vec<f32>,
        pub dist: Vec<u8>,
        pub pass_off: Vec<u32>,
        pub pass: Vec<u32>,
    }

    /// The inputs of one population, already scaled and rounded by the game's `popFares`.
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct PopFares {
        pub(super) weight: f32,
        pub(super) limit: [f32; 2],
        pub(super) base: f32,
        pub(super) per_km: f32,
        pub(super) mul: Vec<f32>,
        pub(super) base_mul: Vec<f32>,
        pub(super) base_at: Vec<f32>,
        pub(super) curve: Vec<f32>,
        pub(super) zones: Zones,
        pub(super) transfer: f32,
        #[serde(default)]
        pub(super) per_stop: f32,
        #[serde(default)]
        pub(super) stop_at: Vec<f32>,
        pub(super) factors: Option<BTreeMap<String, f32>>,
    }

    pub trait SetOn<T> {
        fn set_on(&self, api: &mut T, km: &[f32]) -> Result<(), String>;
    }

    impl PopFares {
        fn input(&self, km: &[f32]) -> FareIn {
            let z = &self.zones;
            FareIn {
                weight: self.weight, limit: self.limit.to_vec(), base: self.base, per_km: self.per_km,
                km: km.to_vec(), mul: self.mul.clone(), base_mul: self.base_mul.clone(), base_at: self.base_at.clone(),
                curve: self.curve.clone(), per_stop: self.per_stop, stop_at: self.stop_at.clone(), transfer: Some(self.transfer),
                st: z.st.clone(), off: z.off.clone(), usd: z.usd.clone(), dist: z.dist.clone(), pass_off: z.pass_off.clone(), pass: z.pass.clone(),
            }
        }
    }

    macro_rules! setters {
        ($api:ty $(, $set_factors:ident)?) => {
            impl SetOn<$api> for PopFares {
                fn set_on(&self, api: &mut $api, km: &[f32]) -> Result<(), String> {
                    api.set_fare_inputs(self.input(km))?;
                    $(let factors = self.factors.as_ref().ok_or("no market fare factors")?;
                    api.$set_factors(&serde_json::to_string(factors).unwrap())?;)?
                    Ok(())
                }
            }

            impl SetOn<$api> for Option<&PopFares> {
                fn set_on(&self, api: &mut $api, km: &[f32]) -> Result<(), String> {
                    match self {
                        Some(fares) => fares.set_on(api, km),
                        None => api.set_fare_inputs(FareIn::linear(1.5, 0.1, km)),
                    }
                }
            }
        };
    }
    setters!(DemandApi);
    setters!(EverydayApi);
    setters!(IntercityApi, set_fare_factors);

    pub(super) fn read(value: Value, inputs: &mut Vec<(String, usize, u64)>) -> Result<BTreeMap<String, PopFares>, String> {
        let rows: BTreeMap<String, Value> = serde_json::from_value(value).map_err(|e| format!("fares: {e}"))?;
        let mut fields = BTreeMap::new();
        let mut fares = BTreeMap::new();
        for (id, row) in rows {
            // Include the population and list boundaries so moving a price to another city changes the hash.
            let mut record = |name: String, v: &Value| {
                let (count, hashes) = fields.entry(name).or_insert((0, Vec::new()));
                *count += match v {
                    Value::Array(a) => a.len(),
                    Value::Object(m) => m.len(),
                    _ => 1,
                };
                hashes.push(hash_words(serde_json::to_vec(&(&id, v)).unwrap().into_iter().map(u64::from)));
            };
            if let Some(obj) = row.as_object() {
                for (key, v) in obj {
                    if let ("zones", Some(lists)) = (key.as_str(), v.as_object()) {
                        for (list, a) in lists { record(format!("zones.{list}"), a); }
                    } else {
                        record(key.clone(), v);
                    }
                }
            }
            let f = serde_json::from_value(row).map_err(|e| format!("fares for {id}: {e}"))?;
            fares.insert(id, f);
        }
        inputs.extend(fields.into_iter().map(|(key, (count, hashes))| (key, count, hash_words(hashes))));
        Ok(fares)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use population::{PopFares, SetOn};

/// A save's network as the game packs it for demand: the file `checks/figure-net.mjs` writes with the app's own code.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct GameNet {
    /// The cities to solve, by default the save's open cities without its inactive ones.
    pub zones: Vec<String>,
    /// Each packed line's id in the game, a way back packed on its own as `<id>:back`.
    pub lines: Vec<String>,
    /// Stations, and the points of the bus stretches, as longitude and latitude.
    pub ll: Vec<f64>,
    pub bus_ll: Vec<f64>,
    pub line_n: Vec<u32>,
    pub stops: Vec<u32>,
    pub times: Vec<f32>,
    pub tph: Vec<f32>,
    pub cars: Vec<f32>,
    pub hop_km: Vec<f32>,
    /// Everything else `set_network` takes, but `bus_pts`, which are in each population's own units (`net_in`).
    pub extra: NetIn,
    /// Only a real track network without a save has no fare records.
    pub fares: Option<std::collections::BTreeMap<String, PopFares>>,
    /// Each input's name, its entries (0: not in this save) and their hash.
    pub inputs: Vec<(String, usize, u64)>,
    /// The inputs the file holds that no field here takes.
    pub unused: Vec<&'static str>,
}

#[cfg(not(target_arch = "wasm32"))]
impl GameNet {
    const UNUSED: [&'static str; 1] = ["borders"];

    /// Takes every key out by name, so an input the app gains is an error here until it is passed on.
    pub fn from_json(mut j: serde_json::Value) -> Result<GameNet, String> {
        use serde_json::Value;
        let names = |v: &Value| v.as_array().into_iter().flatten().filter_map(|x| x.as_str().map(String::from)).collect();
        let (zones, lines): (Vec<String>, Vec<String>) = (names(&j["zones"]), names(&j["lines"]));
        let raw_fares = j["fares"].take();
        let net = j["net"].as_object_mut().ok_or("no `net` in the network file")?;
        let mut inputs = vec![];
        let mut take = |key: &'static str| -> Result<Vec<f64>, String> {
            let v = match net.remove(key) {
                None => vec![],
                Some(Value::Array(a)) => a.iter().map(|x| x.as_f64().ok_or_else(|| format!("{key}: {x} is not a number"))).collect::<Result<Vec<f64>, String>>()?,
                Some(_) => return Err(format!("{key} is not a list")),
            };
            inputs.push((key.to_owned(), v.len(), hash_words(v.iter().map(|x| x.to_bits()))));
            Ok(v)
        };
        let f32s = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
        let u32s = |v: Vec<f64>| v.into_iter().map(|x| x as u32).collect::<Vec<u32>>();
        let u8s = |v: Vec<f64>| v.into_iter().map(|x| x as u8).collect::<Vec<u8>>();
        let mut out = GameNet {
            zones,
            lines,
            ll: take("stLL")?,
            bus_ll: take("catchLL")?,
            line_n: u32s(take("lineN")?),
            stops: u32s(take("stops")?),
            times: f32s(take("times")?),
            tph: f32s(take("tph")?),
            cars: f32s(take("cars")?),
            hop_km: f32s(take("hopKm")?),
            // (every field named: one `NetIn` gains fails to compile here)
            extra: NetIn {
                complex: u32s(take("complex")?),
                ups: u8s(take("ups")?),
                // (the worker's own, not packed: `find_way_back`)
                way_back: vec![],
                passages: u32s(take("passages")?),
                apart: u32s(take("apart")?),
                bus_n: u32s(take("catchN")?),
                bus_pts: vec![],
                kind: u8s(take("kind")?),
                street: u8s(take("streetStops")?),
                back: u32s(take("back")?),
                on: u32s(take("on")?),
                span: f32s(take("span")?),
                gaps: f32s(take("gaps")?),
                stay_s: f32s(take("stayS")?),
                islands: u32s(take("islands")?),
            },
            fares: Some(population::read(raw_fares, &mut inputs)?),
            inputs: vec![],
            unused: vec![],
        };
        out.inputs = inputs;
        out.unused = Self::UNUSED.into_iter().filter(|k| net.remove(*k).is_some()).collect();
        if !net.is_empty() {
            let left: Vec<&str> = net.keys().map(String::as_str).collect();
            return Err(format!("the game packs inputs the figure comparison doesn't know: {} (add them to GameNet)", left.join(", ")));
        }
        out.require_fares(&out.zones)?;
        Ok(out)
    }

    pub fn require_fares(&self, zones: &[String]) -> Result<(), String> {
        if let Some(fares) = &self.fares {
            for id in zones.iter().map(String::as_str).chain(["market"]) {
                if !fares.contains_key(id) { return Err(format!("no fares for {id}")); }
            }
        }
        Ok(())
    }

    /// A missing city on a save is an error, never a request for the flat fare of a real track run.
    pub fn fares_for(&self, id: &str) -> Option<&PopFares> {
        self.fares.as_ref().map(|rows| &rows[id])
    }

    /// Each station's group of `way_back`, as the game's demand worker gives it to every population.
    pub fn find_way_back(&mut self) -> Result<(), String> {
        self.extra.way_back = super::way_back::way_back(&self.ll, &self.line_n, &self.stops, &self.times, &self.tph, &self.cars, self.net_in(self.bus_ll.clone()))?;
        Ok(())
    }

    /// What `set_network` takes beside the stations, lines and trains, with the bus stretches' points as `bus_pts`.
    pub fn net_in(&self, bus_pts: Vec<f64>) -> NetIn {
        NetIn { bus_pts, ..self.extra.clone() }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod game_net_tests {
    use super::GameNet;
    use serde_json::json;

    /// Every network and fare input the game packs reaches its field, and one it gains is refused by name
    /// (docs/demand-runtime.md "Station search" and docs/demand-runtime.md "Loading and crowding").
    #[test]
    fn every_input_is_taken_or_refused() {
        let fare = json!({
            "weight": 21, "limit": [22, 23], "base": 24, "perKm": 25, "mul": [26], "baseMul": [27],
            "baseAt": [28], "curve": [29, 30], "transfer": 31,
            "zones": {"st": [32], "off": [33], "usd": [34], "dist": [35], "passOff": [36], "pass": [37]}
        });
        let mut market = fare.clone();
        market["factors"] = json!({"US": 38});
        let file = json!({ "zones": ["nyc"], "lines": ["7", "7:back"], "fares": {"nyc": fare, "market": market}, "net": {
            "stLL": [-73.98, 40.75], "catchLL": [-73.97, 40.76], "lineN": [2], "stops": [3], "times": [4.5], "tph": [5.5],
            "cars": [6.5], "hopKm": [7.5], "complex": [8], "ups": [9], "passages": [10, 11], "apart": [12, 13], "catchN": [14],
            "kind": [15], "streetStops": [17], "back": [18], "on": [19, 4294967295u32], "span": [-1.0, 0.25],
            "gaps": [1.25], "stayS": [40.5], "islands": [20],
            "borders": "{}",
        } });
        let g = GameNet::from_json(file.clone()).unwrap();
        assert_eq!((g.zones, g.lines), (vec!["nyc".to_string()], vec!["7".to_string(), "7:back".to_string()]));
        assert_eq!((g.ll, g.bus_ll), (vec![-73.98, 40.75], vec![-73.97, 40.76]));
        assert_eq!((g.line_n, g.stops), (vec![2], vec![3]));
        assert_eq!((g.times, g.tph, g.cars, g.hop_km), (vec![4.5], vec![5.5], vec![6.5], vec![7.5]));
        let e = g.extra;
        assert_eq!((e.complex, e.ups, e.passages, e.apart), (vec![8], vec![9], vec![10, 11], vec![12, 13]));
        assert_eq!((e.bus_n, e.kind, e.street), (vec![14], vec![15], vec![17]));
        assert_eq!((e.back, e.on, e.islands), (vec![18], vec![19, u32::MAX], vec![20]));
        assert_eq!((e.span, e.gaps, e.stay_s), (vec![-1.0, 0.25], vec![1.25], vec![40.5]));
        let fares = g.fares.unwrap();
        let f = &fares["nyc"];
        assert_eq!((f.weight, f.limit, f.base, f.per_km), (21., [22., 23.], 24., 25.));
        assert_eq!((&f.mul, &f.base_mul, &f.base_at), (&vec![26.], &vec![27.], &vec![28.]));
        assert_eq!(f.curve, [29., 30.]);
        assert_eq!(f.transfer, 31.);
        assert_eq!(f.per_stop, 0.);
        let z = &f.zones;
        assert_eq!(z.st, [32]);
        assert_eq!(z.off, [33]);
        assert_eq!(z.usd, [34.]);
        assert_eq!(z.dist, [35]);
        assert_eq!(z.pass_off, [36]);
        assert_eq!(z.pass, [37]);
        assert_eq!(fares["market"].factors.as_ref().unwrap()["US"], 38.);
        assert_eq!(g.inputs.len(), 21 + 16);
        let mut priced = file.clone();
        priced["fares"]["market"]["perStop"] = json!(-0.25);
        priced["fares"]["market"]["stopAt"] = json!([1., 2.]);
        let fares = GameNet::from_json(priced).unwrap().fares.unwrap();
        assert_eq!(fares["market"].per_stop, -0.25);
        assert_eq!(fares["market"].stop_at, [1., 2.]);
        assert_eq!(g.unused, ["borders"]);

        let mut changed = file.clone();
        changed["fares"]["nyc"]["zones"]["usd"] = json!([39]);
        let other = GameNet::from_json(changed).unwrap();
        let diff: Vec<_> = g.inputs.iter().zip(&other.inputs).filter(|(a, b)| a != b).map(|(a, _)| a.0.as_str()).collect();
        assert_eq!(diff, ["zones.usd"]);
        let mut unknown = file.clone();
        unknown["fares"]["nyc"]["weekend"] = json!(40);
        assert!(GameNet::from_json(unknown).err().unwrap().contains("weekend"));
        let mut missing = file.clone();
        missing["zones"] = json!(["tyo"]);
        assert!(GameNet::from_json(missing).err().unwrap().contains("tyo"));

        let mut more = file;
        more["net"]["stairs"] = json!([1]);
        assert!(GameNet::from_json(more).err().unwrap().contains("doesn't know: stairs"));
    }
}

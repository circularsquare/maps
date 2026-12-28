//! The player's network as the demand kernel sees it: stations, lines as ordered stops, run time
//! per hop, headway per period, seats and crush load per train. Plus a hand-made New York-ish
//! network for the synthetic city (25 lines, ~400 stations, radial, crosstown and orbital).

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
/// The share of a train car's riders a tram section takes, in route choice. Boarding has its own copy, the tram's
/// `TrainSpec::riders_scale`.
pub const TRAM_CARS: f32 = 0.75;
/// T-4079: a bus stop's walks to change reach this far, m, against `Params::xfer_walk_m` (300) between
/// stations: at 300 m a dense bus network's stops all joined (notes/T-4079.md).
pub const BUS_WALK_M: f32 = 150.0;
/// T-4079 (Anita 2026-11-23): a change on foot with no passage at a bus stop or BRT station takes this many real
/// minutes more than its walk, so a passage there saves one minute.
pub const CONNECTION_MIN: f32 = 1.0;

#[derive(Clone)]
pub struct Network {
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
    /// T-3888: per line, whether it is a ferry, whose trips pay no stairs (`Params::train_in_min`).
    /// Empty: none is.
    pub line_pier: Vec<bool>,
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
    /// Whether line `l` is a bus line (T-1577): its vehicle holds less than a tram section, the smallest rail vehicle
    /// (every bus size does, T-5565: a Standard bus `BUS_CARS`, an Articulated one half a car), whatever its stops are (a
    /// short bus between two train stations has no bus-only stop), or it has a bus-only stop.
    #[inline]
    pub fn bus_line(&self, l: usize) -> bool {
        self.line_crush.get(l).is_some_and(|&c| c > 0.0 && c < TRAM_CARS * super::api::CRUSH_PER_CAR)
            || self.line_stops[self.line_off[l] as usize..self.line_off[l + 1] as usize].iter().any(|&st| self.bus_only(st as usize))
    }
    /// T-3888: whether line `l`'s trips can pay the stairs: a train or a tram, not a bus or a ferry
    /// (`line_pier`).
    #[inline]
    pub fn stairs_line(&self, l: usize) -> bool {
        !self.line_pier.get(l).copied().unwrap_or(false) && !self.bus_line(l)
    }
    /// T-4041: whether stop `k` (an index into `line_stops`) is a tram stop on the street (`stop_street`).
    #[inline]
    pub fn street_stop(&self, k: usize) -> bool {
        self.stop_street.get(k).copied().unwrap_or(false)
    }
    /// T-3910, T-4041: whether a train or tram trip pays its boarding cost at stop `k`: every stop
    /// but a tram stop on the street (Anita 11-22: "we can also drop 2+2 boarding cost for street stops").
    #[inline]
    pub fn pays_ends(&self, k: usize) -> bool {
        !self.street_stop(k)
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
        rn_island: vec![],
        st_ups: vec![],
        st_passage: vec![],
        st_apart: vec![],
        catches: vec![],
        st_bus: vec![],
        st_tram: vec![],
        back_stops: vec![],
        line_pier: vec![],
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

/// A loaded save packed for the demand solver (`pack_save_net`): stations as `(lon, lat)`,
/// lines (rail, tram, and bus; no ferries), bus stop route stretches, and per-line track indices.
#[cfg(all(feature = "track-api", feature = "demand", not(target_arch = "wasm32")))]
pub struct PackedSave {
    pub net: RealNet,
    pub ll: Vec<f64>,
    pub catch_n: Vec<u32>,
    pub catch_ll: Vec<f64>,
    pub at: Vec<(u32, usize, usize)>,
}

/// Pack every running non-ferry line (rail, tram, and bus) from a loaded `TrackApi` using the same
/// `TrackApi` methods the game's `clockDemand.ts` (`buildSnapshot`, `busSnapshot`) calls:
/// `bus_stops`, `bus_catches`, and `bus_size` (`BUS_SIZE_CARS`).
///
/// For bus lines, `ls.stops` and `api.bus_stops(id)` share run-0 order and ids (asserted per row);
/// street stops (`station < 0`) use `bus_stops`'s `(x, y)` while station stops use `node_x/node_y`.
#[cfg(all(feature = "track-api", feature = "demand", not(target_arch = "wasm32")))]
pub fn pack_save_net(api: &crate::track::wasm::TrackApi) -> PackedSave {
    let w = api.world();
    let frame = w.net.frame();
    let slot = w.net.period_slot();
    let (mut ll, mut node_st) = (vec![], std::collections::HashMap::<u32, u32>::new());
    let (mut line_n, mut stops, mut times, mut tph, mut cars) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut catch_n, mut catch_ll) = (vec![], vec![]);
    let mut at: Vec<(u32, usize, usize)> = vec![];
    for l in 0..w.svc.lines.len() {
        let ls = &w.svc.lines[l];
        let id = l as u32;
        if !ls.running || ls.ferry || !w.net.line_ok(id) || ls.stops.len() < 2 {
            continue;
        }
        let n = ls.stops.len();
        at.push((id, stops.len(), n));
        if ls.is_bus() {
            let bs = api.bus_stops(id);
            let rows: Vec<&[f64]> = bs.chunks_exact(8).collect();
            assert_eq!(rows.len(), n, "bus line {id}: bus_stops len {} != ls.stops len {n}", rows.len());
            for (&s, c) in ls.stops.iter().zip(&rows) {
                assert_eq!(c[0] as u32, s, "bus line {id}: bus_stops id {} != ls.stops id {s}", c[0] as u32);
                let k = *node_st.entry(s).or_insert_with(|| {
                    // Station stops use the station node's position (not bus_stops's route point), matching clockDemand.ts.
                    let (x, y) = if c[5] < 0.0 {
                        (c[1], c[2])
                    } else {
                        (w.net.node_x[s as usize], w.net.node_y[s as usize])
                    };
                    let (lon, lat) = frame.to_lonlat(x, y);
                    ll.extend([lon, lat]);
                    (ll.len() / 2 - 1) as u32
                });
                stops.push(k);
            }
            let bc = api.bus_catches(id);
            let (mut off, mut cn) = (0usize, 0usize);
            while off < bc.len() {
                let m = bc[off] as usize;
                catch_n.push(m as u32);
                for pt in bc[off + 1..off + 1 + 2 * m].chunks_exact(2) {
                    let (lon, lat) = frame.to_lonlat(pt[0], pt[1]);
                    catch_ll.extend([lon, lat]);
                }
                off += 1 + 2 * m;
                cn += 1;
            }
            assert_eq!(cn, n, "bus line {id}: bus_catches count {cn} != stops len {n}");
            cars.push(BUS_SIZE_CARS[api.bus_size(id) as usize]);
        } else {
            for &s in &ls.stops {
                let k = *node_st.entry(s).or_insert_with(|| {
                    let (lon, lat) = frame.to_lonlat(w.net.node_x[s as usize], w.net.node_y[s as usize]);
                    ll.extend([lon, lat]);
                    (ll.len() / 2 - 1) as u32
                });
                stops.push(k);
            }
            catch_n.extend(std::iter::repeat(0u32).take(n));
            cars.push(w.net.line_data(id).unwrap().cars as f32);
        }
        let mut t = vec![0f32; 10 * n];
        for run in 0..2 {
            for q in 0..PERIODS {
                let p = &ls.runs[run].prof[slot[q]];
                for j in 0..n.min(p.arr.len()).saturating_sub(1) {
                    let dwell = if j == 0 { 0.0 } else { p.dep[j] - p.arr[j] };
                    let k = if run == 0 { j } else { n - 1 - j };
                    t[(run * PERIODS + q) * n + k] = (p.arr[j + 1] - p.dep[j] + dwell) as f32;
                }
            }
        }
        times.extend(t);
        tph.extend(w.svc.demand_tph(&w.net, l));
        line_n.push(n as u32);
    }
    if catch_ll.is_empty() {
        catch_n.clear();
    } else {
        assert_eq!(catch_n.len(), stops.len());
    }
    PackedSave {
        net: RealNet { st_xy: vec![], line_n, stops, times, tph, cars },
        ll,
        catch_n,
        catch_ll,
        at,
    }
}

#[cfg(all(test, feature = "track-api", feature = "demand", not(target_arch = "wasm32")))]
mod pack_save_tests {
    use super::*;
    use crate::track::wasm::test_util::tool_station;
    use crate::track::wasm::TrackApi;

    /// Checks docs/demand-kernel.md "Access and station-to-station times" (bus corridors and street
    /// stops) and "Loading and crowding" (bus car sizes).
    #[test]
    fn pack_save_net_includes_buses() {
        let mut a = TrackApi::new(-73.985, 40.758, true);
        a.set_cash(1e6);
        let step = 5000.0;
        let mut ns = vec![];
        for i in 0..2 {
            let from = if i == 0 { [0.0, 0.0, 0.0, 0.0, -1.0] } else { [1.0, ns[i] as f64, 0.0, 0.0, 0.0] };
            let ends: Vec<f64> = from.iter().chain([0.0, 0.0, (i + 1) as f64 * step, 0.0, -1.0].iter()).copied().collect();
            assert_eq!(a.add_route(&ends, &[], 2, false), 0, "{}", a.issue_text());
            if i == 0 {
                ns.push(a.nodes_info()[0] as u32);
            }
            ns.push(a.route_end());
        }
        let st: Vec<u32> = ns.iter().enumerate().map(|(i, &s)| tool_station(&mut a, s, 120, &format!("S{i}"))).collect();
        let rail = a.new_line_id();
        assert_eq!(a.set_line_with_trains(rail, &st, 6, 4, 2, 30.0, 180.0, 0, 0xd7263d, "Rail".into()), 0, "{}", a.issue_text());
        let b0 = a.new_line_id();
        assert_eq!(a.set_bus_line(b0, &[5000.0, 6100.0, 1.0, 5000.0, 100.0, 1.0], 480, 600, 1200, 30.0, 120.0, 0x2d7dd2, "B1".into()), 0, "{}", a.issue_text());
        let b1 = a.new_line_id();
        assert_eq!(a.set_bus_line(b1, &[10000.0, 6100.0, 1.0, 10000.0, 100.0, 1.0], 480, 600, 1200, 30.0, 120.0, 0x2d7dd2, "B2".into()), 0, "{}", a.issue_text());
        assert_eq!(a.set_bus_size(b1, 1), 0, "{}", a.issue_text());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_text());

        let packed = pack_save_net(&a);
        let w = a.world();
        let frame = w.net.frame();
        let rail_cars = w.net.line_data(rail).unwrap().cars as f32;
        assert_eq!(packed.net.line_n.len(), 3);
        assert_eq!(packed.net.cars, vec![rail_cars, BUS_CARS, 0.5]);
        assert_eq!(packed.catch_n.len(), packed.net.stops.len());

        // Rail line stops have zero catches.
        let (_, rail_off, rail_n) = packed.at[0];
        assert!(packed.catch_n[rail_off..rail_off + rail_n].iter().all(|&c| c == 0));

        // Walk catch_ll alongside bus lines b0 and b1.
        let mut catch_pt_off = 0usize;
        for (line_idx, bus_id) in [(1usize, b0), (2usize, b1)] {
            let (id, stop_off, n) = packed.at[line_idx];
            assert_eq!(id, bus_id);
            let bs = a.bus_stops(bus_id);
            let rows: Vec<&[f64]> = bs.chunks_exact(8).collect();
            assert_eq!(rows.len(), n);
            let mut saw_station = false;
            let mut saw_street = false;
            for (j, c) in rows.iter().enumerate() {
                let st_idx = packed.net.stops[stop_off + j] as usize;
                let (lon, lat) = (packed.ll[2 * st_idx], packed.ll[2 * st_idx + 1]);
                let cn = packed.catch_n[stop_off + j];
                if c[5] >= 0.0 {
                    saw_station = true;
                    let node = c[5] as usize;
                    let (ex, ey) = frame.to_lonlat(w.net.node_x[node], w.net.node_y[node]);
                    assert!((lon - ex).abs() < 1e-9 && (lat - ey).abs() < 1e-9, "station stop position mismatch");
                    assert_eq!(cn, 0);
                } else {
                    saw_street = true;
                    let (ex, ey) = frame.to_lonlat(c[1], c[2]);
                    assert!((lon - ex).abs() < 1e-9 && (lat - ey).abs() < 1e-9, "street stop position mismatch");
                    assert!(cn > 0);
                }
            }
            assert!(saw_station && saw_street);
            let bc = a.bus_catches(bus_id);
            let mut off = 0usize;
            for j in 0..n {
                let m = bc[off] as usize;
                assert_eq!(packed.catch_n[stop_off + j] as usize, m);
                for (p, pt) in bc[off + 1..off + 1 + 2 * m].chunks_exact(2).enumerate() {
                    let (ex, ey) = frame.to_lonlat(pt[0], pt[1]);
                    let k = 2 * (catch_pt_off + p);
                    assert!((packed.catch_ll[k] - ex).abs() < 1e-9 && (packed.catch_ll[k + 1] - ey).abs() < 1e-9);
                }
                catch_pt_off += m;
                off += 1 + 2 * m;
            }
        }
        assert_eq!(2 * catch_pt_off, packed.catch_ll.len());
    }
}


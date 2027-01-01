//! The boarding account (T-164, notes/T-164.md, docs/track-and-service.md 6.3): demand's riders per
//! period turned into a load per train and a crowd per platform.
//!
//! Demand decides who travels and by which line (SPEC 4); it reports, per line, direction, stop and
//! period, how many board and how many alight. Here those boardings arrive at the platform over the
//! period (a simple in-period shape, below), and each train of the line, in the order it reaches the
//! stop, lets off the line's share alighting there and takes on whoever is waiting, up to its crush
//! load. Whoever does not fit waits for the next train of the same line and direction, until full
//! trains have kept them `GIVE_UP_S` or the stop is full (`LineSvc::waiting_cap`, T-1067). Trains do
//! not block each other (no signals, SPEC 2.1), so each direction of each line is one independent
//! loop over its departures and stops.
//!
//! The account is a pure function of the service and the riders: nothing is saved. It is worked
//! out for a whole day whenever either changes (a line's inputs are hashed, so an edit redoes only
//! the lines it changed): a day of departures from 03:00 from empty platforms, or, for a direction
//! where someone is still waiting at the end of that day, two days with the second kept, so the
//! queue carries round. Each game hour's slice (`Boarding::hour`) is then read from it for the
//! trips drawn that hour.

use super::moves;
use super::net::Network;
use super::params::*;
use super::service::{Era, LineSvc, Service, Trip};
use super::span::{self, Mask};
use crate::clock::now_ms;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

pub use crate::shared::{
    shape_cum, shape_g, shape_strength, Shape, CRUSH_PER_CAR, PERIODS, RATED_PER_CAR, SEATS_PER_CAR, SHAPE,
    WAIT_FOR_ROOM_S,
};
pub const DAY: f64 = 86400.0;
/// T-1067: a rider whom full trains have kept this long past the first train they came for goes
/// another way (DECISIONS 2026-10-23).
pub const GIVE_UP_S: f64 = 5400.0;
/// T-1067: the most riders waiting on one platform side (a direction of a line at a stop), what a
/// 300 m platform's side 5 m deep holds at 0.3 m² a rider; whoever comes when it is full goes
/// another way. `WAITING_CAP` in app/src/game/boarding.ts.
pub const WAITING_CAP: f64 = 5000.0;
/// T-4052: the same at a bus stop, which has no platform: a bus's length of sidewalk (`BUS_LEN_M`) as deep,
/// 200. A bus (70 at crush) never fills a platform's 5,000, so the stop would hold every rider the next
/// 30 minutes' buses take, dozens of busloads on a frequent line.
pub const BUS_STOP_WAITING: f64 = super::bus::BUS_LEN_M * 5.0 / 0.3;
/// T-4052: the same at a BRT station, along its platform (`BRT_STATION_PLATFORM`), about 667.
pub const BRT_STATION_WAITING: f64 = BRT_STATION_PLATFORM as f64 * 5.0 / 0.3;
/// The period at game time `t`.
pub fn period_at(t: f64) -> usize {
    let h = (t / 3600.0).floor().rem_euclid(24.0);
    PERIOD_HOURS.iter().position(|&(a, b)| h >= a && h < b).unwrap_or(0)
}

/// Riders arriving at one platform (one stop of one direction of one line) over the day.
#[derive(Clone, Debug, Default)]
pub struct Arrivals {
    /// boardings in each period
    pub per: [f64; PERIODS],
    pub c: [f64; PERIODS],
    pub day: f64,
    /// T-842b: riders arrive only as the tolerance lets them (`span::Mask`: none while no train is
    /// due for hours), each period's total kept; None: over the whole period by its shape.
    masked: Option<Box<Masked>>,
}

#[derive(Clone, Debug, Default)]
struct Masked {
    /// the same for every kind of day's account of the service (T-2707)
    m: Arc<Mask>,
    /// per period, the mask's share over its riders by this platform's shape (0: no train due all
    /// period, and the period's riders arrive as if unmasked)
    norm: [f64; PERIODS],
    /// riders arrived from the start of the day to each of the mask's marks (`span::MARK_EVERY`);
    /// `cum` adds the segments after one in the order this sum did, so its sums are the same to the
    /// bit (T-2707)
    pre: Vec<f64>,
}


impl Arrivals {
    pub fn new(per: [f64; PERIODS], peak: &[f64; PERIODS]) -> Self {
        let c = std::array::from_fn(|p| {
            let (h0, h1) = PERIOD_HOURS[p];
            shape_strength(SHAPE[p], h1 - h0, peak[p])
        });
        Arrivals { per, c, day: per.iter().sum(), masked: None }
    }
    /// `new`, with riders spread only where `m` lets them arrive; a mask letting everyone arrive
    /// all day changes nothing.
    pub fn with_mask(per: [f64; PERIODS], peak: &[f64; PERIODS], m: Mask) -> Self {
        Self::with_shared(per, peak, Arc::new(m))
    }
    /// `with_mask` on a mask other platforms' accounts hold too.
    pub fn with_shared(per: [f64; PERIODS], peak: &[f64; PERIODS], m: Arc<Mask>) -> Self {
        let mut a = Self::new(per, peak);
        if m.is_empty() || m.all_one {
            return a;
        }
        // the shares worked out once (a ramp's are a logarithm each)
        let segs: Vec<(f64, f64, f64, bool)> = m.segs_from((0, 0)).collect();
        let mut x = Masked { norm: [0.0; PERIODS], pre: Vec::with_capacity(m.marks), m };
        for &(t, e, s, _) in &segs {
            let p = period_at(t);
            x.norm[p] += s * (a.w(p, e) - a.w(p, t));
        }
        let mut tot = 0.0;
        for &(t, e, s, mark) in &segs {
            if mark {
                x.pre.push(tot);
            }
            tot += a.seg(&x, t, s, t, e);
        }
        a.day = tot;
        a.masked = Some(Box::new(x));
        a
    }
    /// Period `p`'s shape: the share of its riders (unmasked) arrived by `s` seconds into the day.
    fn w(&self, p: usize, s: f64) -> f64 {
        let (a, b) = (PERIOD_HOURS[p].0 * 3600.0, PERIOD_HOURS[p].1 * 3600.0);
        shape_cum(SHAPE[p], self.c[p], ((s - a) / (b - a)).clamp(0.0, 1.0))
    }
    /// The mask's weight on riders in the segment starting at `t` with share `s`.
    fn eff(x: &Masked, t: f64, s: f64) -> f64 {
        let p = period_at(t);
        if x.norm[p] > 1e-9 { s / x.norm[p] } else { 1.0 }
    }
    /// Riders arriving in that segment between `u0` and `u1` seconds into the day.
    fn seg(&self, x: &Masked, t: f64, s: f64, u0: f64, u1: f64) -> f64 {
        let p = period_at(t);
        self.per[p] * Self::eff(x, t, s) * (self.w(p, u1) - self.w(p, u0))
    }
    /// Riders arrived since the start of game day 0 (negative before it).
    pub fn cum(&self, t: f64) -> f64 {
        let d = (t / DAY).floor();
        let s = t - d * DAY;
        let mut tot = d * self.day;
        if let Some(x) = &self.masked {
            let at = x.m.find(s);
            let (c, from) = x.m.mark_before(at);
            let mut pre = x.pre[c];
            let mut segs = x.m.segs_from(from);
            for _ in from.1..at.1 {
                let (t, e, sh, _) = segs.next().unwrap();
                pre += self.seg(x, t, sh, t, e);
            }
            let (t, _, sh, _) = segs.next().unwrap();
            return tot + pre + self.seg(x, t, sh, t, s);
        }
        for p in 0..PERIODS {
            let (a, b) = (PERIOD_HOURS[p].0 * 3600.0, PERIOD_HOURS[p].1 * 3600.0);
            if s >= b {
                tot += self.per[p];
            } else if s > a {
                tot += self.per[p] * shape_cum(SHAPE[p], self.c[p], (s - a) / (b - a));
            }
        }
        tot
    }
    /// Riders arriving per second at `t`.
    pub fn rate(&self, t: f64) -> f64 {
        let p = period_at(t);
        let (a, b) = (PERIOD_HOURS[p].0 * 3600.0, PERIOD_HOURS[p].1 * 3600.0);
        let s = t.rem_euclid(DAY);
        let r = self.per[p] / (b - a) * (1.0 + self.c[p] * shape_g(SHAPE[p], ((s - a) / (b - a)).clamp(0.0, 1.0)));
        match &self.masked {
            Some(x) => {
                let (u, sh) = x.m.seg(x.m.find(s));
                r * Self::eff(x, u, sh)
            }
            None => r,
        }
    }
}

/// What demand puts on one line: per period, direction and stop (in that direction's order),
/// boardings and alightings over the period. `n` is each run's stop count (`[n0, n1]`).
#[derive(Clone, Debug, Default)]
pub struct LineRiders {
    pub n: [usize; 2],
    /// `[run_slot(n[0], n[1], period, run, stop)]`
    pub board: Vec<f64>,
    pub alight: Vec<f64>,
    /// T-1255: riders coming to each platform, laid out as `board` (at least its boardings: past them,
    /// riders demand's hold turned away there, T-5901); empty when demand sent none, and then the boardings
    pub come: Vec<f64>,
    /// `[period][run]`: riders aboard as the run's trains reach its first stop, from the run before; read only
    /// where one feeds it (`line_carry`)
    pub aboard: [[f64; 2]; PERIODS],
}

impl LineRiders {
    #[inline]
    pub fn slot(&self, p: usize, r: usize, k: usize) -> usize {
        super::service::run_slot(self.n[0], self.n[1], p, r, k)
    }
}

/// One direction of one line over the day.
#[derive(Clone, Debug, Default)]
pub struct RunAccount {
    pub n: usize,
    /// The run's trains, which the service alone gives: the kinds of day that run the same trains hold one between
    /// them (`Boarding::ensure_where`, T-3160).
    pub trains: Arc<RunTrains>,
    /// `[trip * n + stop]`: riders aboard leaving the stop (0 at the last).
    pub load: Vec<f32>,
    /// `[trip * n + stop]`: riders left on the platform as the train leaves (`q_after`), riders who went another
    /// way then (T-1067: `GIVE_UP_S`, `WAITING_CAP`), never boarding (`gone`), and of those left, the ones who came
    /// since the train before (`left`, T-4052: each rider left behind counted once, at the first train they miss).
    pub queues: Queues,
    /// Per stop and hour of the day (`stop * 24 + hour`): riders who joined the queue and could not get on the
    /// first train to leave after they arrived (`Queues::left`; those turned away by a full platform never joined),
    /// and the longest anyone waited for a train leaving then.
    pub left_h: Vec<f32>,
    pub wait_h: Vec<f32>,
    pub arrivals: Vec<Arrivals>,
    /// Totals over the day, for checks: riders who arrived, boarded, alighted, went another way
    /// (through riders at a carry-on end are counted on both runs).
    pub arrived: f64,
    pub boarded: f64,
    pub alighted: f64,
    pub gave_up: f64,
    /// Riders still waiting at a stop once the day's last train has left it.
    pub leftover: f64,
    /// When the line's trains started, in its local time, if within this account's day (T-680):
    /// its platforms are empty then. Departures by time of day before it are the day wrapping
    /// round, not trains that ran. `NEG_INFINITY` otherwise.
    pub open: f64,
    /// Per stop, when its platform starts filling on the day the line opens (T-848): one headway
    /// before the first train to reach it, never before `open`. `NEG_INFINITY` otherwise.
    pub stop_open: Vec<f64>,
    /// Per period and stop (`p * n + k`), the km a boarder there rides on this line (`ride_km`).
    pub ride_km: Vec<f64>,
    /// Per stretch (stop k to k + 1), its metres (`seg_m`, T-5572), kept with the loads they weigh so what is
    /// worked out from the account stands with it while the line's stops are being edited.
    pub seg_m: Vec<f64>,
    /// Per stretch (stop k to k + 1 in this run's order) and hour of the day (`k * 24 + h`), the
    /// mean riders aboard the trains leaving its first stop in that hour, 0 with none
    /// (`hour_loads`, T-2236).
    pub hour_load: Vec<f32>,
}

/// `RunAccount::trains`: a run's departures over the account's day and when each leaves every stop.
#[derive(Clone, Debug, Default)]
pub struct RunTrains {
    /// Departures from the first stop, seconds into the day, sorted (one periodic day).
    pub deps: Vec<f64>,
    pub levels: Vec<u8>,
    pub vars: Vec<u8>,
    /// Per slot, the departure times from each stop, from the trip's start: the slot's own timetable's, then its
    /// variants'. T-3346 stage 2: `vars`, each departure's timetable variant (`Trip::var`).
    pub stop_dep: [Vec<Vec<f64>>; SLOTS],
    /// Per stop, the trips in the order they leave it in a day (`stop * trips + k`); `RunAccount::stop_times`
    /// gives the time of day each leaves it.
    pub order: TripOrder,
    /// Per departure, as `deps`, its time leaving the first stop not wrapped into the day: with
    /// `RunAccount::stop_dep_of` the time it leaves each stop (`leaves`). T-3939: worked out where read rather
    /// than kept per trip and stop, a third of the account's memory.
    pub dep0: Vec<f64>,
}

impl RunTrains {
    /// Every number the same to the bit, so either can stand for the other.
    fn same(&self, o: &RunTrains) -> bool {
        let bits = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        self.levels == o.levels
            && self.vars == o.vars
            && bits(&self.deps, &o.deps)
            && bits(&self.dep0, &o.dep0)
            && self.order == o.order
            && self.stop_dep.iter().zip(&o.stop_dep).all(|(a, b)| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| bits(x, y)))
    }
}

/// T-3939: `RunAccount::queues`, kept only where a number is not 0 (most trains of most lines leave nobody behind): a
/// bit per trip and stop, the count of set bits before each word, and the numbers. Read back to the bit.
#[derive(Clone, Debug, Default)]
pub struct Queues {
    bits: Vec<u64>,
    rank: Vec<u32>,
    pairs: Vec<[f32; 3]>,
}

impl Queues {
    pub fn new(q_after: &[f32], gone: &[f32], left: &[f32]) -> Queues {
        let words = q_after.len().div_ceil(64);
        let (mut bits, mut rank, mut pairs) = (vec![0u64; words], Vec::with_capacity(words), vec![]);
        for (w, word) in bits.iter_mut().enumerate() {
            rank.push(pairs.len() as u32);
            for b in 0..64 {
                let i = w * 64 + b;
                let (Some(&q), Some(&g), Some(&l)) = (q_after.get(i), gone.get(i), left.get(i)) else { break };
                if q.to_bits() != 0 || g.to_bits() != 0 || l.to_bits() != 0 {
                    *word |= 1 << b;
                    pairs.push([q, g, l]);
                }
            }
        }
        pairs.shrink_to_fit();
        Queues { bits, rank, pairs }
    }
    #[inline]
    fn pair(&self, i: usize) -> [f32; 3] {
        let (w, b) = (i / 64, i % 64);
        let word = self.bits.get(w).copied().unwrap_or(0);
        if word >> b & 1 == 0 {
            return [0.0; 3];
        }
        self.pairs[self.rank[w] as usize + (word & ((1u64 << b) - 1)).count_ones() as usize]
    }
    /// Riders left on the platform as trip and stop `i` (`trip * n + stop`) leaves.
    #[inline]
    pub fn q_after(&self, i: usize) -> f32 {
        self.pair(i)[0]
    }
    /// Riders who went another way as it left.
    #[inline]
    pub fn gone(&self, i: usize) -> f32 {
        self.pair(i)[1]
    }
    /// Of `q_after`, the riders who came since the train before: the riders it is the first to leave behind.
    #[inline]
    pub fn left(&self, i: usize) -> f32 {
        self.pair(i)[2]
    }
    /// Heap bytes held.
    pub fn heap_bytes(&self) -> usize {
        self.bits.capacity() * 8 + self.rank.capacity() * 4 + self.pairs.capacity() * 12
    }
    /// Trip-and-stop pairs kept (benches).
    pub fn kept(&self) -> usize {
        self.pairs.len()
    }
}

/// `x.rem_euclid(DAY)` to the bit, without the division's library call for a time above 0: `x - k * DAY` is
/// exact there (Sterbenz: `k * DAY` is within a factor of two of `x` once `k` is 1 or more), and a `k` one off
/// is put right by one exact step.
#[inline]
fn day_rem(x: f64) -> f64 {
    // (zeros too: -0.0 keeps its sign)
    if !(x > 0.0) || x >= 1e15 {
        return x.rem_euclid(DAY);
    }
    let mut r = x - (x / DAY).floor() * DAY;
    if r < 0.0 {
        r += DAY;
    } else if r >= DAY {
        r -= DAY;
    }
    r
}

/// T-4184: `RunTrains::order`, each entry a departure's index in the account: 16 bits wide when the run has at most
/// 65,536 departures a day (every line the game makes), else 32.
#[derive(Clone, Debug, PartialEq)]
pub enum TripOrder {
    Short(Vec<u16>),
    Wide(Vec<u32>),
}

impl Default for TripOrder {
    fn default() -> Self {
        TripOrder::Short(vec![])
    }
}

impl TripOrder {
    fn zeros(len: usize, trips: usize) -> TripOrder {
        if trips <= 1 << 16 { TripOrder::Short(vec![0; len]) } else { TripOrder::Wide(vec![0; len]) }
    }
    #[inline]
    pub fn get(&self, i: usize) -> usize {
        match self {
            TripOrder::Short(v) => v[i] as usize,
            TripOrder::Wide(v) => v[i] as usize,
        }
    }
    #[inline]
    pub fn try_get(&self, i: usize) -> Option<usize> {
        match self {
            TripOrder::Short(v) => v.get(i).map(|&x| x as usize),
            TripOrder::Wide(v) => v.get(i).map(|&x| x as usize),
        }
    }
    fn set(&mut self, i: usize, s: u32) {
        match self {
            TripOrder::Short(v) => v[i] = s as u16,
            TripOrder::Wide(v) => v[i] = s,
        }
    }
    fn slice(&self, a: usize, b: usize) -> OrdSlice<'_> {
        match self {
            TripOrder::Short(v) => OrdSlice::Short(&v[a..b]),
            TripOrder::Wide(v) => OrdSlice::Wide(&v[a..b]),
        }
    }
    pub fn heap_bytes(&self) -> usize {
        match self {
            TripOrder::Short(v) => v.capacity() * 2,
            TripOrder::Wide(v) => v.capacity() * 4,
        }
    }
}

/// One stop's part of a `TripOrder`.
#[derive(Clone, Copy)]
pub enum OrdSlice<'a> {
    Short(&'a [u16]),
    Wide(&'a [u32]),
}

impl OrdSlice<'_> {
    #[inline]
    pub fn get(&self, i: usize) -> usize {
        match self {
            OrdSlice::Short(v) => v[i] as usize,
            OrdSlice::Wide(v) => v[i] as usize,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            OrdSlice::Short(v) => v.len(),
            OrdSlice::Wide(v) => v.len(),
        }
    }
}

/// One stop's departures in the order they leave it in a day, sorted by time of day (`RunAccount::stop_times`).
pub struct StopTimes<'a> {
    ra: &'a RunAccount,
    k: usize,
    /// the departures' account indices, in that order
    pub ord: OrdSlice<'a>,
}

impl StopTimes<'_> {
    /// The time of day the `i`th of them leaves.
    #[inline]
    pub fn at(&self, i: usize) -> f64 {
        self.ra.leaves(self.ord.get(i), self.k)
    }
    /// As `slice::partition_point` over the times.
    pub fn partition_point(&self, pred: impl Fn(f64) -> bool) -> usize {
        let (mut lo, mut hi) = (0, self.ord.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.at(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

#[derive(Clone, Debug, Default)]
pub struct LineAccount {
    key: u64,
    /// T-4240: the line's service key alone (`Boarding::key`): the account is out of date for new riders only while it
    /// matches
    base: u64,
    /// T-4149: this account among every one this `Boarding` made (from 1), so a line's day read from it can be kept
    /// while it stands (`Boarding::window`)
    id: u64,
    /// The line's local time ahead of the game clock (T-309, `LineSvc::shift`): the account's
    /// times of day are its local times, so game time `t` is `t + shift` here.
    pub shift: f64,
    /// The day the trains actually run, around the line's latest change while it has eras: what happens at a moment (a
    /// trip's loads, a platform's crowd, "today") reads it.
    pub runs: Arc<[RunAccount; 2]>,
    /// The whole day figures by hour and period read (`typical`): `runs` itself without eras, else the line's service as
    /// it stands, or the last such day while `owed`; none before the first.
    whole: Option<Arc<[RunAccount; 2]>>,
    /// `typical_step` has yet to work out `whole` for this service.
    owed: bool,
}

/// The account for the whole network, and the riders it was worked out from: one of each per
/// kind of day (T-260, `day_kind_at`), as the same trains carry a weekday's, a Saturday's or a
/// Sunday's riders.
/// A kind with no riders reads the weekday's.
#[derive(Clone, Debug, Default)]
pub struct Boarding {
    /// busiest-hour factor per period (demand's, T-087)
    pub peak: [f64; PERIODS],
    /// per kind of day, per line id
    pub riders: [Vec<Option<LineRiders>>; DAY_KINDS],
    generation: [u64; DAY_KINDS],
    /// T-4260: per kind of day and line, an account dropped because its line stopped being drawable (paused, track broken,
    /// a stop added). `ensure_service_some` makes it again once the line is back (an undo, an unpause); an account never made
    /// yet is left to `ensure_some`.
    lost: [Vec<bool>; DAY_KINDS],
    pub accounts: [Vec<Option<LineAccount>>; DAY_KINDS],
    /// lines worked out again since `take_redone`
    redone: usize,
    /// T-4149: accounts made so far (`LineAccount::id`)
    made: u64,
    /// T-4149, T-4281: per line, its last block of `window` (past day, then today so far) and what it was read from,
    /// moved along as the clock runs while its accounts, service and local day stand: after an edit only the lines it
    /// touched are read again, and while the clock runs a read costs the departures it passed (`past_day` over every
    /// line was 125-445 ms on a 2,647-station game, asked twice an edit and every second or so while the clock runs)
    day_memo: RefCell<[Vec<Option<day::DayKept>>; 2]>,
    /// T-4149: per line and kind of day, its last `line_periods` and what it was read from (the panels ask every line's
    /// after each edit, `linesPeriods`)
    periods_memo: RefCell<HashMap<(usize, usize), ([u64; 3], Vec<f64>)>>,
    /// where `ensure_some` goes on from: day kind times lines plus line
    cursor: usize,
    /// T-4240: where `ensure_service_some` goes on from, likewise
    svc_cursor: usize,
    /// T-4456: the last hours' arrays kept per line (`hour_blocks`)
    kept_hours: Vec<hour::HourKept>,
    /// T-4456: the laps of the last `hour_kept_with` for the DEV timing: the trip memo's sync (the caller's), the account's
    /// step, the shares' keys, the shares worked out again, the array put together (ms), then how many shares and
    /// accounts were made again
    pub lap: [f64; 7],
    hour_clock: u64,
    /// T-2707: per line id, the service key (`key`) its arrival masks were made for, and per run
    /// the masks (`line_masks`), which every kind of day's account shares
    masks: Vec<Option<(u64, [RunMasks; 2])>>,
    /// Riders a day changing onto each platform (line, run, stop in the run's order) from other
    /// platforms (T-554, `set_transfers`). Only the timing of drawn crowds reads them.
    pub xfer: HashMap<(u32, u8, u32), Vec<Feeder>>,
    /// Per line id, the local game days its country runs as another kind than `day_kind_at`'s, and
    /// that kind: holidays, and its own weekend where that is not Saturday and Sunday (T-872,
    /// T-262, `set_holidays`). The clock worker keeps a window around now.
    pub holidays: HashMap<u32, Vec<(i64, usize)>>,
}

/// A platform riders change from, and riders a day making that change (T-554).
#[derive(Clone, Copy, Debug)]
pub struct Feeder {
    pub line: u32,
    pub run: u8,
    pub stop: u32,
    pub from_node: u32,
    pub to_node: u32,
    pub riders: f64,
}

/// Demand's transfer walk (kernel `Params::walk_detour`, `xfer_mps`): detour on the straight line
/// and walking speed, m/s.
const XFER_DETOUR: f64 = 1.3;
const XFER_MPS: f64 = 1.2;

struct Hash(u64);
impl Hash {
    fn new() -> Self {
        Hash(0xcbf29ce484222325)
    }
    /// a word at a time (T-4456: byte by byte, the scan of every line's key on each call cost 8 steps a number)
    fn add(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 ^= self.0 >> 32;
    }
    /// To the microsecond (or millionth of a train an hour): a plain joint cut into a line's track
    /// moves its times by about 1e-10 s, which must not redo its account (T-1780).
    fn f(&mut self, v: f64) {
        self.add(((v * 1e6).round() as i64) as u64);
    }
}

impl Boarding {
    /// Replace the riders. `packed`: 5 busiest-hour factors, then per line: line id, run 0 stop
    /// count `n0`, run 1 stop count `n1`, for each period the riders aboard as run 0's and run 1's trains
    /// reach their first stop, then for each period, boardings at each route node (run 0's `n0` stops, then
    /// run 1's `n1`, each in travel order: `n0 + n1`), then alightings likewise.
    pub fn set_riders(&mut self, packed: &[f32]) {
        self.set_riders_day(packed, 0);
    }

    /// `set_riders` for one kind of day (T-260).
    pub fn set_riders_day(&mut self, packed: &[f32], day: usize) {
        let day = day.min(DAY_KINDS - 1);
        self.generation[day] += 1;
        self.riders[day].clear();
        if packed.len() < PERIODS {
            return;
        }
        for p in 0..PERIODS {
            self.peak[p] = packed[p] as f64;
        }
        let mut i = PERIODS;
        while i + 3 + 2 * PERIODS <= packed.len() {
            let (id, n0, n1) = (packed[i] as usize, packed[i + 1] as usize, packed[i + 2] as usize);
            i += 3;
            let aboard = std::array::from_fn(|p| [0, 1].map(|r| packed[i + 2 * p + r].max(0.0) as f64));
            i += 2 * PERIODS;
            let row = n0 + n1;
            let len = PERIODS * row;
            if i + 2 * len > packed.len() {
                break;
            }
            let mut lr = LineRiders { n: [n0, n1], board: vec![0.0; len], alight: vec![0.0; len], come: vec![], aboard };
            for p in 0..PERIODS {
                for k in 0..row {
                    lr.board[p * row + k] = packed[i + p * 2 * row + k].max(0.0) as f64;
                    lr.alight[p * row + k] = packed[i + p * 2 * row + row + k].max(0.0) as f64;
                }
            }
            i += 2 * len;
            let riders = &mut self.riders[day];
            if riders.len() <= id {
                riders.resize(id + 1, None);
            }
            riders[id] = Some(lr);
        }
    }

    /// The riders coming to each platform on a kind of day (T-1255), after `set_riders_day`: per
    /// line its id, run 0 stop count `n0`, run 1 stop count `n1`, then for each period the riders at
    /// each route node (run 0's `n0` stops, then run 1's `n1`, in travel order: `n0 + n1`). Those
    /// beyond the boardings are riders demand's hold turned away there (T-5901); the account turns
    /// away whoever finds the queue too long.
    pub fn set_arrivals_day(&mut self, packed: &[f32], day: usize) {
        let day = day.min(DAY_KINDS - 1);
        self.generation[day] += 1;
        let mut i = 0;
        while i + 3 <= packed.len() {
            let (id, n0, n1) = (packed[i] as usize, packed[i + 1] as usize, packed[i + 2] as usize);
            i += 3;
            let len = PERIODS * (n0 + n1);
            if i + len > packed.len() {
                break;
            }
            if let Some(Some(lr)) = self.riders[day].get_mut(id) {
                if lr.n == [n0, n1] {
                    lr.come = packed[i..i + len].iter().map(|&v| v.max(0.0) as f64).collect();
                }
            }
            i += len;
        }
    }

    /// Demand's transfers between platforms (T-554): per pair the line, run, stop and station node
    /// (in the run's travel order) riders leave a train at, the same for the platform they board
    /// at, and riders a day.
    pub fn set_transfers(&mut self, packed: &[f32]) {
        self.xfer.clear();
        for c in packed.chunks_exact(9).filter(|c| c.iter().all(|v| v.is_finite())) {
            let to = (c[4] as u32, c[5] as u8, c[6] as u32);
            let f = Feeder {
                line: c[0] as u32, run: c[1] as u8, stop: c[2] as u32,
                from_node: c[3] as u32, to_node: c[7] as u32, riders: c[8] as f64,
            };
            if f.riders > 0.0 && (f.line, f.run, f.stop) != to {
                self.xfer.entry(to).or_default().push(f);
            }
        }
    }

    pub fn clear(&mut self) {
        for d in 0..DAY_KINDS {
            self.generation[d] += 1;
            self.riders[d].clear();
            self.accounts[d].clear();
            self.lost[d].clear();
        }
        self.masks.clear();
        self.xfer.clear();
        *self.day_memo.get_mut() = Default::default();
        self.periods_memo.get_mut().clear();
    }

    pub fn has_riders(&self) -> bool {
        !self.riders[0].is_empty()
    }

    /// Each line's days of another kind (T-872, T-262): per line, its id, a count `n`, then `n`
    /// pairs of a local game day and its kind.
    pub fn set_holidays(&mut self, packed: &[f64]) {
        self.holidays.clear();
        let mut i = 0;
        while i + 2 <= packed.len() {
            let (id, n) = (packed[i] as u32, packed[i + 1] as usize);
            let days = &packed[(i + 2).min(packed.len())..(i + 2 + 2 * n).min(packed.len())];
            if days.len() >= 2 {
                self.holidays.insert(id, days.chunks_exact(2).map(|d| (d[0] as i64, d[1] as usize)).collect());
            }
            i += 2 + 2 * n;
        }
    }

    /// The kind of day whose account line `line`'s local time `t` reads: its own, or the kind its
    /// country gives that day (a holiday, its own weekend, T-872, T-262), or the weekday's while
    /// that kind has no riders (an away or coming-back day the Sunday's first: the clock worker sends
    /// a superholiday's riders only while one is near, T-264, T-1373).
    pub fn kind_at(&self, t: f64, line: usize) -> usize {
        let day = (t / DAY).floor() as i64;
        let given = self.holidays.get(&(line as u32)).and_then(|d| d.iter().find(|x| x.0 == day)).map(|x| x.1);
        self.kind(given.unwrap_or_else(|| day_kind_at(t)))
    }
    /// The kind of day a trip of `line` belongs to, to its last stop: that of the local day whose timetable it runs
    /// (`Trip::day`). Its loads, boardings and shares are that day's; a platform's crowd is the hour's (`kind_at`).
    fn trip_kind(&self, line: usize, day: i64) -> usize {
        self.kind_at(day as f64 * DAY, line)
    }
    /// T-3521: which of a line's trains a kind of day's account runs (`Service::run_deps_as`): a
    /// Saturday's and a Sunday's (a public holiday's too) the weekends', every other kind (a
    /// superholiday's days among them) the weekdays' (`rowOfIn` in the app's
    /// game/holidayCalendar.ts gives the days the same way).
    pub fn kind_row(kind: usize) -> usize {
        match kind {
            1 | 2 => WEEKEND,
            _ => WEEKDAYS,
        }
    }

    pub(crate) fn kind(&self, day: usize) -> usize {
        let day = day.min(DAY_KINDS - 1);
        if !self.riders[day].is_empty() {
            day
        } else if (day == AWAY || day == BACK) && !self.riders[2].is_empty() {
            2
        } else {
            0
        }
    }

    /// What a line's account depends on in the service, hashed (the riders: `generation`).
    fn key(net: &Network, svc: &Service, l: usize) -> u64 {
        let ls = &svc.lines[l];
        let mut h = Hash::new();
        h.add(ls.cars as u64);
        h.f(ls.crush());
        h.add(net.line_trains[l].is_some() as u64);
        for stand in ls.close_stands() { h.f(stand); }
        // the lattice's waits under a headway (T-2607), which the arrival masks read
        for lev in 0..ROWS {
            h.add(net.line_auto[l].map_or(0, |a| a[lev] as u64 + 1));
        }
        h.f(ls.shift);
        // T-3542: moved hours, which cut the departures elsewhere (nothing at the default hours)
        if net.mix(l).is_some() {
            for c in net.hours(l) { h.add(c as u64 + 1000); }
            h.add(net.rows(l) as u64);
        }
        if ls.is_loop() {
            h.add(ls.kind as u64 + 100 + 10 * ls.one_way as u64);
        }
        h.add(u64::from(ls.carries_on[0]) + 2 * u64::from(ls.carries_on[1]));
        for t in net.line_tph[l] {
            h.f(t as f64);
        }
        // T-3521: the weekend rates, which the weekend accounts run
        if net.rest_solved {
            for lev in net.slots() {
                h.f(net.line_tph_on(l, WEEKEND, lev) as f64);
            }
            // T-3735: and where they differ, the weekends' own departures
            if net.runs_own_weekend(l) {
                for p in net.line_phase_rest_of(l as u32).into_iter().chain(net.line_split_rest_of(l as u32)) {
                    h.f(p as f64);
                }
            }
        }
        // T-4510: and the slots held on weekends, which run their own times whatever the rates
        if net.any_offset_rest(l as u32) {
            for p in net.weekend_phase_of(l as u32) {
                h.f(p as f64);
            }
        }
        // T-1925: the departure phases
        for p in net.line_phase_of(l as u32) {
            h.f(p as f64);
        }
        // the patterns before recent changes (T-206): the account's day holds their departures
        for e in svc.eras_of(l) {
            h.f(e.until);
            for lev in net.slots() {
                h.f(e.lat.tph[lev] as f64);
                h.f(e.lat.off[lev]);
                h.f(e.lat.phase[lev]);
            }
            h.f(e.lat.lead);
            h.f(e.lat.shift);
            for v in e.lat.hours.words() { h.add(v); }
            for v in moves::words(&e.moves) { h.add(v); }
        }
        // T-4544: the moved departures (nothing without)
        for v in moves::words(&svc.moves_of(l)) { h.add(v); }
        for r in 0..2 {
            for lev in net.slots() {
                let p = &ls.runs[r].prof[lev];
                h.f(p.duration);
                for &v in p.dep.iter() {
                    h.f(v);
                }
                // T-3346 stage 2: each train's own timetable
                let run = &ls.runs[r];
                if !run.vars[lev].is_empty() {
                    h.add(ls.timed.is_some() as u64);
                    for x in run.vars[lev].iter() {
                        x.prof.dep.iter().for_each(|&v| h.f(v));
                    }
                    run.pattern[lev].iter().for_each(|&(k, v)| h.add((k as u64) << 8 | v as u64));
                }
            }
        }
        h.0
    }

    /// Bring every running line's account up to date with the service and the riders.
    pub fn ensure(&mut self, net: &Network, svc: &Service) {
        self.ensure_some(net, svc, usize::MAX);
    }

    /// `ensure`, working out at most `max_lines` lines again; true if more are out of date. The
    /// clock worker calls it a few lines at a time after new riders, so it never blocks long.
    pub fn ensure_some(&mut self, net: &Network, svc: &Service, max_lines: usize) -> bool {
        self.ensure_where(net, svc, max_lines, false, None)
    }

    /// T-4240: `ensure_some` for the accounts whose line's service changed since they were made (an edit's), none out of
    /// date for new riders alone: those stand, read with the riders they were made from, until `ensure_some` reaches
    /// them. A line with riders and no account yet is left to `ensure_some` too (new riders for a kind of day give
    /// every line none). True if more are left.
    pub fn ensure_service_some(&mut self, net: &Network, svc: &Service, max_lines: usize) -> bool {
        self.ensure_where(net, svc, max_lines, true, None)
    }

    /// T-3550: `ensure_service_some` for only the kinds of day the hours starting at `epochs` read (each line's at its
    /// local time, `kind_at`), which is all an hour's loads wait for: a line's other kinds of day keep their accounts
    /// until `ensure_service_some` or `ensure_some` reaches them. True if more such accounts are left.
    pub fn ensure_hours_some(&mut self, net: &Network, svc: &Service, max_lines: usize, epochs: &[f64]) -> bool {
        self.ensure_where(net, svc, max_lines, true, Some(epochs))
    }

    fn ensure_where(&mut self, net: &Network, svc: &Service, max_lines: usize, service_only: bool, hours: Option<&[f64]>) -> bool {
        let nl = svc.lines.len();
        for day in 0..DAY_KINDS {
            self.accounts[day].resize(nl, None);
            self.accounts[day].truncate(nl);
            self.lost[day].resize(nl, false);
        }
        self.masks.resize(nl, None);
        // T-2699: the scan goes on from where the last call stopped, wrapping round, so a round of
        // steps hashes each line about once (from the start every call it hashed lines squared);
        // only a call that finds nothing out of date looks at every line. A line's service hash is
        // the same on every kind of day.
        let total = DAY_KINDS * nl;
        let mut svc_key: Vec<Option<u64>> = vec![None; nl];
        let mut done = 0;
        let from = if service_only { self.svc_cursor } else { self.cursor };
        for i in 0..total {
            let at = (from + i) % total;
            let (day, l) = (at / nl, at % nl);
            let ls = &svc.lines[l];
            if hours.is_some_and(|es| !es.iter().any(|&e| self.kind_at(e + ls.shift, l) == day)) {
                continue;
            }
            let ok = ls.running && l < net.line_count() && self.fitting_riders(day, l, ls).is_some();
            if !ok {
                if self.accounts[day][l].take().is_some() {
                    self.lost[day][l] = true;
                }
                continue;
            }
            let base = *svc_key[l].get_or_insert_with(|| Self::key(net, svc, l));
            let key = self.account_key(base, day);
            match &self.accounts[day][l] {
                Some(a) if a.key == key || (service_only && a.base == base) => continue,
                None if service_only && !self.lost[day][l] => continue,
                _ => {}
            }
            if done == max_lines {
                if service_only {
                    self.svc_cursor = at;
                } else {
                    self.cursor = at;
                }
                return true;
            }
            done += 1;
            let runs = Arc::new(self.simulate_day(net, svc, l, day, base, svc.eras_of(l)));
            // a whole day beside `runs` is left to `typical_step`, so no edit waits for it
            let owed = !svc.eras_of(l).is_empty();
            let last = self.accounts[day][l].take().and_then(|a| a.whole).filter(|w| w[0].n == runs[0].n && w[1].n == runs[1].n);
            let whole = if owed { last } else { Some(runs.clone()) };
            self.made += 1;
            self.lost[day][l] = false;
            self.accounts[day][l] = Some(LineAccount { key, base, id: self.made, shift: ls.shift, runs, whole, owed });
            self.redone += 1;
        }
        if service_only {
            return false;
        }
        // every line seen: no masks kept for a line without an account
        self.masks.truncate(nl);
        for (l, m) in self.masks.iter_mut().enumerate() {
            if self.accounts.iter().all(|a| a[l].is_none()) {
                *m = None;
            }
        }
        false
    }

    /// Kind of day `day`'s riders for line `l`, where their stop counts are its service's.
    fn fitting_riders(&self, day: usize, l: usize, ls: &LineSvc) -> Option<&LineRiders> {
        let want = [ls.run_stop_count(0), ls.run_stop_count(1)];
        self.riders[day].get(l)?.as_ref().filter(|r| r.n == want && r.n[0] >= 2 && r.n[1] >= 2)
    }

    /// Line `l`'s boardings on the day its run `r`'s train leaving at `departure` belongs to (`trip_kind`), then the
    /// share of the riders arriving at each stop who get off there, each laid out as `LineRiders::slot`; empty
    /// without riders for that day.
    pub fn line_alight(&self, net: &Network, svc: &Service, l: usize, r: usize, departure: f64) -> Vec<f64> {
        let Some(ls) = svc.lines.get(l) else { return vec![] };
        let Some(lr) = self.fitting_riders(self.trip_kind(l, svc.trip_day(net, l, r, departure)), l, ls) else { return vec![] };
        let (rides_on, feeder) = line_carry(ls, lr.n);
        let mut out = lr.board.clone();
        out.resize(2 * lr.board.len(), 0.0);
        let shares = &mut out[lr.board.len()..];
        for r in 0..2 {
            let alpha = alight_shares(lr, r, feeder[r].is_some(), rides_on[r]);
            for p in 0..PERIODS {
                let from = lr.slot(p, r, 0);
                shares[from..from + lr.n[r]].copy_from_slice(&alpha[p * lr.n[r]..(p + 1) * lr.n[r]]);
            }
        }
        out
    }

    fn account_key(&self, base: u64, day: usize) -> u64 {
        let mut h = Hash(base);
        h.add(self.generation[day]);
        h.0
    }

    /// Line `l`'s two runs on kind of day `day` (`base`: its service's `key`), over `eras` as `simulate_with`'s.
    fn simulate_day(&mut self, net: &Network, svc: &Service, l: usize, day: usize, base: u64, eras: &[Era]) -> [RunAccount; 2] {
        let lr = self.riders[day][l].as_ref().unwrap();
        if self.masks[l].as_ref().map_or(true, |m| m.0 != base) {
            self.masks[l] = Some((base, [0, 1].map(|r| line_masks(net, svc, l, r))));
        }
        let masks = &self.masks[l].as_ref().unwrap().1;
        // One day from the quiet of the night; a platform still waiting at its end means a
        // queue that carries round, so that direction is run again from a day earlier.
        let mut runs = simulate_line(net, svc, l, lr, &self.peak, masks, Some(Self::kind_row(day)), eras);
        // T-3160: a weekday's, a Saturday's and a Sunday's accounts mostly run the same trains (a line's own weekend
        // apart): an equal copy already held stands for this one
        for (r, ra) in runs.iter_mut().enumerate() {
            let held = self.accounts.iter().filter_map(|a| a.get(l)?.as_ref()).flat_map(|a| [&a.runs[r].trains, &a.typical()[r].trains]).find(|t| t.same(&ra.trains));
            if let Some(t) = held {
                ra.trains = t.clone();
            }
        }
        runs
    }

    /// Lines worked out again since the last call (checks and the debug readout).
    pub fn take_redone(&mut self) -> usize {
        std::mem::take(&mut self.redone)
    }

    /// The hour's trips (`Service::trips`, in its order) with their
    /// loads, and the platforms' crowds that hour. One flat array:
    ///
    /// `[trips, loads, queues, events, pulses, then per trip the index of its first load or -1 and
    /// the seconds from its departure to its last stop, then the loads, then per queue
    /// QUEUE_STRIDE numbers, then per event 2, then per pulse 2, then per event its train's
    /// arrival (T-1123), then per pulse the station node its riders come from and their walk (s,
    /// T-1124), then the count of full stretches, per one its line and run 0 stretch (T-1125), then
    /// per one the share of the day's trains packed to crush there (T-1152), then per one the
    /// riders' average wait there for a train with room (s, T-1160)]`.
    ///
    /// A trip's loads are riders aboard on each stop-to-stop stretch, numbered as on run 0 (a
    /// run 1 trip's are reversed), so the renderer looks them up by the stretch it draws.
    /// A queue is one platform: one stop of one direction of one line: node, line, run, its
    /// offset along run 0 (m), riders arriving steadily a second at the middle of the hour,
    /// riders left behind by a full train this hour, the longest wait for a train leaving this
    /// hour (s), riders arriving this hour, first event, event count, first pulse, pulse count,
    /// then the riders waiting when the hour starts (T-5903: `hour::waiting_at_start`).
    /// Its events are the trains leaving it from the last one before the hour to the first one
    /// after: seconds from `epoch`, and riders left on the platform as it went. Its pulses are
    /// riders changing from other lines' trains (`pulses`): seconds from `epoch` and riders.
    /// Inside the hour, the crowd grows at the steady rate plus the pulses.
    pub fn hour(&mut self, net: &Network, svc: &Service, epoch: f64) -> Vec<f32> {
        self.ensure(net, svc);
        self.hour_blocks(net, svc, epoch, &svc.trips(net, epoch, epoch + 3600.0), None)
    }
    /// T-4240: `hour`, bringing up to date only the accounts whose line's service changed, of the kind of day the hour
    /// reads (`ensure_hours_some`, T-3550): a line out of date for new riders alone gives the loads of the riders its
    /// account was made from, lined up with its trips all the same (its service is the one they were worked out on).
    pub fn hour_kept(&mut self, net: &Network, svc: &Service, epoch: f64) -> Vec<f32> {
        self.ensure_hours_some(net, svc, usize::MAX, &[epoch]);
        self.hour_blocks(net, svc, epoch, &svc.trips(net, epoch, epoch + 3600.0), None)
    }

    /// `hour_kept` with the hour's trips worked out already and each line's trip version from `TripMemo`.
    pub fn hour_kept_with(&mut self, net: &Network, svc: &Service, epoch: f64, trips: &[Trip], vers: &[u32]) -> Vec<f32> {
        let (t0, made) = (now_ms(), self.made);
        self.ensure_hours_some(net, svc, usize::MAX, &[epoch]);
        self.lap[1] = now_ms() - t0;
        self.lap[6] = (self.made - made) as f64;
        self.hour_blocks(net, svc, epoch, trips, Some(vers))
    }

    /// T-2236: per stretch in run 0's numbering and hour of the day (`t * 24 + h`), the mean load
    /// of the trains leaving its first stop in the hour as a share of the rated load, the fuller
    /// way's.
    fn stretch_hours(acc: &LineAccount, ls: &LineSvc) -> Vec<f64> {
        let n = acc.typical()[0].n;
        let s = n.saturating_sub(1);
        let rated = ls.rated();
        let mut out = vec![0.0f64; s * 24];
        for (r, ra) in acc.typical().iter().enumerate() {
            let rs = ra.n.saturating_sub(1);
            if ra.hour_load.len() != rs * 24 {
                continue;
            }
            for (k, range) in ls.stretch_cover(r, ra.n).into_iter().enumerate() {
                for t in range.start..range.end.min(s) {
                    for h in 0..24 {
                        let v = ra.hour_load[k * 24 + h] as f64 / rated;
                        if v > out[t * 24 + h] {
                            out[t * 24 + h] = v;
                        }
                    }
                }
            }
        }
        out
    }

    /// T-2236: per period and stretch (`p * (n - 1) + t`), the busiest hour's load in the period
    /// as a share of the rated load (`stretch_hours`).
    fn period_peaks(acc: &LineAccount, ls: &LineSvc) -> Vec<f64> {
        let sh = Self::stretch_hours(acc, ls);
        let s = sh.len() / 24;
        let mut out = vec![0.0f64; PERIODS * s];
        for t in 0..s {
            for h in 0..24 {
                let p = period_at(h as f64 * 3600.0);
                out[p * s + t] = out[p * s + t].max(sh[t * 24 + h]);
            }
        }
        out
    }

    /// T-2337: per hour of the day, the load on the line's fullest stretch as a share of the rated load
    /// (`stretch_hours`): the line's load by hour, 24 numbers (zeros for a line with no stretch).
    fn hour_peaks(acc: &LineAccount, ls: &LineSvc) -> Vec<f64> {
        let mut out = vec![0.0f64; 24];
        for by_hour in Self::stretch_hours(acc, ls).chunks(24) {
            for (o, &v) in out.iter_mut().zip(by_hour) {
                *o = o.max(v);
            }
        }
        out
    }

    /// The riders changing onto platform `q` (line, run, stop) from other lines' trains (T-554),
    /// in the hour before game time `epoch` and the hour from it: each hour, a feeding
    /// platform's share of `q`'s boardings (demand's transfers a day over its boardings a day) of
    /// the riders arriving at `q` that hour, split over the trains leaving the feeding platform
    /// by the riders each brings in, reaching `q` a transfer walk after the train stops (T-1124).
    /// Pushed onto `out` in time order as (seconds from `epoch`, riders, the feeding station's
    /// node, the walk in seconds). Returns the share of
    /// the hour's arrivals they carry; the rest arrive steadily. A feeding platform with no
    /// train bringing riders in an hour, or under one rider a train, leaves its share steady.
    fn pulses(&self, net: &Network, svc: &Service, epoch: f64, q: (usize, usize, usize), arr: &Arrivals, node: u32, out: &mut Vec<(f32, f32, f32, f32)>) -> f64 {
        let (l, r, k) = q;
        let Some(fs) = self.xfer.get(&(l as u32, r as u8, k as u32)) else { return 0.0 };
        let Some(ls) = svc.lines.get(l) else { return 0.0 };
        let local = epoch + ls.shift;
        // shares of the platform's boardings, never more than all of them
        let per = 1.0 / arr.day.max(fs.iter().map(|f| f.riders).sum());
        let (x0, y0) = (net.node_x[node as usize], net.node_y[node as usize]);
        let start = out.len();
        let mut carried = 0.0;
        let mut trains: Vec<(f64, f64)> = vec![];
        for f in fs {
            let fl = f.line as usize;
            let Some(fls) = svc.lines.get(fl).filter(|x| !x.is_bus() || x.ferry) else { continue };
            let fe = epoch + fls.shift;
            let Some(Some(acc)) = self.accounts[self.kind_at(fe, fl)].get(fl) else { continue };
            let ra = &acc.runs[(f.run as usize).min(1)];
            let (m, n, kf) = (ra.trains.deps.len(), ra.n, f.stop as usize);
            // nobody arrives at a first stop
            if m == 0 || kf == 0 || kf >= n {
                continue;
            }
            let run = &fls.runs[(f.run as usize).min(1)];
            let Some(fnode) = fls.stop_node((f.run as usize).min(1), kf) else { continue };
            // Stop indexes can move to other stations before demand catches up with an edit.
            if fnode != f.from_node || node != f.to_node { continue; }
            let fnode = fnode as usize;
            let d = crate::track::frame::wrap_dx(net.node_x[fnode] - x0).hypot(net.node_y[fnode] - y0) / net.k_at(y0);
            let walk = d * XFER_DETOUR / XFER_MPS;
            let ts = ra.stop_times(kf);
            let ord = ts.ord;
            let h0 = fe.rem_euclid(DAY);
            // T-1124: riders get off as the train stops, its stand before it leaves
            let stand = |i: usize| Some(fls.prof_of((f.run as usize).min(1), ra.trains.levels[i] as usize, ra.trains.vars[i])).and_then(|p| Some(p.dep.get(kf)? - p.arr.get(kf)?)).unwrap_or(0.0).max(0.0);
            let most = run.prof.iter().chain(run.vars.iter().flat_map(|v| v.iter()).map(|x| &*x.prof)).filter_map(|p| Some(p.dep.get(kf)? - p.arr.get(kf)?)).fold(0.0f64, f64::max);
            for a in [-3600.0, 0.0] {
                // the trains whose riders reach `q` in [a, a + 3600), weighed by riders aboard
                trains.clear();
                let (lo, hi) = (h0 + a - walk, h0 + a + 3600.0 - walk);
                for d in ((lo / DAY).floor() as i64)..=(((hi + most) / DAY).floor() as i64) {
                    let off = d as f64 * DAY;
                    let (i0, i1) = (ts.partition_point(|t| t + off < lo), ts.partition_point(|t| t + off < hi + most));
                    for j in i0..i1 {
                        let reach = ts.at(j) + off - stand(ord.get(j)) - h0 + walk;
                        let w = ra.load[ord.get(j) * n + kf - 1] as f64;
                        if w > 0.0 && reach >= a && reach < a + 3600.0 {
                            trains.push((reach, w));
                        }
                    }
                }
                let wsum: f64 = trains.iter().map(|t| t.1).sum();
                let riders = f.riders * per * (arr.cum(local + a + 3600.0) - arr.cum(local + a));
                // under one rider a train would not show: kept steady, and the slice small
                if wsum <= 0.0 || riders < trains.len() as f64 {
                    continue;
                }
                out.extend(trains.iter().map(|&(t, w)| (t as f32, (riders * w / wsum) as f32, fnode as f32, walk as f32)));
                if a == 0.0 {
                    carried += f.riders * per;
                }
            }
        }
        out[start..].sort_by(|a, b| a.0.total_cmp(&b.0));
        carried
    }

    /// Append a trip's loads (run 0's stretch order) and return where they start, or -1 when it
    /// has no account. `r1_cover` is run 1's stretch cover (`LineSvc::stretch_cover`), built once per line.
    fn trip_loads(&self, t: &Trip, day: usize, r1_cover: Option<&[std::ops::Range<usize>]>, loads: &mut Vec<f32>) -> f32 {
        let Some(Some(acc)) = self.accounts[day].get(t.line as usize) else { return -1.0 };
        let ra = &acc.runs[t.run as usize];
        let Some(i) = ra.find(t.draw + acc.shift) else { return -1.0 };
        let s0 = acc.runs[0].n.saturating_sub(1);
        let at = loads.len();
        loads.resize(at + s0, 0.0);
        let n = ra.n;
        if t.run == 0 {
            for k in 0..s0.min(n.saturating_sub(1)) {
                loads[at + k] = ra.load[i * n + k];
            }
        } else if let Some(cover) = r1_cover {
            for (k, range) in cover.iter().enumerate().take(n.saturating_sub(1)) {
                let v = ra.load[i * n + k];
                for s in range.start..range.end.min(s0) {
                    if v > loads[at + s] {
                        loads[at + s] = v;
                    }
                }
            }
        }
        at as f32
    }

    /// A line's day in the account, for its panel (T-230): `[fullest train's riders as a share of
    /// crush, trains packed full, riders left behind by a full train, longest wait (s), spans, then
    /// per span the first and last time (s into the day) a full train leaves the stop where it is
    /// fullest]`. Full trains less than half an hour apart are one span. Empty without an account.
    pub fn line_summary(&self, svc: &Service, l: usize) -> Vec<f64> {
        self.line_summary_day(svc, l, 0)
    }

    /// `line_summary` on a kind of day (T-260).
    pub fn line_summary_day(&self, svc: &Service, l: usize, day: usize) -> Vec<f64> {
        let Some(Some(acc)) = self.accounts[self.kind(day)].get(l) else { return vec![] };
        let Some(ls) = svc.lines.get(l) else { return vec![] };
        let cap = ls.crush();
        let (mut fullest, mut left, mut wait) = (0.0f64, 0.0f64, 0.0f64);
        let mut full: Vec<f64> = vec![];
        for ra in acc.runs.iter() {
            let n = ra.n;
            for j in 0..ra.trains.deps.len() {
                let (mut best, mut at) = (0.0f64, 0usize);
                for k in 0..n {
                    let v = ra.load[j * n + k] as f64;
                    if v > best {
                        best = v;
                        at = k;
                    }
                }
                fullest = fullest.max(best / cap);
                if best >= cap - 0.5 {
                    let off = ra.stop_dep_of(j).get(at).copied().unwrap_or(0.0);
                    full.push((ra.trains.deps[j] + off).rem_euclid(DAY));
                }
            }
            left += ra.left_h.iter().map(|&v| v as f64).sum::<f64>();
            wait = wait.max(ra.wait_h.iter().fold(0.0f32, |a, &b| a.max(b)) as f64);
        }
        full.sort_by(f64::total_cmp);
        let mut spans: Vec<(f64, f64)> = vec![];
        for &t in &full {
            match spans.last_mut() {
                Some(s) if t - s.1 <= 1800.0 => s.1 = t,
                _ => spans.push((t, t)),
            }
        }
        let mut out = vec![fullest, full.len() as f64, left, wait, spans.len() as f64];
        for (a, b) in spans {
            out.extend([a, b]);
        }
        out
    }

    /// Today so far (T-293): every line's departures from midnight to game time `t`, read from the
    /// account of `t`'s kind of day (the account's day is periodic, so the hours after midnight
    /// are its own). One flat array: the line count, then per line with an account its id, stop
    /// count `n`, riders boarded, trains that left packed full, riders left behind by a full
    /// train, the fullest train's riders as a share of crush, the number of spans of full trains,
    /// per span its first and last time (s into the day), then boardings at each stop in the
    /// line's own stop order (both directions), then the stations only the way back stops at, then
    /// its trains in service at `t` and how many
    /// of them are packed full on their trip (`DayKept::under_way`, T-472), then the trips counted, the
    /// number the full ones are out of (T-481), then for the period now on `t`'s kind of day the
    /// rider-seconds waited after full trains, riders arriving and the trips' riders aboard by distance
    /// (`crowding`, T-491), the riders who came to the stops in the window, turned away and left behind included, each
    /// once (`day::Stop::came`, T-4232), and the busiest hour's load in the period on the fullest stretch as
    /// a share of the rated load (`period_peaks`, T-2236).
    ///
    /// A stop's boardings since midnight telescope: the riders who have arrived by its last
    /// departure, less those still waiting after it, less the same at its last departure before
    /// midnight, less those who went another way (`day::Stop`). Riders left behind are counted per departure as in
    /// `simulate` (who arrived since the train before and is still waiting).
    #[cfg(test)]
    pub fn today(&self, net: &Network, svc: &Service, t: f64) -> Vec<f64> {
        self.window(net, svc, t, false, true)
    }

    /// A line's day by period (T-477, T-491), on a kind of day: per period `PERIOD_STRIDE`
    /// numbers (`crowding`), then per period the rider-seconds waited after full trains at each
    /// stop, both directions, in the line's stop order (T-818: where they wait; T-1255: with each
    /// rider turned away at `WAIT_FOR_ROOM_S`), then per period the riders arriving at each stop
    /// likewise (T-1255), then per period the rider-seconds waited after full trains at the first
    /// stop of each of the `n - 1` stretches, and the riders arriving there, each the fuller way's
    /// (T-1926), then per period the busiest hour's load on each stretch as a share of the rated
    /// load (`period_peaks`, T-2236: the line panel's crowding), then the line's load by hour of the day, 24 numbers
    /// (`hour_peaks`, T-2337). Empty without an account, or before its first whole day.
    pub fn line_periods(&self, svc: &Service, l: usize, day: usize) -> Vec<f64> {
        let kind = self.kind(day);
        let Some(Some(acc)) = self.accounts[kind].get(l) else { return vec![] };
        let Some(ls) = svc.lines.get(l).filter(|_| acc.has_whole()) else { return vec![] };
        // T-4149: kept while its account (made once, never changed) and the loads it is measured against stand
        let key = [acc.id, ls.crush().to_bits(), ls.rated().to_bits()];
        if let Some((k, v)) = self.periods_memo.borrow().get(&(l, kind)) {
            if *k == key {
                return v.clone();
            }
        }
        let out = Self::line_periods_of(acc, ls);
        self.periods_memo.borrow_mut().insert((l, kind), (key, out.clone()));
        out
    }

    /// T-4149: `line_periods` worked out, nothing kept used (`?patch=check`).
    pub fn line_periods_whole(&self, svc: &Service, l: usize, day: usize) -> Vec<f64> {
        let Some(Some(acc)) = self.accounts[self.kind(day)].get(l) else { return vec![] };
        let Some(ls) = svc.lines.get(l).filter(|_| acc.has_whole()) else { return vec![] };
        Self::line_periods_of(acc, ls)
    }

    fn line_periods_of(acc: &LineAccount, ls: &LineSvc) -> Vec<f64> {
        let mut out = Self::crowding(acc, ls).concat();
        let n = acc.typical()[0].n;
        let s0 = n.saturating_sub(1);
        let mut stretch_here = vec![0.0f64; PERIODS * s0];
        let mut stretch_came = vec![0.0f64; PERIODS * s0];
        let mut at = vec![0.0f64; PERIODS * n];
        // T-1255: per period and stop, the riders arriving there, both directions
        let mut came = vec![0.0f64; PERIODS * n];
        for (r, ra) in acc.typical().iter().enumerate() {
            let rn = ra.n;
            let stop_map = ls.run0_stops(r, rn);
            let covers = ls.stretch_cover(r, rn);
            for k in 0..rn {
                if let Some(s) = stop_map[k].filter(|&s| s < n) {
                    for p in 0..PERIODS {
                        came[p * n + s] += ra.arrivals[k].per[p];
                    }
                }
            }
            let m = ra.trains.deps.len();
            for k in 0..rn {
                let ts = ra.stop_times(k);
                let ord = ts.ord;
                let s = stop_map[k].filter(|&s| s < n);
                let mut here = [0.0f64; PERIODS];
                let t0 = if m > 0 { ts.at(0) } else { 0.0 };
                let mut ti = t0;
                for i in 0..m {
                    let q = ra.queues.q_after(ord.get(i) * rn + k) as f64;
                    let gone = ra.queues.gone(ord.get(i) * rn + k) as f64;
                    let next = if i + 1 < m { ts.at(i + 1) } else { t0 + DAY };
                    let gap = next - ti;
                    let w = q * gap.max(0.0) + gone * WAIT_FOR_ROOM_S;
                    if let Some(s) = s {
                        at[period_at(ti) * n + s] += w;
                    }
                    here[period_at(ti)] += w;
                    ti = next;
                }
                // T-1926: the stretch leaving this stop, in run 0's numbering; the fuller way's
                if let Some(range) = covers.get(k) {
                    for t in range.start..range.end.min(s0) {
                        for p in 0..PERIODS {
                            let c = ra.arrivals[k].per[p];
                            let at_t = p * s0 + t;
                            if c > 0.0 && here[p] * stretch_came[at_t] >= stretch_here[at_t] * c {
                                stretch_here[at_t] = here[p];
                                stretch_came[at_t] = c;
                            }
                        }
                    }
                }
            }
        }
        out.extend(at);
        out.extend(came);
        out.extend(stretch_here);
        out.extend(stretch_came);
        out.extend(Self::period_peaks(acc, ls));
        out.extend(Self::hour_peaks(acc, ls));
        out
    }

    /// Per period: trains leaving in it, those packed full somewhere on their trip, riders
    /// arriving at the line's platforms, riders a full train left behind, rider-seconds spent
    /// waiting for a later train after a full one (each left behind waits the gap to the next
    /// departure; T-1255: each rider who went another way counts `WAIT_FOR_ROOM_S`), and
    /// each trip's riders aboard averaged over the distance between its stops, summed over the trips
    /// (T-5572: the line panel's Average load); then the waiting
    /// rider-seconds and the riders arriving each times the km they ride (`ride_km`), so the app
    /// can weigh riders by the fare they pay (T-818); then the riders who went another way; then
    /// the waiting rider-seconds and the riders arriving at the platforms where trains come full
    /// (`BUSY_PLATFORM_S`, T-1255: the line panel's crowding).
    fn crowding(acc: &LineAccount, ls: &LineSvc) -> [[f64; PERIOD_STRIDE]; PERIODS] {
        let cap = ls.crush();
        let mut out = [[0.0f64; PERIOD_STRIDE]; PERIODS];
        for ra in acc.typical() {
            let (n, m) = (ra.n, ra.trains.deps.len());
            if m == 0 {
                continue;
            }
            // T-5572: by the stretches' km, as fares and running costs go, not their minutes
            let seg_m = &ra.seg_m;
            let trip_m: f64 = seg_m.iter().sum();
            for j in 0..m {
                let p = &mut out[period_at(ra.trains.deps[j])];
                p[0] += 1.0;
                let load = &ra.load[j * n..(j + 1) * n];
                if load.iter().any(|&v| v as f64 >= cap - 0.5) {
                    p[1] += 1.0;
                }
                if trip_m > 0.0 {
                    p[5] += seg_m.iter().zip(load).map(|(&d, &v)| d * v as f64).sum::<f64>() / trip_m;
                }
            }
            let km = |p: usize, k: usize| ra.ride_km.get(p * n + k).copied().unwrap_or(0.0);
            for k in 0..n {
                for (p, o) in out.iter_mut().enumerate() {
                    o[2] += ra.arrivals[k].per[p];
                    o[7] += ra.arrivals[k].per[p] * km(p, k);
                }
                for h in 0..24 {
                    out[period_at(h as f64 * 3600.0)][3] += ra.left_h[k * 24 + h] as f64;
                }
                let ts = ra.stop_times(k);
                let ord = ts.ord;
                let mut here = [0.0f64; PERIODS];
                let t0 = ts.at(0);
                let mut ti = t0;
                for i in 0..m {
                    let q = ra.queues.q_after(ord.get(i) * n + k) as f64;
                    let gone = ra.queues.gone(ord.get(i) * n + k) as f64;
                    let next = if i + 1 < m { ts.at(i + 1) } else { t0 + DAY };
                    let gap = next - ti;
                    let p = period_at(ti);
                    ti = next;
                    // T-1255: a rider who went another way counts the wait they would not take
                    let w = q * gap.max(0.0) + gone * WAIT_FOR_ROOM_S;
                    out[p][4] += w;
                    out[p][6] += w * km(p, k);
                    out[p][8] += gone;
                    here[p] += w;
                }
                // T-1255: the platforms where trains come full, those whose riders wait
                // `BUSY_PLATFORM_S` or more on average
                for (p, o) in out.iter_mut().enumerate() {
                    let came = ra.arrivals[k].per[p];
                    if came > 0.0 && here[p] >= BUSY_PLATFORM_S * came {
                        o[9] += here[p];
                        o[10] += came;
                    }
                }
            }
        }
        out
    }

    /// The past 24 hours to game time `t` (T-446), in `today`'s layout: the rest of yesterday from
    /// the time of day now, read from yesterday's kind of day, then today so far. Span times are s
    /// from today's local midnight, so yesterday's are negative.
    pub fn past_day(&self, net: &Network, svc: &Service, t: f64) -> Vec<f64> {
        self.window(net, svc, t, true, true)
    }

    /// T-4149: `past_day` read whole, nothing kept used or kept: what the kept blocks must equal (`?patch=check`).
    pub fn past_day_whole(&self, net: &Network, svc: &Service, t: f64) -> Vec<f64> {
        self.window(net, svc, t, true, false)
    }

    /// T-2707: heap bytes held, by structure (benches).
    pub fn mem_bytes(&self) -> Vec<(&'static str, usize)> {
        use std::mem::size_of;
        let v = |c: usize, s: usize| c * s;
        let mut seen = std::collections::HashSet::new();
        let mut trains_seen = std::collections::HashSet::new();
        let mut out: Vec<(&'static str, usize)> = vec![];
        let mut add = |k: &'static str, b: usize| match out.iter_mut().find(|x| x.0 == k) {
            Some(x) => x.1 += b,
            None => out.push((k, b)),
        };
        for d in 0..DAY_KINDS {
            add("riders", v(self.riders[d].capacity(), size_of::<Option<LineRiders>>()));
            for lr in self.riders[d].iter().flatten() {
                add("riders", v(lr.board.capacity() + lr.alight.capacity() + lr.come.capacity(), 8));
            }
            add("accounts", v(self.accounts[d].capacity(), size_of::<Option<LineAccount>>()));
            for acc in self.accounts[d].iter().flatten() {
                let beside = acc.whole.iter().filter(|w| !Arc::ptr_eq(w, &acc.runs));
                for ra in acc.runs.iter().chain(beside.flat_map(|w| w.iter())) {
                    let t = &ra.trains;
                    if trains_seen.insert(Arc::as_ptr(t)) {
                        add("deps, levels, stop_dep", size_of::<RunTrains>() + v(t.deps.capacity(), 8) + 2 * t.levels.capacity() + t.stop_dep.iter().map(|s| v(s.capacity(), size_of::<Vec<f64>>()) + s.iter().map(|x| x.capacity() * 8).sum::<usize>()).sum::<usize>());
                        add("order, dep0", t.order.heap_bytes() + v(t.dep0.capacity(), 8));
                    }
                    add("load", v(ra.load.capacity(), 4));
                    add("queues", ra.queues.heap_bytes());
                    add("left_h, wait_h, hour_load", v(ra.left_h.capacity() + ra.wait_h.capacity() + ra.hour_load.capacity(), 4));
                    add("stop_open, ride_km, seg_m", v(ra.stop_open.capacity() + ra.ride_km.capacity() + ra.seg_m.capacity(), 8));
                    add("arrivals", v(ra.arrivals.capacity(), size_of::<Arrivals>()));
                    for a in &ra.arrivals {
                        if let Some(x) = &a.masked {
                            if seen.insert(Arc::as_ptr(&x.m)) {
                                add("mask segments", size_of::<Mask>() + x.m.heap_bytes());
                            }
                            add("mask pre", size_of::<Masked>() + v(x.pre.capacity(), 8));
                        }
                    }
                }
            }
        }
        add("masks kept", v(self.masks.capacity(), size_of::<Option<(u64, [RunMasks; 2])>>()));
        for runs in self.masks.iter().flatten() {
            for m in runs.1.iter().flatten().flatten() {
                add("masks kept", size_of::<Arc<Mask>>());
                if seen.insert(Arc::as_ptr(m)) {
                    add("mask segments", size_of::<Mask>() + m.heap_bytes());
                }
            }
        }
        for (memo, what) in self.day_memo.borrow().iter().zip(["today so far kept", "past day kept"]) {
            add(what, v(memo.capacity(), size_of::<Option<day::DayKept>>()) + memo.iter().flatten().map(|k| k.heap_bytes()).sum::<usize>());
        }
        out
    }

    /// Riders aboard a trip of timetable day `day` leaving each stop, in its own stop order (checks and inspectors).
    pub fn trip_account(&self, line: u32, run: usize, dep: f64, day: i64) -> Option<Vec<f32>> {
        // the line's local time (T-309): both kinds of day's accounts carry the same shift
        let shift = self.accounts[0].get(line as usize).and_then(|a| a.as_ref()).map_or(0.0, |a| a.shift);
        let ra = &self.accounts[self.trip_kind(line as usize, day)].get(line as usize)?.as_ref()?.runs[run];
        let i = ra.find(dep + shift)?;
        Some(ra.load[i * ra.n..(i + 1) * ra.n].to_vec())
    }
}

pub const QUEUE_STRIDE: usize = 13;
/// Numbers per period in `Boarding::line_periods` (T-491).
pub const PERIOD_STRIDE: usize = 11;

impl RunAccount {
    /// Departure `j`'s times leaving each stop, from its start (its variant's, T-3346 stage 2).
    pub fn stop_dep_of(&self, j: usize) -> &[f64] {
        self.trains.stop_dep[self.trains.levels[j] as usize].get(self.trains.vars.get(j).copied().unwrap_or(0) as usize).map_or(&[], |v| &v[..])
    }

    /// The time of day departure `j` leaves stop `k` (the same sum `simulate_with` orders by).
    #[inline]
    pub fn leaves(&self, j: usize, k: usize) -> f64 {
        day_rem(self.trains.dep0[j] + self.stop_dep_of(j).get(k).copied().unwrap_or(0.0))
    }

    /// Stop `k`'s departures in the order they leave it in a day.
    pub fn stop_times(&self, k: usize) -> StopTimes<'_> {
        let m = self.trains.deps.len();
        StopTimes { ra: self, k, ord: self.trains.order.slice(k * m, (k + 1) * m) }
    }

    /// The account's index of a trip leaving its first stop at game time `dep` (any day).
    pub fn find(&self, dep: f64) -> Option<usize> {
        let rel = dep.rem_euclid(DAY);
        let j = self.trains.deps.partition_point(|&d| d < rel);
        let mut best: Option<(usize, f64)> = None;
        for c in [j.wrapping_sub(1), j] {
            if let Some(&d) = self.trains.deps.get(c) {
                let e = (d - rel).abs();
                if e < 0.5 && best.map_or(true, |b| e < b.1) {
                    best = Some((c, e));
                }
            }
        }
        best.map(|b| b.0)
    }

    /// T-2236: per stretch and hour of the day (`k * 24 + h`), the mean riders aboard the trains
    /// leaving its first stop in that hour, 0 with none.
    pub fn hour_loads(&self) -> Vec<f32> {
        let (n, m) = (self.n, self.trains.deps.len());
        let s = n.saturating_sub(1);
        let (mut sum, mut trains) = (vec![0.0f64; s * 24], vec![0u32; s * 24]);
        for k in 0..s {
            for i in 0..m {
                let Some(j) = self.trains.order.try_get(k * m + i) else { continue };
                let t = self.leaves(j as usize, k);
                let h = ((t.rem_euclid(DAY) / 3600.0) as usize).min(23);
                sum[k * 24 + h] += self.load.get(j as usize * n + k).copied().unwrap_or(0.0) as f64;
                trains[k * 24 + h] += 1;
            }
        }
        sum.iter().zip(&trains).map(|(&a, &c)| if c > 0 { (a / c as f64) as f32 } else { 0.0 }).collect()
    }
}

/// Alighting share per period and stop: demand's alightings over the riders it has arriving.
/// Where the run is `fed` (riders arrive aboard from the run before), it starts with the riders demand
/// has aboard there; where it `rides_on`, the last stop lets off only its share too, elsewhere everyone.
fn alight_shares(lr: &LineRiders, r: usize, fed: bool, rides_on: bool) -> Vec<f64> {
    let n = lr.n[r];
    let mut out = vec![0.0; PERIODS * n];
    let mut day_in = vec![0.0; n];
    let mut day_off = vec![0.0; n];
    for p in 0..PERIODS {
        let base = lr.slot(p, r, 0);
        let mut on = if fed { lr.aboard[p][r] } else { 0.0 };
        for k in 0..n {
            let a = lr.alight[base + k];
            day_in[k] += on;
            day_off[k] += a;
            out[p * n + k] = if on > 1e-6 { (a / on).clamp(0.0, 1.0) } else { -1.0 };
            on = (on + lr.board[base + k] - a).max(0.0);
        }
    }
    for p in 0..PERIODS {
        for k in 0..n {
            if out[p * n + k] < 0.0 {
                out[p * n + k] = if day_in[k] > 1e-6 { (day_off[k] / day_in[k]).clamp(0.0, 1.0) } else { 0.0 };
            }
        }
        if !rides_on {
            out[p * n + n - 1] = 1.0;
        }
    }
    out
}

/// Per period and stop (`p * n + k`), the km a rider boarding there rides on average (T-818): each
/// stop lets off its share of whoever is aboard, as `simulate` does, so a boarder rides on past
/// stop j with the chance `1 - alpha` of every stop before it.
fn ride_km(alpha: &[f64], seg_m: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; PERIODS * n];
    for p in 0..PERIODS {
        for k in (0..n.saturating_sub(1)).rev() {
            let on = if k + 2 < n { (1.0 - alpha[p * n + k + 1]) * out[p * n + k + 1] } else { 0.0 };
            out[p * n + k] = seg_m[k] / 1000.0 + on;
        }
    }
    out
}

/// `RunAccount::seg_m`: the metres of each of the `n - 1` stretches along the run's `stop_s`, all 0
/// when it has fewer than `n` stops.
fn seg_m(stop_s: &[f64], n: usize) -> Vec<f64> {
    (0..n.saturating_sub(1)).map(|k| if stop_s.len() < n { 0.0 } else { (stop_s[k + 1] - stop_s[k]).max(0.0) }).collect()
}

/// The account's day starts at this hour, when platforms are usually empty.
pub const START_HOUR: f64 = 3.0;

/// T-2236: a stretch is marked crowded where its busiest hour's trains run at this share of the
/// rated load or more on average: past 100% as the hover rounds it.
pub const CROWDED_FROM: f64 = 1.005;

/// T-1255: a platform where trains come full, for the line panel's crowding: its riders wait at
/// least this long (s) on average for a train with room in the period, those turned away counting
/// `WAIT_FOR_ROOM_S` (DECISIONS 2026-10-25).
pub const BUSY_PLATFORM_S: f64 = 60.0;

/// Per run of `ls`: whether it carries riders past its last stop (`rides_on`), and which run feeds its
/// first stop (`feeder`). Only where both runs are live and have their own stop counts `n`.
fn line_carry(ls: &LineSvc, n: [usize; 2]) -> ([bool; 2], [Option<usize>; 2]) {
    let mut rides_on = [false; 2];
    let mut feeder = [None; 2];
    let live = ls.live_runs();
    for p in 0..live {
        let q = ls.after(p);
        if ls.carries_on[p] && q < live && ls.runs[p].stop_s.len() == n[p] && ls.runs[q].stop_s.len() == n[q] {
            rides_on[p] = true;
            feeder[q] = Some(p);
        }
    }
    (rides_on, feeder)
}

/// One line-level pass at per-run `warm`: each run once (collecting riders staying aboard at any
/// carry-on end), then each fed run again with its feeder's riders joining its first stop.
#[allow(clippy::too_many_arguments)]
fn simulate_line_pass(
    net: &Network,
    svc: &Service,
    l: usize,
    lr: &LineRiders,
    peak: &[f64; PERIODS],
    warm: [bool; 2],
    masks: &[RunMasks; 2],
    row: Option<usize>,
    eras: &[Era],
    only: [bool; 2],
) -> [Option<RunAccount>; 2] {
    let (rides_on, feeder) = line_carry(&svc.lines[l], lr.n);
    let mut through: [Vec<(f64, f64)>; 2] = [vec![], vec![]];
    let mut out: [Option<RunAccount>; 2] = [None, None];
    for r in 0..2 {
        if !only[r] {
            continue;
        }
        out[r] = Some(simulate_with(net, svc, l, r, lr, peak, warm[r], feeder[r].is_some(), rides_on[r], masks[r].as_deref(), row, eras, None, &mut through[r]));
    }
    for t in &mut through {
        if !t.is_empty() {
            t.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut sum = 0.0;
            for x in t.iter_mut() {
                sum += x.1;
                x.1 = sum;
            }
        }
    }
    for r in 0..2 {
        if !only[r] {
            continue;
        }
        if let Some(p) = feeder[r] {
            out[r] = Some(simulate_with(net, svc, l, r, lr, peak, warm[r], true, rides_on[r], masks[r].as_deref(), row, eras, Some(&through[p]), &mut vec![]));
        }
    }
    for acc in out.iter_mut().flatten() {
        acc.hour_load = acc.hour_loads();
    }
    out
}

/// Line `l`'s two runs for a day: cold pass (with carry-on), then warm rerun for any run whose
/// final pass left `leftover > 0.5` (propagating warmth to its feeder so a warm pass never takes
/// cold carry times).
#[allow(clippy::too_many_arguments)]
pub fn simulate_line(net: &Network, svc: &Service, l: usize, lr: &LineRiders, peak: &[f64; PERIODS], masks: &[RunMasks; 2], row: Option<usize>, eras: &[Era]) -> [RunAccount; 2] {
    let (_, feeder) = line_carry(&svc.lines[l], lr.n);
    let [a0, a1] = simulate_line_pass(net, svc, l, lr, peak, [false, false], masks, row, eras, [true, true]);
    let mut runs = [a0.unwrap(), a1.unwrap()];
    let mut warm = [runs[0].leftover > 0.5, runs[1].leftover > 0.5];
    if warm[0] || warm[1] {
        for r in 0..2 {
            if let Some(p) = feeder[r] {
                if warm[r] {
                    warm[p] = true;
                }
            }
        }
        let rerun = [warm[0] || feeder[0].is_some_and(|p| warm[p]), warm[1] || feeder[1].is_some_and(|p| warm[p])];
        let [b0, b1] = simulate_line_pass(net, svc, l, lr, peak, warm, masks, row, eras, rerun);
        if let Some(b) = b0 {
            runs[0] = b;
        }
        if let Some(b) = b1 {
            runs[1] = b;
        }
    }
    runs
}

/// One direction of one line for a day of departures from `START_HOUR`, from empty platforms;
/// with `warm`, from a day earlier, keeping the second day. `leftover` says whether anyone was
/// still waiting when the day ended (then the warm run is the right one).
#[allow(clippy::too_many_arguments)]
pub fn simulate(net: &Network, svc: &Service, l: usize, r: usize, lr: &LineRiders, peak: &[f64; PERIODS], warm: bool) -> RunAccount {
    let masks = [0, 1].map(|k| line_masks(net, svc, l, k));
    let mut runs = simulate_line_pass(net, svc, l, lr, peak, [warm; 2], &masks, None, svc.eras_of(l), [true, true]);
    runs[r].take().unwrap()
}

/// Per stop of run `r` (in its travel order), when riders arrive by the tolerance (T-842b): by
/// the steady day's departures, as demand prices them; None for a line without a steady pattern.
pub type RunMasks = Option<Vec<Arc<Mask>>>;
pub fn line_masks(net: &Network, svc: &Service, l: usize, r: usize) -> RunMasks {
    let ls = &svc.lines[l];
    let deps = span::stop_deps(ls, &svc.lattice(net, l)?, &svc.moves_of(l), r);
    Some(deps.iter().map(|d| Arc::new(span::stop_mask(d))).collect())
}

/// Riders arrived at a platform by a time.
struct Cum<'a>(&'a dyn Fn(f64) -> f64);
impl Cum<'_> {
    fn cum(&self, t: f64) -> f64 {
        (self.0)(t)
    }
}

/// Single pass of one run, with each stop's arrival mask (`line_masks`), the trains of kind of day
/// `row` when given (`Service::run_deps_as`), else the line's calendar's, over `eras`, with
/// `carry_in` (time, riders so far, in time order) joining the first stop's queue, and where
/// `rides_on` the riders staying aboard at the last stop pushed to `carry_out`. With no `carry_in` yet,
/// a `fed` run takes the riders demand has aboard there (`LineRiders::aboard`) for it, coming as its own do:
/// from nobody, two passes would still miss those who stay aboard a whole lap.
#[allow(clippy::too_many_arguments)]
pub fn simulate_with(net: &Network, svc: &Service, l: usize, r: usize, lr: &LineRiders, peak: &[f64; PERIODS], warm: bool, fed: bool, rides_on: bool, masks: Option<&[Arc<Mask>]>, row: Option<usize>, eras: &[Era], carry_in: Option<&[(f64, f64)]>, carry_out: &mut Vec<(f64, f64)>) -> RunAccount {
    let n = lr.n[r];
    let masks = masks.filter(|m| m.len() == n);
    let ls = &svc.lines[l];
    let cap = ls.crush();
    let t0 = svc.account_start(l, eras, START_HOUR);
    let from = if warm { t0 - DAY } else { t0 };
    let (earlier, later) = svc.move_reach(l, eras, false);
    let mut trips: Vec<Trip> = vec![];
    svc.run_deps_over(net, l, r, from - later, t0 + DAY + earlier, row, eras, &mut trips);
    // T-680: a change from a pattern with no trains is when the line's trains started; nobody
    // waited for them before it
    let open = eras.iter().rev().find(|e| e.lat.tph.iter().all(|&t| t <= 0.0)).map(|e| e.until).filter(|&u| u > t0);
    let open = open.map_or(f64::NEG_INFINITY, |u| u + ls.shift);
    // T-309: from here on, times are the line's local time (its periods, hours and days)
    let t0 = t0 + ls.shift;
    let from = from + ls.shift;
    for t in &mut trips {
        t.draw += ls.shift;
    }
    trips.retain(|t| t.draw >= from && t.draw < t0 + DAY);
    trips.sort_by(|a, b| a.draw.total_cmp(&b.draw));
    let m = trips.len();
    // T-3346 stage 2: each trip's own timetable
    let stop_dep = |t: &Trip| &ls.prof_of(r, t.level as usize, t.var).dep;
    let stand_in = fed && carry_in.is_none();
    let carry_in = carry_in.unwrap_or(&[]);
    let arrivals: Vec<Arrivals> = (0..n)
        .map(|k| {
            let per = std::array::from_fn(|p| {
                let i = lr.slot(p, r, k);
                let own = lr.board[i].max(lr.come.get(i).copied().unwrap_or(0.0));
                if stand_in && k == 0 { own + lr.aboard[p][r] } else { own }
            });
            match masks {
                Some(m) => Arrivals::with_shared(per, peak, m[k].clone()),
                None => Arrivals::new(per, peak),
            }
        })
        .collect();
    let alpha = alight_shares(lr, r, fed, rides_on);
    let seg_m = seg_m(&ls.runs[r].stop_s, n);
    let ride_km = ride_km(&alpha, &seg_m, n);
    let time = |i: usize, k: usize| trips[i].draw + stop_dep(&trips[i]).get(k).copied().unwrap_or(0.0);
    // the last day's trips are the account, by time of day
    let kept = |i: usize| trips[i].draw >= t0;
    let mut keep: Vec<usize> = (0..m).filter(|&i| kept(i)).collect();
    keep.sort_by(|&a, &b| trips[a].draw.rem_euclid(DAY).total_cmp(&trips[b].draw.rem_euclid(DAY)));
    let mut slot = vec![u32::MAX; m];
    for (j, &i) in keep.iter().enumerate() {
        slot[i] = j as u32;
    }
    let mk = keep.len();
    let mut trains = RunTrains {
        deps: keep.iter().map(|&i| trips[i].draw.rem_euclid(DAY)).collect(),
        levels: keep.iter().map(|&i| trips[i].level).collect(),
        vars: keep.iter().map(|&i| trips[i].var).collect(),
        stop_dep: std::array::from_fn(|lev| (0..=ls.runs[r].vars[lev].len()).map(|v| ls.prof_of(r, lev, v as u8).dep.clone()).collect()),
        order: TripOrder::zeros(mk * n, mk),
        dep0: keep.iter().map(|&i| trips[i].draw).collect(),
    };
    let mut acc = RunAccount {
        n,
        trains: Arc::default(),
        load: vec![0.0; mk * n],
        queues: Queues::default(),
        left_h: vec![0.0; n * 24],
        wait_h: vec![0.0; n * 24],
        arrivals: vec![],
        arrived: 0.0,
        boarded: 0.0,
        alighted: 0.0,
        gave_up: 0.0,
        leftover: 0.0,
        open,
        stop_open: vec![f64::NEG_INFINITY; n],
        ride_km,
        seg_m,
        hour_load: vec![],
    };
    let (mut q_kept, mut gone_kept, mut left_kept) = (vec![0.0f32; mk * n], vec![0.0f32; mk * n], vec![0.0f32; mk * n]);
    let mut carry = vec![0.0f64; m];
    let mut order: Vec<usize> = (0..m).collect();
    let mut hist: Vec<(f64, f64)> = Vec::with_capacity(m);
    for k in 0..n {
        order.sort_by(|&a, &b| time(a, k).total_cmp(&time(b, k)));
        // T-848: trains enter at the ends, so a stop along a long line sees its first an hour or
        // more after the opening; its riders come for that train as they would on any day
        let open = match order.get(order.partition_point(|&i| time(i, k) < open)) {
            Some(&i) if open.is_finite() => (time(i, k) - trips[i].hw).max(open),
            _ => open,
        };
        acc.stop_open[k] = open;
        let arrs = &arrivals[k];
        let brought = |t: f64| carry_in[..carry_in.partition_point(|x| x.0 <= t)].last().map_or(0.0, |x| x.1);
        // without the warm-up day, those brought after the day's end come at its start, as `arrs` goes round the day:
        // only differences over one day are read, where each group counts once
        let carried = |t: f64| if k > 0 { 0.0 } else if warm { brought(t) } else { brought(t) + brought(t + DAY) };
        let arr = Cum(&|t| arrs.cum(t) + carried(t));
        let most = ls.waiting_cap(net, r, k);
        let mut q = 0.0f64;
        let mut c_prev = f64::NAN;
        let mut t_prev = f64::NEG_INFINITY;
        hist.clear();
        // Without the warm-up day the first train takes whoever arrived since the day's last
        // train, a day before (the platform empty then: `leftover` checks it).
        if !warm && m > 0 {
            t_prev = time(order[m - 1], k) - DAY;
            c_prev = arr.cum(t_prev);
            hist.push((t_prev, c_prev));
        }
        let mut head = 0usize;
        // riders turned away by a full platform so far: `hist` and `c_prev` count only those who
        // joined the queue, so it stays one run of arrivals, oldest first
        let mut turned = 0.0f64;
        for &i in &order {
            let t = time(i, k);
            if open > t_prev && open <= t {
                q = 0.0;
                c_prev = arr.cum(open) - turned;
                hist.clear();
                hist.push((open, c_prev));
                head = 0;
            }
            let mut c_now = arr.cum(t) - turned;
            let a = if c_prev.is_nan() { 0.0 } else { (c_now - c_prev).max(0.0) };
            let p = period_at(t);
            let on = carry[i];
            let off = on * alpha[p * n + k];
            let on = on - off;
            let room = (cap - on).max(0.0);
            // T-1067: whoever was waiting when a train left more than GIVE_UP_S ago has been left
            // behind that long, and went (a second's slack: a train exactly GIVE_UP_S on is still
            // taken); then the platform holds whoever this train and the trains due in the next
            // WAIT_FOR_ROOM_S take, each with this one's room (T-1255), at most what the stop holds: the
            // latest arrivals are turned away
            let cut = hist.partition_point(|x| x.0 < t - GIVE_UP_S - 1.0);
            let gave = if cut > 0 { (hist[cut - 1].1 - (c_now - q - a)).clamp(0.0, q) } else { 0.0 };
            let gap = if t_prev.is_finite() { t - t_prev } else { trips[i].hw };
            let hold = (room * (1.0 + (WAIT_FOR_ROOM_S / gap.max(1.0) + 1e-9).floor())).min(most);
            let over = (q - gave + a - hold).clamp(0.0, a);
            turned += over;
            c_now -= over;
            let q_before = q - gave + a - over;
            // head of the queue: the first rider not yet on a train, and when they arrived
            let first_rider = c_now - q_before;
            while head + 1 < hist.len() && hist[head + 1].1 <= first_rider {
                head += 1;
            }
            let since = match hist.get(head) {
                Some(&(t0, c0)) => {
                    let (t1, c1) = hist.get(head + 1).copied().unwrap_or((t, c_now));
                    if c1 > c0 && first_rider >= c0 { t0 + (first_rider - c0).min(c1 - c0) / (c1 - c0) * (t1 - t0) } else { t0 }
                }
                None => t,
            };
            let b = q_before.min(room);
            let load = on + b;
            let q_after = q_before - b;
            carry[i] = if k + 1 < n { load } else { 0.0 };
            if rides_on && k + 1 == n && load > 0.0 {
                carry_out.push((t, load));
            }
            if kept(i) {
                let j = slot[i] as usize;
                acc.load[j * n + k] = if k + 1 < n { load as f32 } else { 0.0 };
                q_kept[j * n + k] = q_after as f32;
                gone_kept[j * n + k] = (gave + over) as f32;
                // the riders who joined the queue since the last train and did not get on this one (those waiting
                // before them board first, so the queue left is the latest to join): this is the first train to
                // leave them behind, so each rider left behind is counted once, however many trains they miss
                let left = (a - over).min(q_after).max(0.0);
                left_kept[j * n + k] = left as f32;
                let h = ((t.rem_euclid(DAY) / 3600.0).floor() as usize).min(23);
                acc.left_h[k * 24 + h] += left as f32;
                if b > 0.0 || q_before > 0.0 {
                    let w = (t - since).max(0.0) as f32;
                    if w > acc.wait_h[k * 24 + h] {
                        acc.wait_h[k * 24 + h] = w;
                    }
                }
                acc.arrived += a;
                acc.boarded += b;
                acc.gave_up += gave + over;
                acc.alighted += off + if k + 1 < n { 0.0 } else { load };
            }
            hist.push((t, c_now));
            c_prev = c_now;
            t_prev = t;
            q = q_after;
        }
        acc.leftover = acc.leftover.max(q);
        // this stop's departures in a day, by time of day
        let mut day: Vec<(f64, u32)> = order.iter().filter(|&&i| kept(i)).map(|&i| (time(i, k).rem_euclid(DAY), slot[i])).collect();
        day.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (j, (_, s)) in day.into_iter().enumerate() {
            trains.order.set(k * mk + j, s);
        }
    }
    acc.arrivals = arrivals;
    acc.queues = Queues::new(&q_kept, &gone_kept, &left_kept);
    acc.trains = Arc::new(trains);
    acc
}

mod day;
mod hour;
mod typical;
#[cfg(test)]
mod tests;

use super::*;
use std::rc::Rc;

/// Trains off its fleet a settle stops at: a line within it is settled.
pub(super) const SETTLED: f64 = 0.0001;

// A paired loop splits its trains evenly between directions.
fn paired_count(n: u32) -> u32 {
    n + n % 2
}

/// Most rounds of one settle.
pub(super) const SETTLE_ROUNDS: usize = 80;
/// T-3482: trains an hour a round may move a line with no trains before the edit by before its share of
/// full track counts as found.
const EDITED_SETTLED_TPH: f32 = 0.01;

/// T-7517: what each line ran just before an edit, which is its place on full track: `Capacity::fill` gives each line
/// that first, then each line whose stops or route the edit changed what it ran, and only the room left to what a line
/// wants past it. Nothing about it is saved: the saved rates are it.
pub(super) struct FirstCome {
    /// trains an hour per slot, 0 for a line that ran nothing or whose stops or route the edit changed
    rates: Vec<[f32; SLOTS]>,
    /// the other kind of day's (`swap_days`), as `placed_rest` is `placed`'s
    rest: Vec<[f32; SLOTS]>,
    /// the lines the edit set, sorted: with those it cut, the ones set to what they run (`snap_once`)
    set: Vec<u32>,
    /// what every line got in the first settle of a kind of day, which is its place from then on: a line set to whole
    /// trains asks for a little more than it got, and that comes from no other line. None in that settle, in which a
    /// line with no trains before finds its share. The timing settles both kinds of day again, from these.
    placed: Option<Vec<[f32; SLOTS]>>,
    placed_rest: Option<Vec<[f32; SLOTS]>>,
    /// the lines whose stops or route the edit changed, sorted, with what they ran on this kind of day and on the other
    moved: Vec<(u32, [[f32; SLOTS]; 2])>,
    asked: Asked,
}

/// The rows the player gave another number in this edit (`TrackWorld::take_asked`): a cut there is the answer to what
/// they asked, so it is not remembered.
#[derive(Clone, Copy, Default)]
pub(super) struct AskedRows {
    week: [bool; 5],
    rest: [bool; 5],
    share: bool,
}
pub(super) type Asked = std::collections::BTreeMap<u32, AskedRows>;

impl FirstCome {
    /// `routed`: the lines whose stops or route the edit changed, sorted (`Touch::route_lines`).
    pub(super) fn new(snap: &RunSnap, routed: &[u32], mut set: Vec<u32>, asked: Asked) -> FirstCome {
        set.sort_unstable();
        set.dedup();
        let was = snap.tables.schedule();
        let ran = |l: usize| snap.line_ok.get(l) == Some(&true) && snap.lines.get(l).is_some_and(|s| s.ok && s.running);
        let rates = |l: usize, row: usize| -> [f32; SLOTS] { std::array::from_fn(|s| was.line_tph_on(l, row, s)) };
        let on = |row: usize| (0..snap.line_ok.len()).map(|l| {
            if ran(l) && routed.binary_search(&(l as u32)).is_err() { rates(l, row) } else { [0.0; SLOTS] }
        }).collect();
        let moved = routed.iter().filter(|&&l| ran(l as usize)).map(|&l| (l, [WEEKDAYS, WEEKEND].map(|row| rates(l as usize, row)))).collect();
        FirstCome { rates: on(WEEKDAYS), rest: on(WEEKEND), set, placed: None, placed_rest: None, moved, asked }
    }

    /// A load's: every line's place is its saved rates, and every line is set to what it runs.
    pub(super) fn saved(net: &Network) -> FirstCome {
        let on = |row: usize| (0..net.line_count()).map(|l| std::array::from_fn(|s| net.line_tph_on(l, row, s))).collect();
        FirstCome { rates: on(WEEKDAYS), rest: on(WEEKEND), set: (0..net.line_count() as u32).collect(), placed: None, placed_rest: None, moved: vec![], asked: Asked::new() }
    }

    fn base(&self, l: u32, lev: usize) -> f32 {
        self.rates.get(l as usize).map_or(0.0, |r| r[lev])
    }

    /// What line `l` ran, where the edit changed its stops or route; 0 for any other.
    fn before(&self, l: u32, lev: usize) -> f32 {
        self.moved.binary_search_by_key(&l, |m| m.0).map_or(0.0, |i| self.moved[i].1[0][lev])
    }

    /// `Capacity::fill`'s `next` for `ids`: in the first settle only, after which what a line got is its place.
    fn next(&self, ids: &[u32], lev: usize) -> Vec<f64> {
        if self.placed.is_some() || self.moved.is_empty() { return vec![]; }
        ids.iter().map(|&id| self.before(id, lev) as f64).collect()
    }

    /// The rate line `l` has first call on.
    fn place(&self, l: u32, lev: usize) -> f32 {
        self.placed.as_ref().map_or_else(|| self.base(l, lev), |p| p[l as usize][lev])
    }

    /// The first settle of this kind of day is done, at `rates`.
    fn place_at(&mut self, rates: &[[f32; SLOTS]]) {
        self.placed.get_or_insert_with(|| rates.to_vec());
    }

    /// Turns to the other kind of day: its rates, and its places if it has settled.
    fn swap_days(&mut self) {
        std::mem::swap(&mut self.rates, &mut self.rest);
        std::mem::swap(&mut self.placed, &mut self.placed_rest);
        for m in &mut self.moved { m.1.swap(0, 1); }
    }
}

thread_local! {
    /// T-3655: the settle rounds run on this thread (each a service update), for tests and probes
    /// to count an edit's cost in rounds.
    pub static SETTLE_UPDATES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
/// T-3233, T-4194: the longest repeat a settle looks for, in rounds. Each sharing group of lines
/// circles with a period of its own (2-5 in the Tokyo save), so the longer the look back the sooner
/// a circling network is caught; 80 is the cap, so any repeat that can still end the settle early
/// is seen. Each round compares against this many saved states, which costs far less than a round.
pub(super) const CYCLE_MAX: usize = SETTLE_ROUNDS;

/// T-4194: the rounds back (1..=seen.len()) the state `now` last occurred, the nearest first.
pub(super) fn repeat_period<S: PartialEq>(seen: &std::collections::VecDeque<S>, now: &S) -> Option<usize> {
    (1..=seen.len()).find(|&p| &seen[seen.len() - p] == now)
}
/// Within this many trains of its fleet, a line whose shortfall keeps turning is settled (T-1283).
pub(super) const SWING_NEAR: f64 = 0.05;
/// T-4194: the same for a line on headways, in the settle's rounds.
const SETTLE_SWING_NEAR: f64 = 0.25;
/// Turns that do not shrink the shortfall by half before it counts as circling (T-1283), and turns
/// to one side at `SWING_SAME` of the first of them before a wider circle does (T-4239).
const SWING_TURNS: u8 = 3;
/// T-4239: a wider circle is settled within this share of the line's trains. A passing-track wait
/// or a following loss (`overtake`) steps as the rates pass a threshold, so a round trip jumps by a
/// share of itself (0.4-3% on Tokyo's trunks) and its fleet turns that share of its trains about
/// its fit (0.2 of 14), past `SWING_NEAR`.
pub(super) const SWING_SHARE: f64 = 0.03;
/// T-4239: a turn to a side counts toward a wider circle when its shortfall is at least this share
/// of the first turn there since the count began; a smaller one begins it again. A circle comes
/// back to each side at the size it left. A swing that converges shrinks, and fails this within a
/// turn or two unless it shrinks by under a tenth a turn there, too slowly to settle before the cap.
/// Halving alone (T-1283) also counts a slow overshoot, which is harmless only within `SWING_NEAR`.
const SWING_SAME: f64 = 0.8;
/// T-4239: a line on headways is held this many trains under its need at most: `snap_once` drops
/// the whole trains a line has to spare.
const SWING_SPARE_MAX: f64 = 1.0;

/// T-1283, T-4239: what a settle keeps of one line's shortfall at one level from round to round,
/// for its two catches of a line no rate fits.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Swing {
    /// the sign the shortfall last had (0 before it had one)
    sign: i8,
    /// T-1283: the turns within its bound that did not shrink by half, and the size at the last
    near_turns: u8,
    near_size: f64,
    /// T-4239: the size at the last turn, either side
    last: f64,
    /// T-4239, per side (fleet short, trains to spare): the size at the first turn of the count
    /// there, and the turns there since at `SWING_SAME` of it or more, that one included
    first: [f64; 2],
    turns: [u8; 2],
    /// T-4239: held by the wider catch, and freed once a settle by a line sharing its track
    /// (`hold_circles`)
    pub(super) held: bool,
    freed: bool,
}

impl Swing {
    fn bounds(runs: f64, auto: bool) -> (f64, f64) {
        let wide = SWING_SHARE * runs;
        if auto { (SETTLE_SWING_NEAR, wide.min(SWING_SPARE_MAX)) } else { (SWING_NEAR, wide) }
    }

    /// The round's shortfall `short`, with T-1283's bound `near` and T-4239's `wide` (trains).
    /// The side (0 fleet short, 1 trains to spare) a turn came back to for the `SWING_TURNS`th
    /// time at the size it left, where the wider catch may hold the line.
    pub(super) fn turn(&mut self, short: f64, near: f64, wide: f64) -> Option<usize> {
        let sign = if short >= SETTLED { 1 } else if short <= -SETTLED { -1 } else { 0 };
        let turned = sign != 0 && self.sign != 0 && sign != self.sign;
        let size = short.abs();
        if size >= near {
            (self.near_turns, self.near_size) = (0, 0.0);
        } else if turned {
            // counted only up to the test below, so a repeat is seen (T-3233)
            if size >= 0.5 * self.near_size { self.near_turns = (self.near_turns + 1).min(SWING_TURNS); }
            self.near_size = size;
        }
        if sign != 0 { self.sign = sign; }
        if size >= wide {
            (self.last, self.first, self.turns, self.held) = (0.0, [0.0; 2], [0; 2], false);
            return None;
        }
        if !turned { return None; }
        let side = (sign > 0) as usize;
        let mut back = None;
        // a swing within `near` on both sides is T-1283's
        if size.max(self.last) >= near {
            if self.first[side] > 0.0 && size >= SWING_SAME * self.first[side] {
                self.turns[side] = (self.turns[side] + 1).min(SWING_TURNS);
            } else {
                (self.first[side], self.turns[side]) = (size, 1);
            }
            if self.turns[side] >= SWING_TURNS { back = Some(side); }
        }
        self.last = size;
        back
    }
}

/// T-4239: of the lines whose wider circles came back this round (`back`: index, level, share of
/// its trains), the widest first (then by index), each is held where none of the lines sharing
/// track with it (`mates`, sorted) was held this round: two lines circling each other are held
/// one at a time, as the second's circle may have been the first's doing. For the same reason a
/// hold frees the lines sharing its track held before it, each once a settle, so holds end.
pub(super) fn hold_circles(swings: &mut [[Swing; SLOTS]], mut back: Vec<(usize, usize, f64)>, mates: impl Fn(usize) -> Vec<usize>) {
    back.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
    let mut now: Vec<(usize, usize)> = vec![];
    for (j, lev, _) in back {
        let m = mates(j);
        if now.iter().any(|&(k, l)| l == lev && m.binary_search(&k).is_ok()) {
            continue;
        }
        swings[j][lev].held = true;
        now.push((j, lev));
        for &k in &m {
            let s = &mut swings[k][lev];
            if s.held && !s.freed {
                (s.held, s.freed) = (false, true);
            }
        }
    }
}

/// Most rounds of "count from round trip, settle" a headway line's counts get per edit (T-625).
const AUTO_ROUNDS: usize = 5;
/// How far over the chosen headway the real one may run: a line's round trip moves a little with
/// its own train count, and a train more for a few seconds would be noise (T-625).
pub(crate) const AUTO_SLACK: f64 = 1.005;

/// The most vehicles a line runs at a level; the app reads the same file.
const MAX_VEHICLES: u32 = include!("../../../../app/src/game/maxVehicles.json");

/// The trains a line needs to keep a headway over its round trip, `each` ways round it (2 on a loop
/// run both ways), with no track-limit clamp and a chosen slack over `headway_s` (T-5039: `1.0`
/// where a headway line is timed with another at passing stations, so neither stretches and drifts
/// off the other). A headway under what `MAX_VEHICLES` give, as one kept while the line grew, runs
/// as that one (`headwayFloor` in the app's game/world.ts).
pub fn fleet_for(round_trip_s: f64, each: u32, headway_s: u32, slack: f64) -> u32 {
    fleet_estimate(round_trip_s, each, headway_s, slack).unwrap_or(0)
}

/// A stopped line has no trip to size its fleet on. Only a zero headway asks for no trains.
pub(crate) fn fleet_estimate(round_trip_s: f64, each: u32, headway_s: u32, slack: f64) -> Option<u32> {
    if headway_s == 0 { return Some(0); }
    if !(round_trip_s > 0.0) { return None; }
    let h = headway_s.max((round_trip_s / MAX_VEHICLES as f64).ceil() as u32);
    let t = round_trip_s / each as f64;
    Some(each * (t / (h as f64 * slack) - 1e-6).ceil().max(0.0) as u32)
}

/// The fewest whole trains that keep a headway of `headway_s` over a round trip of `trip_s`
/// (T-625); a headway of 0 is no service.
pub fn auto_trains(trip_s: f64, headway_s: u32) -> u32 {
    fleet_for(trip_s, 1, headway_s, AUTO_SLACK)
}

/// The longest headway a row can be set to, seconds (`HEADWAY_MAX_S` in the app's game/world.ts): a row that ran no
/// trains gets its first only where the track has room for one that often.
const HEADWAY_MAX_S: f64 = 14400.0;

/// Whether trains every `run_s` seconds are service. A row that `ran` keeps what it runs, however slow.
fn serves(run_s: f64, ran: bool) -> bool {
    run_s <= if ran { f64::MAX } else { HEADWAY_MAX_S }
}

/// The whole trains, `each` ways round a loop at a time, of which `fit` run at once, every `run_s` seconds: the last may
/// wait at the ends for part of its round trip. A train that would run less than full track's tolerance is not one: a
/// line of one train fewer already counts as filling the track.
fn whole_trains(fit: f64, each: u32, run_s: f64, ran: bool) -> u32 {
    if !serves(run_s, ran) { return 0; }
    each * (fit * FULL_RHO / each as f64 - 1e-6).ceil().max(ran as u32 as f64) as u32
}

/// The headway box's value for trains every `run_s` seconds: rounded up as `headwayFromMinutes` rounds in the app's
/// game/world.ts, to 5 s, or 1 s under a minute; 0 where that is no service (`serves`).
pub(crate) fn shown_headway(run_s: f64, ran: bool) -> u32 {
    if !serves(run_s, ran) { return 0; }
    let step = if run_s < 60.0 { 1.0 } else { 5.0 };
    // (a rate a cut rounded down is a hair under the headway it came from)
    ((run_s * FULL_RHO / step).ceil() * step) as u32
}

impl TrackWorld {
    /// `services_end` up to the timing: the settle and the departures placed. T-4442: it sets rates, so a click owed
    /// together after it begins the train work again with them put back (`put_back_run`). Whether it came to its end: called
    /// off, the rates are half settled and nothing is placed.
    pub(super) fn services_settle(&mut self, b: &mut Begun, t: &super::net::Touch, snap: &RunSnap, edit: &EditAhead) -> bool {
        #[cfg(test)]
        let mut t_step = crate::track::scans::start();
        let Begun { lines, changed, has_settle, restored, svc, scope, was_sharing, asked, .. } = b;
        let (lines, changed) = (&*lines, &*changed);
        self.settle_scope = Some(scope.clone());
        // (an undo or redo puts back rates already settled; a nudge settles only in the timing)
        let settles = restored.is_none() && (*has_settle || !t.weekend.is_empty() || !edit.nudged.is_empty() || !self.end_k_owed.is_empty());
        self.first = settles.then(|| {
            // (T-7928: a line whose type or boat now stands another time, as its stops becoming tram stops makes it, takes
            // its place on full track again, as a rerouted one does)
            let timed = |l: &u32| match (snap.lines.get(*l as usize), self.svc.lines.get(*l as usize)) {
                (Some(was), Some(now)) => was.ok && now.ok && (was.stand != now.stand
                    || was.runs.iter().zip(&now.runs).any(|(a, b)| a.stand_words().ne(b.stand_words()))),
                _ => false,
            };
            let mut routed: Vec<u32> = t.route_lines.iter().copied().chain(lines.iter().copied().filter(timed)).collect();
            routed.sort_unstable();
            routed.dedup();
            FirstCome::new(snap, &routed, changed.iter().chain(&t.weekend).copied().collect(), std::mem::take(asked))
        });
        if *has_settle {
            // T-752: a switch between counts and headways never buys or sells a train
            self.switching = edit.switch;
            let counts = match &restored {
                // T-3646: put back as settled, so not settled again: a settle from there is no
                // no-op where a line is kept off its fleet by having been left out of a scope (a
                // switch to headways keeps its counts, T-752, until a settle steps it)
                Some((_, l)) => {
                    // as a settle leaves them (a rebuilt service starts from the counts set)
                    self.run_counts_all_week(&self.scope().lines);
                    self.sync_daily_rates();
                    self.svc.note_changed(l);
                    l.clone()
                }
                None => self.settle_train_counts(false),
            };
            self.switching = None;
            if self.net.hover.paused() {
                self.settle_scope = None;
                return false;
            }
            for id in counts {
                // T-1805: what the settle moved on other lines counts for demand once it shows
                // there: a train more or less, a rate or a stop-to-stop time past demand's tolerance
                if self.demand_moved(id, snap) {
                    svc.demand.push(id);
                }
                svc.recomputed.push(id);
            }
            svc.demand.sort_unstable(); svc.demand.dedup();
            svc.recomputed.sort_unstable(); svc.recomputed.dedup();
            #[cfg(test)]
            crate::track::scans::lap(&mut t_step, "tw.settle");
        } else if !t.weekend.is_empty() {
            // T-3521: an edit of weekends alone settles only them, the weekdays left to the bit
            svc.recomputed.extend(self.settle_weekend_with(false, &t.weekend));
            svc.recomputed.sort_unstable(); svc.recomputed.dedup();
            #[cfg(test)]
            crate::track::scans::lap(&mut t_step, "tw.settle");
        }
        if let Some((set, _)) = &restored {
            // History omits unchanged lines, so placing them again would lose their original slots.
            self.put_phases(set);
        } else {
            let mut direct = lines.clone();
            direct.extend_from_slice(&t.schedules);
            direct.sort_unstable();
            direct.dedup();
            // (a line the edit took off its track shares none with its old neighbours after it)
            let mut beside = spacing::beside(&self.net, &self.svc, &direct);
            beside.extend(was_sharing.iter().copied().filter(|&l| spacing::takes_track(&self.svc, l)));
            self.place_departures(&direct, &beside);
            #[cfg(test)]
            crate::track::scans::lap(&mut t_step, "tw.place_week");
            beside.extend(spacing::beside(&self.net, &self.svc, &t.weekend));
            direct.extend_from_slice(&t.weekend);
            direct.sort_unstable();
            direct.dedup();
            self.place_weekend(&direct, &edit.nudged, &beside);
            #[cfg(test)]
            crate::track::scans::lap(&mut t_step, "tw.place_weekend");
        }
        self.settle_scope = None;
        true
    }

    fn drawn_trip(&self, l: usize) -> [f64; SLOTS] {
        self.svc_week.as_deref().unwrap_or(&self.svc).lines[l].round_trip
    }

    /// `full`: every line of an unsettled level is stepped, as a load without saved rates needs;
    /// otherwise (an edit) only the lines off their fleet are (T-1787).
    pub(super) fn settle_train_counts(&mut self, full: bool) -> Vec<u32> {
        #[cfg(test)]
        let mut t = crate::track::scans::start();
        let mut affected = self.sync_daily_rates();
        if !affected.is_empty() {
            self.svc.update_scoped(&self.net, &[], &affected, true, Some((&[], &[], &[])));
            // refresh ls.trains after update_scoped recomputed profiles
            self.sync_daily_rates();
        }
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "stc.sync");
        affected.extend(self.settle_weekdays(full));
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "stc.weekdays");
        affected.extend(self.settle_weekend(full));
        self.sync_daily_rates();
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "stc.weekend");
        affected.sort_unstable();
        affected.dedup();
        affected
    }

    /// T-1863: `seeds` and every line that shares a capacity resource with one of them, or with such a
    /// line in turn.
    pub(super) fn sharing_closure(&self, seeds: &[u32]) -> Rc<Scope> {
        let mut on = vec![false; self.net.line_count()];
        let mut new = |l: u32| on.get_mut(l as usize).is_some_and(|x| !std::mem::replace(x, true));
        let cap = &self.svc.cap;
        let mut lines: Vec<u32> = vec![];
        let mut last: Vec<u32> = seeds.iter().copied().filter(|&l| new(l)).collect();
        while !last.is_empty() {
            let near = cap.resources_of_lines(last.iter().copied(), false);
            lines.append(&mut last);
            last = near.into_iter().flat_map(|r| cap.users_of(r as usize)).map(|u| u.line).filter(|&l| new(l)).collect();
        }
        lines.sort_unstable();
        #[cfg(test)]
        assert!((0..cap.res.len()).all(|r| cap.users_of(r).windows(2).all(|u| on[u[0].line as usize] == on[u[1].line as usize])), "a line outside the closure shares a resource with one inside");
        Rc::new(Scope { lines, on })
    }

    /// T-7313: the lines this settle works on, `settle_scope` or every line. Every loop of a settle walks this list.
    pub(super) fn scope(&self) -> Rc<Scope> {
        let scope = self.settle_scope.clone().unwrap_or_else(|| {
            let n = self.net.line_count();
            Rc::new(Scope { lines: (0..n as u32).collect(), on: vec![true; n] })
        });
        #[cfg(test)]
        crate::track::scans::count("settle.lines", scope.lines.len());
        scope
    }

    /// The lines `settle_counts`, `auto_counts` and `snap_once` work on: running with trains set, not daily.
    pub(crate) fn settled_line(&self, l: usize) -> bool {
        self.net.line_ok(l as u32) && self.net.line_trains[l].is_some() && self.net.daily_of(l).is_none() && self.svc.lines.get(l).is_some_and(|s| s.ok)
    }

    /// The one writer of a settled line's service trains: its counts, noting each of `lines` it moves. A line that isn't
    /// settled keeps what its build or its departures (`sync_daily_rates`) gave it.
    pub(super) fn trains_from_counts(&mut self, lines: &[u32]) {
        let off = |l: usize| self.settled_line(l) && self.svc.lines[l].trains != self.net.slot_trains(l);
        let moved: Vec<u32> = lines.iter().copied().filter(|&l| off(l as usize)).collect();
        // (on weekends a loop's own counts are swapped in as set, and only the settle makes them even)
        #[cfg(test)]
        assert!(self.svc_week.is_some() || (0..self.net.line_count()).all(|l| !off(l) || lines.binary_search(&(l as u32)).is_ok()), "a line outside the settle's scope runs other trains than its counts");
        for &l in &moved {
            self.svc.lines.make_mut(l as usize).trains = self.net.slot_trains(l as usize);
        }
        self.svc.note_changed(&moved);
    }

    /// Each line of `lines` in the service at hand runs the counts set, a two-way loop's made even, as a settle leaves them.
    fn run_counts(&mut self, lines: &[u32]) {
        self.even_loops(lines);
        self.trains_from_counts(lines);
    }

    /// `run_counts` on the weekdays, and on the weekend where it has a service of its own.
    fn run_counts_all_week(&mut self, lines: &[u32]) {
        self.run_counts(lines);
        let Some(mut service) = self.svc_rest.take() else { return };
        let own = self.weekend_own_of(lines.iter().copied());
        std::mem::swap(&mut self.svc, &mut service);
        self.svc_week = Some(service);
        let week = self.swap_in_weekend(&own);
        self.run_counts(lines);
        self.put_back_weekdays(week);
        let mut service = self.svc_week.take().unwrap();
        std::mem::swap(&mut self.svc, &mut service);
        self.svc_rest = Some(service);
    }

    /// The weekdays' settle.
    pub(super) fn settle_weekdays(&mut self, full: bool) -> Vec<u32> {
        let first: Vec<_> = self.scope().lines.iter().map(|&l| (l, self.net.trains_of(l as usize))).collect();
        let auto = first.iter().any(|&(l, _)| self.net.line_auto[l as usize].is_some());
        let mut affected = self.cut_to_capacity();
        if auto {
            // Headways follow round trips, which follow the counts through shared track.
            for round in 0..AUTO_ROUNDS {
                let moved = self.auto_counts(round + 1 == AUTO_ROUNDS);
                let kept = self.net.settle_kept.clone();
                let settled = self.settle_counts(full);
                let still = settled.is_empty() && self.net.settle_kept == kept;
                affected.extend(settled);
                if !moved && (round > 0 || still) || self.net.hover.paused() { break; }
            }
        } else {
            affected.extend(self.settle_counts(full));
        }
        // New lines have found their share of full track before any is set to what it runs.
        if let Some(f) = &mut self.first { f.place_at(&self.net.line_tph); }
        self.snap_to_runs(full, &mut affected);
        affected.extend(first.into_iter().filter_map(|(l, old)| (self.net.trains_of(l as usize) != old).then_some(l)));
        affected.sort_unstable(); affected.dedup(); affected
    }

    /// Whether a resource this full (`Capacity::rho`) is asked for more than it carries, past what a cut's rounding leaves.
    fn over_full(rho: f64) -> bool {
        rho > 2.0 - FULL_RHO
    }

    /// `Capacity::bottlenecks_of` the lines `ids`, one near the most its type runs (`LineSvc::max_tph`) being as full
    /// as track would be.
    fn fullest(&self, ids: &[u32]) -> Vec<[(f64, u32); SLOTS]> {
        let mut worst = self.svc.cap.bottlenecks_of(self.net.line_count(), ids);
        for l in ids.iter().map(|&l| l as usize) {
            for lev in self.net.slots() {
                let full = self.net.line_tph[l][lev] as f64 / self.svc.lines[l].max_tph();
                if full > worst[l][lev].0 { worst[l][lev] = (full, u32::MAX); }
            }
        }
        worst
    }

    /// Line `l`'s track limits `most` (`Capacity::line_limits`) with the most its type runs, which no resource gives.
    pub(crate) fn with_max_tph(&self, l: usize, most: [(f64, u32); SLOTS]) -> [(f64, u32); SLOTS] {
        let max = self.svc.lines.get(l).map_or(f64::INFINITY, |s| s.max_tph());
        most.map(|m| if max < m.0 { (max, u32::MAX) } else { m })
    }

    /// T-7499: no line starts a settle on over-full track, whose queue would lengthen the round trip its trains are
    /// counted from: the rates there are cut to what it carries (`Capacity::fill`). Returns the lines it moved.
    fn cut_to_capacity(&mut self) -> Vec<u32> {
        let ids: Vec<u32> = self.scope().lines.iter().copied().filter(|&l| self.settled_line(l as usize)).collect();
        let worst = self.fullest(&ids);
        let over: [bool; SLOTS] = std::array::from_fn(|lev| ids.iter().any(|&l| Self::over_full(worst[l as usize][lev].0)));
        if !over.contains(&true) { return vec![]; }
        let was = self.rates_of(&ids);
        self.fill_rates(&ids, &over, false);
        let mut moved = self.moved_from(&ids, &was);
        let d = self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[], &[])));
        moved.extend(d.recomputed);
        moved
    }

    pub(crate) fn limit_s(tph: f64) -> f64 {
        if tph > 0.0 { 3600.0 / tph } else { f64::INFINITY }
    }

    pub(crate) fn lone_level(&self, l: usize) -> bool {
        self.net.trains_of(l).map_or(true, |t| ROW_PLACES[self.net.rows(l) - ROWS_MIN].iter().any(|&k| t[k] <= 1))
    }

    /// The most whole trains each row takes on `day` (`WEEKDAYS` or `WEEKEND`); None where nothing limits it.
    pub(crate) fn count_caps(&self, l: usize, day: usize, rows: &[(usize, Vec<usize>)], most: &[(f64, u32); SLOTS], paired: &[(f64, u32); SLOTS]) -> Vec<Option<u32>> {
        let trip = self.drawn_trip(l);
        let each = if self.svc.lines[l].paired() { 2 } else { 1 };
        rows.iter().map(|(_, slots)| slots.iter().filter_map(|&s| {
            let tph = if paired[s].0.is_finite() { paired[s].0 } else { most[s].0 };
            if tph.is_infinite() || trip[s] <= 0.0 { return None; }
            let run_s = Self::limit_s(tph);
            Some(whole_trains(trip[s] / run_s, each, run_s, self.net.line_tph_on(l, day, s) > 0.0).min(MAX_VEHICLES))
        }).min()).collect()
    }

    /// T-625: each headway line's counts, the fewest trains that keep its headway over the round
    /// trip as it stands, with no track-limit clamp. `last`: no further rounds follow, so only counts
    /// that come down are taken (a count that keeps rising round after round is on shared track that
    /// fills up). An inactive line's never come down (`LineSvc::inactive`): off the track it waits for nobody, so it would
    /// seem to need fewer than once it runs again.
    fn auto_counts(&mut self, last: bool) -> bool {
        let lines: Vec<u32> = self.scope().lines.iter().copied().filter(|&l| self.net.auto_of(l as usize).is_some() && self.settled_line(l as usize)).collect();
        let mut moved = false;
        let timed = super::overtake::passing_timed(&self.net, &self.svc.cap, &lines);
        for l in lines.into_iter().map(|l| l as usize) {
            let (Some(auto), Some(old)) = (self.net.auto_of(l), self.net.trains_of(l)) else { continue };
            // T-752: a switch to headways keeps the trains the line has; T-849: a level with none
            // takes its headway's count, or a new line switched straight to headways never runs,
            // and follows its round trip as any headway line's (T-3482)
            let keep = match self.switching { Some((s, empty)) if s == l as u32 => empty.map(|e| !e), _ => [false; 5] };
            let trip = self.drawn_trip(l);
            // a loop's two directions each keep the headway with half its trains (T-798)
            let each = if self.svc.lines[l].paired() { 2 } else { 1 };
            let reserved = self.svc.lines[l].inactive();
            let mut counts = old;
            for (k, slots) in self.net.row_slots(l).into_iter().filter(|(k, _)| !keep[*k]) {
                // T-3542: a row over several slots takes the most any of them needs
                let want = slots.iter().filter_map(|&lev| {
                    let slack = if timed[l][lev] { 1.0 } else { AUTO_SLACK };
                    fleet_estimate(trip[lev], each, auto[k], slack)
                }).max().unwrap_or(old[k]);
                let takes = if want < old[k] { !reserved } else { !last };
                if takes { counts[k] = want; }
            }
            if counts != old {
                self.net.set_trains_of(l, Some(counts));
                moved = true;
            }
        }
        moved
    }

    /// `snap_once` and a settle on what it set, until every line is set to what runs. Returns the lines it changed.
    fn snap_to_runs(&mut self, full: bool, affected: &mut Vec<u32>) -> Vec<u32> {
        let mut snapped = vec![];
        for _ in 0..AUTO_ROUNDS {
            if self.net.hover.paused() { break; }
            let lines = self.snap_once();
            if lines.is_empty() { break; }
            snapped.extend(lines);
            affected.extend(self.settle_counts(full));
        }
        snapped
    }

    /// T-7517: stores what runs. A line the edit set, or a row of one it cut below what it ran, keeps no headway or trains the full track
    /// it uses can't give it: its headway becomes the one it runs, rounded up as the panel rounds, and its trains the
    /// whole trains that takes. Every line in scope outside an edit. A row over several slots takes the fullest, so its
    /// headway is kept all through it. Track exact daily trains alone fill keeps what ran, held out of service (T-752).
    /// An inactive line runs nothing and keeps what it is set to.
    fn snap_once(&mut self) -> Vec<u32> {
        let lines: Vec<u32> = self.scope().lines.iter().copied().filter(|&l| self.settled_line(l as usize) && !self.svc.lines[l as usize].inactive()).collect();
        let worst = self.fullest(&lines);
        let mut changed = vec![];
        for &id in &lines {
            let l = id as usize;
            let (Some(fleet), trip) = (self.net.fleet(l), self.drawn_trip(l)) else { continue };
            // T-752: a switch between counts and headways never buys or sells a train
            let keeps = match self.switching { Some((s, empty)) if s == id => empty.map(|e| !e), _ => [false; 5] };
            let ls = &self.svc.lines[l];
            let each = if ls.paired() { 2 } else { 1 };
            let (mut trains, mut auto) = (fleet.trains, fleet.auto);
            for (k, slots) in self.net.row_slots(l) {
                let (n, h) = (fleet.trains[k], fleet.auto.map_or(0, |a| a[k]));
                if n == 0 && h == 0 { continue; }
                let ran = self.first.as_ref().map_or(true, |f| slots.iter().any(|&s| f.base(id, s) > 0.0 || (self.net.line_tph[l][s] > 0.0 && f.before(id, s) > 0.0)));
                // per slot that can't run what is set: the headway it runs, and the whole trains that takes
                let short: Vec<(f64, u32, bool)> = slots.iter().filter(|&&s| !Self::over_full(worst[l][s].0)).filter_map(|&s| {
                    let tph = self.net.place_tph(l, s, k, self.net.line_tph[l][s], trip[s]) as f64;
                    let runs = if self.net.mixed(l, s).is_some() { self.net.running_borrowed(l, s, k, trip[s], &fleet) } else { self.net.running_trains(l, s, trip[s]) };
                    let fit = ls.busy_trains(&self.net, l, s, trip[s], tph);
                    (runs - fit > 1e-4 && !(ran && tph <= 0.0)).then(|| {
                        let run_s = Self::limit_s(tph);
                        (run_s, whole_trains(fit, each, run_s, ran), self.on_full_track(&worst, id, s))
                    })
                }).collect();
                let mine = self.first.as_ref().map_or(true, |f| f.set.binary_search(&id).is_ok() || slots.iter().any(|&s| self.net.line_tph[l][s] < f.base(id, s)));
                let on_full = mine && short.iter().any(|x| x.2);
                if h == 0 {
                    if on_full && !keeps[k] { trains[k] = short.iter().filter(|x| x.2).map(|x| x.1).fold(n, u32::min); }
                    continue;
                }
                let run_s = short.iter().filter(|x| x.2).map(|x| x.0).fold(0.0, f64::max);
                let mut set = n;
                if on_full && run_s > h as f64 * AUTO_SLACK {
                    let h = shown_headway(run_s, ran);
                    auto.as_mut().unwrap()[k] = h;
                    // the waits at the ends last the new headway, or the line would have too few trains for its box
                    // (weekends run the weekdays' round trip)
                    let trip_at = |s: usize| if self.svc_week.is_some() { trip[s] } else {
                        let (run, k) = ls.trip_parts(&self.net, l, s, trip[s]);
                        run + k * h as f64
                    };
                    set = slots.iter().filter_map(|&s| fleet_estimate(trip_at(s), each, h, AUTO_SLACK)).max().unwrap_or(n);
                } else if short.len() == slots.len() && self.svc_week.is_none() {
                    // whole trains to spare at the headway set (weekends run the weekdays' or their percent's)
                    set = short.iter().map(|x| x.1).max().unwrap_or(n);
                }
                if !keeps[k] { trains[k] = n.min(set); }
            }
            if trains != fleet.trains || auto != fleet.auto {
                // (a headway line's spare trains are counted again on every load, so dropping them changes nothing saved)
                self.counts_lowered |= fleet.auto.is_none() || auto != fleet.auto;
                self.remember_cut(id, &fleet, trains, auto);
                self.net.set_trains_of(l, Some(trains));
                self.net.set_auto_of(l, auto);
                changed.push(id);
            }
        }
        changed
    }

    /// Line `id` is about to be cut from `had` to `trains` and `auto` (`snap_once`): each row cut keeps the number it had,
    /// the first one if it was cut before, unless the player set it in this edit.
    fn remember_cut(&mut self, id: u32, had: &net::DayFleet, trains: [u32; 5], auto: Option<[u32; 5]>) {
        let l = id as usize;
        let weekend = self.svc_week.is_some().then(|| self.net.line_weekend[l]);
        let asked = self.first.as_ref().and_then(|f| f.asked.get(&id)).copied().unwrap_or_default();
        let mut lost = self.net.line_lost.get(&id).copied().unwrap_or_default();
        let (was, now) = (net::row_numbers(had.auto, had.trains), net::row_numbers(auto, trains));
        for &k in ROW_PLACES[self.net.rows(l) - ROWS_MIN] {
            if was[k] == now[k] { continue; }
            match weekend {
                None if lost.week[k] == 0 && !asked.week[k] => lost.week[k] = if had.auto.is_some() { was[k].0 } else { was[k].1 },
                None => {}
                Some(w) => {
                    // (the cut sets every weekend row by hand, `settle_weekend_with`)
                    if w.counts.is_none() && !asked.share { lost.share = w.share; }
                    if lost.rest[k] == 0 && lost.head[k] == 0 && !asked.rest[k] { (lost.head[k], lost.rest[k]) = was[k]; }
                }
            }
        }
        self.net.put_lost(id, lost);
    }

    /// The rows an edit gave another number, before its settle; each forgets the number it had before a cut, unless that is
    /// the number set. A line whose rows changed unit (headways or counts, another number of rows) forgets them all, as one
    /// on exact timetables does.
    pub(super) fn take_asked(&mut self, t: &net::Touch, snap: &RunSnap) -> Asked {
        let mut out = Asked::new();
        let was = snap.tables.schedule();
        let mut ids: Vec<u32> = t.schedules.iter().chain(&t.weekend).copied().filter(|&id| self.net.line_ok(id) && snap.line_ok(id)).collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            let l = id as usize;
            let now = self.net.schedule();
            let other_unit = was.rows(l) != now.rows(l) || was.auto_of(l).is_some() != now.auto_of(l).is_some();
            let mut lost = now.line_lost.get(&id).copied().unwrap_or_default();
            if other_unit || self.net.daily_of(l).is_some() { lost = Default::default(); }
            let ([week0, rest0], [week1, rest1]) = (was.numbers_of(l), now.numbers_of(l));
            let had = lost.numbers(now.auto_of(l).is_some());
            let (w0, w1) = (was.line_weekend[l], now.line_weekend[l]);
            let share = other_unit || w0.counts.is_some() != w1.counts.is_some() || w0.share != w1.share;
            let mut asked = AskedRows { share, ..Default::default() };
            for k in 0..5 {
                asked.week[k] = other_unit || week0[k] != week1[k];
                asked.rest[k] = share || if w1.counts.is_some() { rest0[k] != rest1[k] } else { asked.week[k] };
                if asked.week[k] && had[0][k] != week1[k] { lost.week[k] = 0; }
                if w1.counts.is_some() && asked.rest[k] {
                    lost.share = 0;
                    if had[1][k] != rest1[k] { (lost.head[k], lost.rest[k]) = (0, 0); }
                }
            }
            if share && w1.counts.is_none() && w1.share != lost.share { lost.forget_weekend(); }
            self.net.put_lost(id, lost);
            if share || asked.week.contains(&true) || asked.rest.contains(&true) { out.insert(id, asked); }
        }
        out
    }

    /// After the last settle, which may cut a row again: the rows that run at least the number they had before a cut are back.
    pub(super) fn forget_reached(&mut self) {
        for (id, mut lost) in self.net.line_lost.clone() {
            if !self.net.line_ok(id) { continue; }
            let l = id as usize;
            let now = self.net.schedule();
            let ([week, rest], had) = (now.numbers_of(l), lost.numbers(now.auto_of(l).is_some()));
            if now.line_weekend[l].counts.is_none() { lost.forget_weekend(); }
            for k in 0..5 {
                if net::at_least(week[k], had[0][k]) { lost.week[k] = 0; }
                if net::at_least(rest[k], had[1][k]) { (lost.head[k], lost.rest[k]) = (0, 0); }
            }
            self.net.put_lost(id, lost);
        }
    }

    /// T-3521: a line's whole trains on weekends (`LineData::weekend`) where they differ from its
    /// weekday counts; None where it runs those. A share scales the counts up to whole trains, or a
    /// headway line's headways (`weekend_headway`) over its weekday round trip.
    pub fn weekend_counts(&self, l: usize) -> Option<[u32; ROWS]> {
        self.weekend_places(l).map(|c| unplace(c).0)
    }

    /// T-3542: `weekend_counts` at the line's five places (`params::places`).
    pub fn weekend_places(&self, l: usize) -> Option<[u32; 5]> {
        if self.net.daily_of(l).is_some() {
            return None;
        }
        let t = self.net.trains_of(l)?;
        // a headway line runs its weekend headway even on its weekday count of trains, which then
        // stand longer at the ends
        let own_headway = match (self.weekend_auto(l), self.net.auto_of(l)) {
            (Some(a), Some(b)) => !self.net.same_places(l, a, b),
            (a, b) => a.is_some() != b.is_some(),
        };
        let c = self.svc.weekend_trains(&self.net, l)?;
        (!self.net.same_places(l, c, t) || own_headway).then_some(c)
    }

    /// T-3456: the service holding capacity and profiles for weekdays or weekends (`svc_rest` when weekends settled on their own).
    pub(crate) fn service_for(&self, weekend: bool) -> &Service {
        if weekend { self.svc_rest.as_deref().unwrap_or(&self.svc) } else { &self.svc }
    }

    /// T-4728: the track limits per line on weekends (`Capacity::line_limits`): the most trains an hour each line can run with every
    /// other line's weekend rate and trains as they stand (`line_tph_rest`, `weekend_places`), over the weekdays' service's
    /// occupancies. The kept weekday limits where no line runs other trains on weekends (its rates are the weekdays').
    pub(crate) fn weekend_limits(&self, lone: bool) -> Vec<[(f64, u32); SLOTS]> {
        let cap = &self.svc.cap;
        let limits = match (self.net.rest_solved && self.net.line_tph_rest.len() == self.net.line_count(), lone) {
            (true, _) => {
                let (mut line_trains, mut line_x) = (self.net.line_trains.clone(), self.net.line_x.clone());
                for (l, c) in self.weekend_own() {
                    let (rows, x) = unplace(c);
                    (line_trains[l], line_x[l].trains) = (Some(rows), x);
                }
                cap.line_limits_at(&self.net, LineSchedule { line_trains: &line_trains, line_x: &line_x, line_tph: &self.net.line_tph_rest, ..self.net.schedule() }, lone)
            }
            (false, true) => cap.line_limits(&self.net),
            (false, false) => cap.line_limits_lone(&self.net, false),
        };
        limits.into_iter().enumerate().map(|(l, most)| self.with_max_tph(l, most)).collect()
    }

    /// `Network::weekend_auto`.
    pub(crate) fn weekend_auto(&self, l: usize) -> Option<[u32; 5]> {
        self.net.weekend_auto(l)
    }

    /// T-3521: the weekends' headways in `line_auto` for the lines in `own` (`weekend_own`), so
    /// whatever reads a line's headway (`running_trains`, `Service::spare`, `pattern_tph`) reads the
    /// weekends'; and their trains in `line_trains`. Returns the weekdays' headways, trains and
    /// midday and afternoon rows to put back (`put_back_weekdays`).
    pub(super) fn swap_in_weekend(&mut self, own: &[(usize, [u32; 5])]) -> WeekdayRows {
        let week = (self.net.line_trains.clone(), self.net.line_auto.clone(), self.net.line_x.clone());
        for &(l, c) in own {
            let auto = week.1[l].is_some().then(|| self.weekend_auto(l)).flatten();
            self.net.set_trains_of(l, Some(c));
            if week.1[l].is_some() { self.net.set_auto_of(l, auto); }
        }
        week
    }

    /// `swap_in_weekend` undone.
    pub(super) fn put_back_weekdays(&mut self, week: WeekdayRows) {
        (self.net.line_trains, self.net.line_auto, self.net.line_x) = week;
    }

    /// T-3521: each line's weekend counts where they differ from its weekday ones (`weekend_counts`).
    pub fn weekend_own(&self) -> Vec<(usize, [u32; 5])> {
        if !self.net.any_weekend() {
            return vec![];
        }
        self.weekend_own_of(0..self.net.line_count() as u32)
    }

    /// `weekend_own` of `lines`.
    pub(super) fn weekend_own_of(&self, lines: impl IntoIterator<Item = u32>) -> Vec<(usize, [u32; 5])> {
        lines.into_iter().map(|l| l as usize).filter(|&l| self.in_service(l)).filter_map(|l| self.weekend_places(l).map(|c| (l, c))).collect()
    }

    fn in_service(&self, l: usize) -> bool {
        self.net.line_ok(l as u32) && self.svc.lines.get(l).is_some_and(|s| s.ok)
    }

    /// Whether line `l`'s own settings have it run other trains on weekends: its counts or headways, or its daily departures.
    fn sets_weekend(&self, l: u32) -> bool {
        let i = l as usize;
        self.in_service(i) && (self.weekend_places(i).is_some() || self.net.daily_of(i).is_some_and(|d| d.has_weekend()))
    }

    /// T-5116: the weekend rates of `lines` that keep a daily timetable, from the timetable (`deps_on(WEEKEND)` falls back to
    /// weekdays when "Same as weekdays" is selected), into `line_tph` while it holds the weekends'.
    fn set_daily_weekend(&mut self, lines: impl IntoIterator<Item = u32>) {
        let ps = self.net.period_slot();
        for l in lines.into_iter().map(|l| l as usize) {
            if !self.in_service(l) { continue; }
            let Some(daily) = self.net.daily_of(l) else { continue };
            let ls = &self.svc.lines[l];
            self.net.line_tph[l] = daily.slot_tph(WEEKEND, ls.one_way, ls.lead(&self.net, l), &ps);
        }
    }

    /// T-3521: the weekend service (`svc_rest`) follows an edit's rebuild of the weekdays'
    /// (`Service::update_scoped`, the same lines and track) on the weekends' rates and counts, so the
    /// next weekend settle starts from it rather than working every line out again. `scope`: the lines the edit's settle
    /// works on, which hold every line the update reads the trains of.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn mirror_weekend(&mut self, scope: &Scope, lines: &[u32], schedules: &[u32], cap_dirty: bool, edges: &[u32], nodes: &[u32], rails: &[u32]) {
        // T-4431: the plans the weekdays' update just built, for the weekend copy to share where it builds them alike, as it
        // does their rebuilt lines (`Service::update_mirrored`)
        let donor = std::mem::take(&mut self.svc.cap.fresh);
        if !self.net.rest_solved {
            self.svc_rest = None;
        }
        if self.svc_rest.is_none() {
            return;
        }
        let own = self.weekend_own_of(scope.lines.iter().copied());
        let week = self.swap_in_weekend(&own);
        std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
        if let Some(rest) = self.svc_rest.as_mut() {
            rest.cap.donor = donor;
            rest.update_mirrored(&self.net, lines, schedules, cap_dirty, Some((edges, nodes, rails)), &self.svc);
            rest.cap.donor.clear();
        }
        std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
        self.put_back_weekdays(week);
    }

    pub(crate) fn stale_weekend_lines(&self) -> Vec<u32> {
        self.weekend_repairs(false)
    }

    /// The lines whose saved weekends need settling: rates sized on a different round trip from the one drawn or past what
    /// the track carries (older saves), a headway or trains full track can't give them (`snap_once`), or a headway an older
    /// version held them to at a merge (`Network::held_rest_old`), which can be within the bounds here.
    pub(super) fn weekend_repairs(&self, manual_only: bool) -> Vec<u32> {
        if !self.net.rest_solved { return vec![]; }
        let most = (!manual_only).then(|| self.weekend_limits(true));
        // A saved cycle can stop outside both swing bounds. End waits are rebuilt on load,
        // so the same held rate can have a different trip before the first edit.
        let kept: std::collections::HashSet<_> = self.net.settle_kept_rest.iter()
            .map(|&(id, lev, rate, _, _)| (id, lev, rate)).collect();
        (0..self.net.line_count()).filter(|&l| self.settled_line(l) && !self.svc.lines[l].inactive()).filter_map(|l| {
            let manual = self.net.line_weekend[l].counts.is_some() && !self.net.end_k_old;
            if let Some(most) = &most {
                if self.net.held_rest_old.contains(&(l as u32)) { return Some(l as u32); }
                if self.net.slots().any(|lev| Self::over_full(self.net.line_tph_on(l, WEEKEND, lev) as f64 / most[l][lev].0)) { return Some(l as u32); }
            } else if !manual { return None; }
            let run_s = |lev: usize| Self::limit_s(self.net.line_tph_on(l, WEEKEND, lev) as f64);
            // each slot is checked by what it runs: a weekend headway, else its trains
            let auto = self.weekend_auto(l);
            let counts = self.weekend_places(l).or_else(|| self.net.trains_of(l))?;
            let trip = self.drawn_trip(l);
            let paired = self.svc.lines[l].paired();
            // (a slot several rows share has one rate for all of them, the mean over its hours, so no one headway or
            // count of trains to hold it to)
            self.net.slots().filter(|&lev| self.net.mixed(l, lev).is_none()).any(|lev| {
                let place = self.net.place(l, lev);
                let h = auto.map_or(0, |a| a[place]);
                let rate = self.net.line_tph_on(l, WEEKEND, lev);
                let full = most.as_ref().is_some_and(|m| rate as f64 >= m[l][lev].0 * FULL_RHO);
                let held = || kept.contains(&(l as u32, lev, rate.to_bits()));
                if h > 0 {
                    return run_s(lev) > h as f64 * AUTO_SLACK && (full || manual && !held());
                }
                if manual_only { return false; }
                let count = if paired { paired_count(counts[place]) } else { counts[place] } as f64;
                let (near, wide) = Swing::bounds(count, false);
                let (fit, near) = (rate as f64 * trip[lev] / 3600.0, near.max(wide));
                // (on full track the last train may wait, so only a train past the whole ones that fit is too many)
                full && count > whole_trains(fit, if paired { 2 } else { 1 }, run_s(lev), rate > 0.0) as f64
                    || (fit - count > near || !full && count - fit > near) && !held()
            }).then_some(l as u32)
        }).collect()
    }

    pub(super) fn settle_weekend_for(&mut self, lines: &[u32]) -> Vec<u32> {
        let outer = self.settle_scope.replace(self.sharing_closure(lines));
        let moved = self.settle_weekend_with(false, lines);
        self.settle_scope = outer;
        moved
    }

    /// T-3521: weekends' settle, after the weekdays' (`settle_train_counts`), where some line runs
    /// other trains then: every line runs at once on weekends too, so their rates come from a settle
    /// of their own over the same track (`settle_counts` on the weekend counts and service,
    /// `svc_rest`), kept in `line_tph_rest`. The weekdays' figures and service are left as they were
    /// to the bit: the rest of the game (demand, round trips, holds, capacity) reads those. With no
    /// line other on weekends this costs nothing.
    pub(super) fn settle_weekend(&mut self, full: bool) -> Vec<u32> {
        self.settle_weekend_with(full, &[])
    }

    fn store_weekend_counts(&mut self, l: usize, counts: [u32; 5]) {
        let (m, x) = unplace(counts);
        self.net.line_weekend[l].counts = Some(m);
        self.net.line_x[l].weekend_counts = x;
    }

    // Matching rows may need no weekend settle at all. Keep their count for when the line stops.
    pub(super) fn store_manual_weekends(&mut self, lines: impl Iterator<Item = u32>) {
        for l in lines.map(|l| l as usize) {
            if self.net.line_weekend[l].counts.is_some() && self.settled_line(l) && self.weekend_auto(l).is_some() {
                if let Some(c) = self.svc.weekend_trains(&self.net, l) {
                    self.store_weekend_counts(l, c);
                }
            }
        }
    }

    /// T-7462: only the lines in scope are read and set. Every line is where the weekend service is made (the first line
    /// with weekends of its own, the first settle after a load) and where the last such line goes.
    pub(super) fn settle_weekend_with(&mut self, full: bool, resolve: &[u32]) -> Vec<u32> {
        if self.net.hover.paused() { return vec![]; }
        let n = self.net.line_count();
        let every = 0..n as u32;
        let scope = self.scope();
        // a line anywhere with weekends of its own keeps them settled apart
        let any = scope.lines.iter().any(|&l| self.sets_weekend(l)) || self.net.rest_solved && every.clone().any(|l| self.sets_weekend(l));
        if !any || self.weekend_as_saved { self.store_manual_weekends(scope.lines.iter().copied()); }
        if !any && !self.net.rest_solved {
            self.svc_rest = None;
            return vec![];
        }
        if any && self.weekend_as_saved {
            // every daily timetable's: a later settle sets only those in its scope
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            self.set_daily_weekend(every);
            std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
            return vec![];
        }
        let before = (self.net.line_tph_rest.clone(), self.net.rest_solved);
        // the weekend service as the last weekend settle and the edits since left it; at first
        // (or after a load) the weekdays' worked out again on the weekend rates below
        let kept = self.svc_rest.take().filter(|_| any && before.1);
        let fresh = kept.is_none();
        let walk: Vec<u32> = if fresh { every.collect() } else { scope.lines.clone() };
        // the lines whose weekend rows now hold what runs
        let mut snapped: Vec<u32> = vec![];
        if !any {
            self.net.rest_solved = false;
            self.net.settle_kept_rest.clear();
        } else {
            let own = self.weekend_own_of(walk.iter().copied());
            let week_tph = self.net.line_tph.clone();
            let week_kept = std::mem::replace(&mut self.net.settle_kept, std::mem::take(&mut self.net.settle_kept_rest));
            let settled = self.net.rates_settled;
            #[cfg(test)]
            if fresh {
                crate::track::scans::count("stc.weekend_fresh", 1);
            }
            let mut service = kept.unwrap_or_else(|| Box::new(self.svc.clone()));
            std::mem::swap(&mut self.svc, &mut service);
            self.svc_week = Some(service);
            // a settle steps from where the last one left the weekends' rates, at first from the
            // weekdays', as a weekday count change steps from the old rates: a start already at its
            // fleet's rate would be taken as settled and never meet the track's capacity (`cap.fill`)
            if before.1 {
                for l in 0..n { self.net.line_tph[l] = self.net.line_tph_rest[l]; }
            }
            let week = self.swap_in_weekend(&own);
            for &l in resolve {
                let i = l as usize;
                if self.net.line_ok(l) && self.svc.lines.get(i).is_some_and(|s| s.ok) {
                    self.svc.lines.make_mut(i).resolve(&self.net, i);
                }
            }
            // (every line's at the save's first weekend settle: later ones are set by the load and by edits reaching them)
            self.set_daily_weekend(if before.1 { &scope.lines } else { &walk }.iter().copied());
            // the service (round trips, holds, how full each track is) on the weekends' rates before
            // the settle reads it: on the weekdays' a track full on weekdays held every line on it
            let built_at = if fresh { &week_tph } else { &before.0 };
            let moved: Vec<u32> = walk.iter().copied().filter(|&l| self.net.line_tph[l as usize] != built_at[l as usize] && self.svc.lines.get(l as usize).is_some_and(|s| s.ok)).collect();
            if !moved.is_empty() { self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[], &[]))); }
            if fresh {
                // it holds the weekdays' trains: every line takes its weekend's now, as the settle steps only its scope
                self.run_counts(&walk);
            }
            if let Some(f) = &mut self.first { f.swap_days(); }
            self.cut_to_capacity();
            self.settle_counts(full);
            if let Some(f) = &mut self.first { f.place_at(&self.net.line_tph); }
            snapped.extend(self.snap_to_runs(full, &mut vec![]));
            if let Some(f) = &mut self.first { f.swap_days(); }
            self.net.line_tph_rest.clone_from(&self.net.line_tph);
            // a loop's counts set by hand were made even (as its weekday counts are), which it keeps; a line whose
            // weekend doesn't fit keeps what runs as if set by hand, with the headways where the settle moved them
            snapped.sort_unstable();
            snapped.dedup();
            let hand: Vec<_> = scope.lines.iter().filter_map(|&id| {
                let l = id as usize;
                let cut = snapped.binary_search(&id).is_ok();
                if !cut && !(self.settled_line(l) && self.net.line_weekend[l].counts.is_some()) { return None; }
                Some((l, self.net.trains_of(l)?, cut.then(|| self.net.auto_of(l).unwrap_or([0; 5]))))
            }).collect();
            self.net.settle_kept_rest = std::mem::replace(&mut self.net.settle_kept, week_kept);
            self.put_back_weekdays(week);
            for (l, t, h) in hand {
                self.store_weekend_counts(l, t);
                if let Some(h) = h {
                    let (m, x) = unplace(h);
                    self.net.line_weekend[l].headways = m;
                    self.net.line_x[l].weekend_headways = x;
                }
            }
            self.net.line_tph = week_tph;
            self.net.rates_settled = settled;
            let mut service = self.svc_week.take().unwrap();
            std::mem::swap(&mut self.svc, &mut service);
            self.svc_rest = Some(service);
            self.net.rest_solved = true;
        }
        let on = |l: usize, t: &[[f32; SLOTS]], s: bool| if s { t.get(l).copied() } else { self.net.line_tph.get(l).copied() };
        let moved: Vec<u32> = walk.into_iter().filter(|&l| snapped.binary_search(&l).is_ok() || on(l as usize, &before.0, before.1) != on(l as usize, &self.net.line_tph_rest, self.net.rest_solved)).collect();
        // their weekend departures are drawn again
        self.svc.note_changed(&moved);
        moved
    }

    /// `Capacity::fill` on the rates of `ids` in the levels `active`, none over what its type runs (`LineSvc::max_tph`);
    /// `probe`: to see how round trips answer, for which every line starts level (each one's part of the change is read
    /// from its own growth, so all grow alike). Otherwise a headway line's part goes by the headway it is set to
    /// (`overtake::pattern_tph`), not by the hair more its whole trains run, so lines set to the same headway get the same one.
    fn fill_rates(&mut self, ids: &[u32], active: &[bool; SLOTS], probe: bool) {
        for lev in (0..SLOTS).filter(|&lev| active[lev]) {
            let want: Vec<(u32, f64)> = ids.iter().map(|&id| (id, self.net.line_tph[id as usize][lev] as f64)).collect();
            let (base, next): (Vec<f64>, Vec<f64>) = self.first.as_ref().filter(|_| !probe)
                .map_or((vec![], vec![]), |f| (ids.iter().map(|&id| f.place(id, lev) as f64).collect(), f.next(ids, lev)));
            let ask: Vec<f64> = if probe { vec![] } else {
                want.iter().map(|&(id, w)| if self.net.mixed(id as usize, lev).is_some() { w } else { w.max(super::overtake::pattern_tph(&self.net, id, lev) as f64) }).collect()
            };
            for (&id, got) in ids.iter().zip(self.svc.cap.fill(&self.net, &want, &ask, &base, &next, lev)) {
                self.net.line_tph[id as usize][lev] = got.min(self.svc.lines[id as usize].max_tph()) as f32;
            }
        }
    }

    /// Makes the counts of `lines` that are two-way loops even, half each way.
    fn even_loops(&mut self, lines: &[u32]) {
        for l in lines.iter().map(|&l| l as usize) {
            if self.settled_line(l) && self.svc.lines[l].paired() {
                if let Some(c) = self.net.line_trains[l].as_mut() {
                    c.iter_mut().chain(self.net.line_x[l].trains.iter_mut()).for_each(|x| *x = paired_count(*x));
                }
            }
        }
    }

    /// The settle on the counts in `line_trains` (the weekends' too, `settle_weekend`).
    fn settle_counts(&mut self, full: bool) -> Vec<u32> {
        self.net.rates_settled = true;
        // T-4785: only the lines in scope are stepped, probed, filled and rescheduled; the rest hold still
        let scope = self.scope();
        let ids: Vec<u32> = scope.lines.iter().copied().filter(|&l| self.settled_line(l as usize)).collect();
        #[cfg(test)]
        {
            crate::track::scans::count("sc.calls", 1);
            crate::track::scans::count("sc.scope", ids.len());
        }
        self.even_loops(&ids);
        let before = self.rates_of(&ids);
        let mut affected = vec![];
        // T-1283, T-4239: per line and level, how its shortfall has turned
        let mut swings: Vec<[Swing; SLOTS]> = vec![[Swing::default(); SLOTS]; ids.len()];
        let mut kept_now = vec![[false; SLOTS]; ids.len()];
        // T-3233: a round is a function of the rates, round trips and swings it starts from, so a
        // state seen `p` rounds before comes round every `p` rounds to the cap; the settle then runs
        // only the rounds that end it in the cap's state, to the bit
        let mut seen: std::collections::VecDeque<(Vec<[f32; SLOTS]>, Vec<[f64; SLOTS]>, Vec<[Swing; SLOTS]>)> = Default::default();
        let mut stop_at: Option<(usize, usize)> = None;
        let mut last_rates: Option<Vec<[f32; SLOTS]>> = None;
        for round in 0..SETTLE_ROUNDS {
            // (here the rates and the services agree, so `put_back_run` finds every line to rebuild; a weekend settle has
            // both kinds of day swapped, and runs to its end)
            if self.svc_week.is_none() && self.net.hover.called_off() { return affected; }
            #[cfg(test)]
            crate::track::scans::count("sc.rounds", 1);
            let trips: Vec<[f64; SLOTS]> = ids.iter().map(|&id| self.drawn_trip(id as usize)).collect();
            let rates = self.rates_of(&ids);
            match stop_at {
                Some((s, _)) if round >= s => break,
                Some(_) => {}
                None => {
                    let now = (rates.clone(), trips.clone(), swings.clone());
                    if let Some(p) = repeat_period(&seen, &now) {
                        stop_at = Some((round + (SETTLE_ROUNDS - round) % p, p));
                        if (SETTLE_ROUNDS - round) % p == 0 { break; }
                    } else {
                        if seen.len() == CYCLE_MAX { seen.pop_front(); }
                        seen.push_back(now);
                    }
                }
            }
            let mut active = [false; SLOTS];
            let mut off = vec![[false; SLOTS]; ids.len()];
            let keep = &mut kept_now;
            keep.iter_mut().for_each(|k| *k = [false; SLOTS]);
            #[cfg(test)]
            let mut tr = crate::track::scans::start();
            let worst = self.fullest(&ids);
            #[cfg(test)]
            crate::track::scans::lap(&mut tr, "sc.bottlenecks");
            // The probe must use the fullness before any rates move.
            let mut at = vec![[(0.0f64, 0i8, false); SLOTS]; ids.len()];
            // T-4239: the lines whose wider circles came back this round: index, level, share of its trains
            let mut back: Vec<(usize, usize, f64)> = vec![];
            for (j, &id) in ids.iter().enumerate() {
                for lev in self.net.slots() {
                    let runs = self.net.running_trains(id as usize, lev, trips[j][lev]);
                    let short = runs - rates[j][lev] as f64 * trips[j][lev] / 3600.0;
                    // T-517: a line short of its fleet's rate is settled when a track it uses is full.
                    // T-3526: not single track it alone runs over past full: only its own rate can
                    // overfill that (a lone train's rate, T-3201, when a second train comes), so it is
                    // stepped and the fill cuts it to the stretch.
                    let on_full = self.on_full_track(&worst, id, lev);
                    // T-1283: a round trip that jumps as the rate passes a threshold (a hold coming
                    // and going) has no rate that fits the fleet exactly, and the steps below circle
                    // it to the cap, each a pass over every line. Near the fit, a shortfall that
                    // keeps turning without shrinking is settled on its side with trains to spare.
                    // T-4239: a wider circle, back at a side three times at the size it left, is
                    // settled there: a line on train counts on the side its fleet falls short, the
                    // longer round trip, as with the shorter waits of the other a circling local's
                    // trains on their own timetables (`timing`) have an express run through them
                    // (T-3931's test); a line on headways on the side with trains to spare, as
                    // T-1283's, where `auto_counts` buys it no train the next settle.
                    // (a line with no trains runs none: a sliver of a rate left to it would pass for a place on the track)
                    let sign = if short >= SETTLED { 1 } else if short <= -SETTLED || (runs == 0.0 && rates[j][lev] > 0.0) { -1 } else { 0 };
                    let auto = self.net.line_auto[id as usize].is_some();
                    let (near, wide) = Swing::bounds(runs, auto);
                    let side = auto as usize;
                    let sw = &mut swings[j][lev];
                    let came = sw.turn(short, near, wide);
                    sw.held &= if side == 0 { short < 0.0 } else { short > 0.0 };
                    if came == Some(side) && !sw.held {
                        back.push((j, lev, short.abs() / runs));
                    }
                    at[j][lev] = (short, sign, on_full);
                }
            }
            if !back.is_empty() {
                let mut who: Vec<usize> = back.iter().map(|b| b.0).collect();
                who.sort_unstable();
                who.dedup();
                let mates = self.sharing_mates(&ids, &who);
                hold_circles(&mut swings, back, |j| who.binary_search(&j).map_or(vec![], |q| mates[q].clone()));
            }
            for (j, &id) in ids.iter().enumerate() {
                for lev in self.net.slots() {
                    let (short, sign, on_full) = at[j][lev];
                    // T-3482, T-7517: a line that ran nothing here before the edit has no share yet, and one under what it ran
                    // (a round trip others lengthened, before it had the trains for it) is owed that back, until its
                    // rate stops moving.
                    let owed = self.first.as_ref().is_some_and(|f| f.placed.is_none() && match f.base(id, lev) {
                        b if b == 0.0 => true,
                        b => (rates[j][lev] as f64) < b as f64 * FULL_RHO,
                    });
                    let owed = owed && last_rates.as_ref().map_or(true, |p| (rates[j][lev] - p[j][lev]).abs() > EDITED_SETTLED_TPH);
                    let held = short > 0.0 && on_full && !owed;
                    let sw = &swings[j][lev];
                    let left = (id, lev, rates[j][lev].to_bits(), trips[j][lev].to_bits(), self.net.kept_key(id as usize, lev));
                    keep[j][lev] = (sw.near_turns >= SWING_TURNS && short > 0.0) || sw.held || self.net.settle_kept.contains(&left);
                    // T-1787: on an edit a settled line is left as it is, not probed and stepped
                    // with the rest of its level: on shared track each line moved re-times its
                    // neighbours. A held line is stepped, as the fill gives it any room that comes free.
                    off[j][lev] = (full || sign != 0) && !keep[j][lev];
                    if sign != 0 && !held && !keep[j][lev] { active[lev] = true; }
                }
            }
            if !active.contains(&true) { break; }
            let mut solved = rates.clone();
            #[cfg(test)]
            let mut tr = crate::track::scans::start();
            const PROBE: f64 = 0.01;
            // Opposite bumps can cancel on shared track. Only at capacity is the upward slope pinned.
            let bump = |j: usize, lev: usize| {
                let (_, sign, on_full) = at[j][lev];
                let frac = if sign == -1 && on_full { -PROBE } else { PROBE };
                (rates[j][lev] * (1.0 + frac) as f32, frac)
            };
            // Weekend rates cannot change the drawn trip, so its rise is already zero.
            let probed = if self.svc_week.is_none() {
                // A probe past capacity would price an overload queue the step cannot reach.
                let bumped: Vec<usize> = (0..ids.len()).filter(|&j| (0..SLOTS).any(|lev| active[lev] && (full || off[j][lev]))).collect();
                for &j in &bumped {
                    for lev in (0..SLOTS).filter(|&lev| active[lev] && (full || off[j][lev])) {
                        self.net.line_tph[ids[j] as usize][lev] = bump(j, lev).0;
                    }
                }
                self.fill_rates(&ids, &active, true);
                let bumped_ids: Vec<u32> = bumped.iter().map(|&j| ids[j]).collect();
                if full {
                    let d = self.svc.update_scoped(&self.net, &[], &bumped_ids, true, Some((&[], &[], &[])));
                    affected.extend(d.recomputed);
                    bumped.iter().for_each(|&j| solved[j] = self.net.line_tph[ids[j] as usize]);
                    None
                } else {
                    // An edit needs only capacity here, leaving profiles to the real update.
                    Some((bumped, self.svc.probe_trips(&self.net, &bumped_ids)))
                }
            } else {
                None
            };
            #[cfg(test)]
            crate::track::scans::lap(&mut tr, "sc.probe_trips");
            for (j, &id) in ids.iter().enumerate() {
                let i = id as usize;
                for lev in (0..SLOTS).filter(|&lev| active[lev]) {
                    let count = self.net.trains_in(i, lev);
                    if !off[j][lev] {
                        self.net.line_tph[i][lev] = rates[j][lev];
                        continue;
                    }
                    let trip = trips[j][lev];
                    let probe = probed.as_ref().map_or_else(|| self.drawn_trip(i)[lev], |(bumped, p)| p[bumped.binary_search(&j).unwrap()][lev]);
                    let old = rates[j][lev] as f64;
                    let got = self.net.line_tph[i][lev];
                    let (bumped, signed) = bump(j, lev);
                    let frac = if old > 0.0 {
                        if got == bumped { signed } else { got as f64 / old - 1.0 }
                    } else { 0.0 };
                    // On full track the fill can leave at most 0.01% growth or even push the probe backwards.
                    let rise = if frac * signed.signum() > 1.0 - FULL_RHO { ((probe - trip) / frac).max(0.0) } else { 0.0 };
                    let runs = self.net.running_trains(i, lev, trip);
                    let residual = old * trip - runs * 3600.0;
                    self.net.line_tph[i][lev] = (if count == 0.0 || trip <= 0.0 { 0.0 } else if runs < count {
                        // T-2607: the headway set, whatever the round trip
                        runs * 3600.0 / trip
                    } else {
                        (old - residual / (trip + rise)).max(0.0)
                    }) as f32;
                }
            }
            // T-517: no track carries more trains than its capacity
            #[cfg(test)]
            let mut tr = crate::track::scans::start();
            self.fill_rates(&ids, &active, false);
            #[cfg(test)]
            crate::track::scans::lap(&mut tr, "sc.fill");
            let stale = self.moved_from(&ids, &solved);
            let d = self.svc.update_scoped(&self.net, &[], &stale, true, Some((&[], &[], &[])));
            #[cfg(test)]
            crate::track::scans::lap(&mut tr, "sc.update_scoped");
            affected.extend(d.recomputed);
            SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
            // T-747: a round that ends where it began repeats itself to the cap, ~12 ms a round on
            // 143 lines
            let still = ids.iter().enumerate().all(|(j, &id)| self.net.line_tph[id as usize] == rates[j] && self.drawn_trip(id as usize) == trips[j]);
            if still { break; }
            last_rates = Some(rates);
        }
        // T-3972: a line oscillating inside a detected repeating cycle (`stop_at`) is kept the way held lines are, so
        // saving and loading lands on the same phase rather than stepping onto another
        if let Some((_, p)) = stop_at.filter(|&(_, p)| p > 1) {
            for j in 0..ids.len() {
                for lev in self.net.slots() {
                    let cur = self.net.line_tph[ids[j] as usize][lev];
                    if seen.iter().rev().take(p).any(|s| s.0[j][lev] != cur) {
                        kept_now[j][lev] = true;
                    }
                }
            }
        }
        self.trains_from_counts(&ids);
        // a line out of scope keeps what an earlier settle kept it by
        let mut kept = std::mem::take(&mut self.net.settle_kept);
        kept.retain(|e| scope.on.get(e.0 as usize) != Some(&true));
        for (j, &id) in ids.iter().enumerate() {
            kept.extend((0..SLOTS).filter(|&lev| kept_now[j][lev]).map(|lev| (id, lev, self.net.line_tph[id as usize][lev].to_bits(), self.drawn_trip(id as usize)[lev].to_bits(), self.net.kept_key(id as usize, lev))));
        }
        kept.sort_unstable();
        self.net.settle_kept = kept;
        affected.extend(self.moved_from(&ids, &before));
        affected.sort_unstable(); affected.dedup(); affected
    }

    /// The rates of each of `ids`.
    fn rates_of(&self, ids: &[u32]) -> Vec<[f32; SLOTS]> {
        ids.iter().map(|&id| self.net.line_tph[id as usize]).collect()
    }

    /// Those of `ids` whose rates are no longer `was` (`rates_of`).
    fn moved_from(&self, ids: &[u32], was: &[[f32; SLOTS]]) -> Vec<u32> {
        ids.iter().zip(was).filter(|(&id, was)| self.net.line_tph[id as usize] != **was).map(|(&id, _)| id).collect()
    }

    /// T-517: whether line `id` runs over full track at level `lev` (`worst`: `bottlenecks`), so
    /// that a shortfall there settles it. T-3526: not single track it alone runs over past full:
    /// only its own rate can overfill that (a lone train's rate, T-3201, when a second train
    /// comes), so it is stepped and the fill cuts it to the stretch.
    fn on_full_track(&self, worst: &[[(f64, u32); SLOTS]], id: u32, lev: usize) -> bool {
        let (wr, wres) = worst[id as usize][lev];
        let cap = &self.svc.cap;
        let own_over = wr > 1.0 + 1e-9 && wres != u32::MAX && cap.res[wres as usize].kind == ResKind::SingleTrack && cap.users_of(wres as usize).iter().all(|u| u.line == id);
        wr >= FULL_RHO && !own_over
    }

    /// T-4239: per line of `who` (indices in `ids`), the others sharing a resource with it, sorted.
    fn sharing_mates(&self, ids: &[u32], who: &[usize]) -> Vec<Vec<usize>> {
        let cap = &self.svc.cap;
        who.iter().map(|&j| {
            let near = cap.resources_of_lines(std::iter::once(ids[j]), false);
            let mut m: Vec<usize> = near.into_iter().flat_map(|r| cap.users_of(r as usize)).filter_map(|u| ids.binary_search(&u.line).ok()).filter(|&k| k != j).collect();
            m.sort_unstable();
            m.dedup();
            m
        }).collect()
    }

    /// Of the listed `lines`, those the edit leaves running as they are, sorted: rail lines not in `named`, over none of
    /// the track it touched, with nothing set for them changed since `snap`, whose build comes out as the one they have.
    pub(super) fn lines_as_they_were(&self, lines: &[u32], named: &[&[u32]], der: &super::net::Derived, cap_nodes: &[u32], snap: &RunSnap) -> Vec<u32> {
        if self.rebuild_all || lines.is_empty() {
            return vec![];
        }
        let sorted = |lists: &[&[u32]]| {
            let mut v = lists.concat();
            v.sort_unstable();
            v
        };
        let (named, pieces, nodes) = (sorted(named), sorted(&[&der.edges, &der.rails, &der.moved]), sorted(&[cap_nodes]));
        let net = &self.net;
        let touched = |ls: &LineSvc| ls.runs.iter().any(|r| {
            r.segs.iter().any(|p| !net.d_live(p.edge()) || pieces.binary_search(&net.d_piece(p.edge())).is_ok())
                || r.nodes.iter().any(|n| nodes.binary_search(n).is_ok())
        });
        lines.iter().copied().filter(|&l| {
            let i = l as usize;
            net.line_ok(l) && net.line_bus[i].is_none() && net.line_ferry[i].is_none() && named.binary_search(&l).is_err()
                && self.svc.lines.get(i).is_some_and(|ls| !touched(ls))
                && snap.line_moved(self, i) == (false, false)
                && self.svc.builds_same(net, l)
        }).collect()
    }

    /// The lines `lines_as_they_were` left out are as a rebuild would leave them.
    #[cfg(test)]
    pub(super) fn test_left_alone(&self, same: &[u32]) {
        if same.is_empty() {
            return;
        }
        let want: Vec<bool> = (0..self.svc.lines.len() as u32).map(|l| same.binary_search(&l).is_ok()).collect();
        for (l, holds) in crate::track::capacity::holds_for(&self.svc.cap, &self.svc.lines, Some(&want)) {
            let ls = &self.svc.lines[l as usize];
            if !ls.ok {
                continue;
            }
            assert!(super::service::laid_afresh(&self.net, l, ls), "line {l} was left alone, and a rebuild lays it otherwise");
            for (r, slots) in holds.iter().enumerate() {
                for s in self.net.slots() {
                    assert!(slots[s].0 == ls.runs[r].holds[s] && slots[s].1 == ls.runs[r].stop_holds[s], "line {l} run {r} slot {s} was left alone, and its holds moved");
                }
            }
        }
    }
}

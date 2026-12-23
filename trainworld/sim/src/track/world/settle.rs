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
/// T-3482: trains an hour a round may move a line the edit changed by before its share of full
/// track counts as found.
const EDITED_SETTLED_TPH: f32 = 0.01;
/// T-3655: most fills of an edit's share of full track (`reshare_full`).
const RESHARE_PASSES: usize = 8;
/// T-3655: trains under its fleet a line the share of full track leaves is kept at (`reshare_full`),
/// as near as a swinging line is (T-1283).
const RESHARE_NEAR: f64 = SWING_NEAR;
/// T-3655: trains under its fleet a line the share leaves over it is taken to.
const RESHARE_UNDER: f64 = 0.001;
/// T-3655: `RESHARE_NEAR` for a line whose shortfall turned `SWING_TURNS` times in the share's passes, its
/// rate each time within `RESHARE_BRACKET` of the last.
const RESHARE_JUMP: f64 = 0.5;
const RESHARE_BRACKET: f64 = 0.002;
/// T-3655: share of the higher of its last two rates they must be apart for the secant across a
/// turn: a start that far off (a held share a load left) is no bracket halving closes in a few passes.
const RESHARE_STALE: f64 = 0.5;
/// T-3655: most rounds of taking lines the share leaves over their fleets under them.
const RESHARE_LOWER: usize = 3;
/// T-3655: share of its fleet (at most `RESHARE_NEAR` trains) a line may be off by and not join
/// another fill of the share: the end below takes a line over its fleet under it and keeps one under it.
const RESHARE_CLOSE: f64 = 0.001;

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
/// T-4239: a line on headways is held this many trains under its need at most: `trim_auto` drops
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
/// T-2973: count lines at a merge run one headway when theirs are within this share of the longest
/// (Anita, 2026-11-10: "3% seems like a reasonable cap"), and the pacing settles in at most this
/// many rounds.
const PACE_SHARE: f64 = 0.03;
/// T-2973: and keep the longest's headway this much over it (as a headway line may run 0.5% over).
const PACE_SLACK: f64 = 0.002;
/// T-2973: a merge this full is shared out evenly.
const PACE_FULL_RHO: f64 = 0.98;
const PACE_ROUNDS: usize = 3;
/// T-3388: a count line's headway moving by no more than this share keeps its merge's pacing, while
/// the line can still run its pace. A line on the edge of a set moves its own round trip by about
/// 0.2% as it joins or leaves it.
const PACE_HOLD: f64 = 0.005;

/// T-3388: what one line's pacing at one level was last worked out from (`TrackWorld::pace_in`):
/// its headway (0 when it took no part), whether its merge was full, its group (least line, line
/// count), the set it was put in (the set's longest line), and whether it was paced in this
/// settle, so its headway has not yet moved with its own pacing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PaceIn {
    h: f64,
    full: bool,
    group: (u32, u32),
    set: u32,
    fresh: bool,
}
const NO_SET: u32 = u32::MAX;
impl Default for PaceIn {
    fn default() -> Self {
        PaceIn { h: 0.0, full: false, group: (NO_SET, 0), set: NO_SET, fresh: false }
    }
}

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
    if headway_s == 0 || !(round_trip_s > 0.0) { return 0; }
    let h = headway_s.max((round_trip_s / MAX_VEHICLES as f64).ceil() as u32);
    let t = round_trip_s / each as f64;
    each * (t / (h as f64 * slack) - 1e-6).ceil().max(0.0) as u32
}

/// The fewest whole trains that keep a headway of `headway_s` over a round trip of `trip_s`
/// (T-625); a headway of 0 is no service.
pub fn auto_trains(trip_s: f64, headway_s: u32) -> u32 {
    fleet_for(trip_s, 1, headway_s, AUTO_SLACK)
}

// One step beyond what fits leaves the first held train visible, in pairs on a two-way loop.
fn train_cap(halves: bool, trip_s: f64, headway_s: f64) -> Option<u32> {
    if headway_s == 0.0 || trip_s <= 0.0 { return None; }
    let k = if halves { 2 } else { 1 };
    let room = (trip_s / headway_s + 0.01).floor() as u32;
    Some((room - room % k).max(k).saturating_add(k).min(MAX_VEHICLES))
}

impl TrackWorld {
    fn drawn_trip(&self, l: usize) -> [f64; SLOTS] {
        self.svc_week.as_deref().unwrap_or(&self.svc).lines[l].round_trip
    }

    /// `full`: every line of an unsettled level is stepped, as a load without saved rates needs;
    /// otherwise (an edit) only the lines off their fleet are (T-1787). Then count lines meeting at
    /// a merge are put in step (T-2973) and settled again, until they hold.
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
        affected.extend(self.settle_unpaced(full));
        #[cfg(test)]
        crate::track::scans::lap(&mut t, "stc.unpaced");
        for _ in 0..PACE_ROUNDS {
            if !self.pace_merges(false) {
                #[cfg(test)]
                crate::track::scans::lap(&mut t, "stc.pace_merges");
                break;
            }
            #[cfg(test)]
            crate::track::scans::lap(&mut t, "stc.pace_merges");
            affected.extend(self.settle_unpaced(full));
            #[cfg(test)]
            crate::track::scans::lap(&mut t, "stc.unpaced");
        }
        self.pacing_done();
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

    /// T-2973: count lines (a whole-line fleet) meeting at a merge, with or through each other,
    /// whose headways (round trip over trains) are within `PACE_SHARE` of the longest of them, all
    /// run that one: the faster stand the difference at their ends, as a headway line does, so the
    /// lines take even turns at the merge all day instead of drifting past each other. A headway
    /// line there counts with its set headway and is never moved. Into `Network::line_pace`; true
    /// when it changed.
    ///
    /// T-3388: a merge's lines at one level are paced again only when what they were paced from
    /// has changed: a line's headway by more than `PACE_HOLD` or past its pace, a line joining or
    /// leaving, the merge filling or emptying (`pace_in`). Then the lines that have not moved keep
    /// their sets and a set its pace where it still fits. Otherwise each pacing slows the lines a
    /// little and moves the next one's headways and set edges, and London's 130 lines at one merge
    /// never settle. `adopt`: take the pacing as it stands (a load's) and only note what it was
    /// paced from, each merge as full as the rates in `line_tph` make it (a load's weekend rates have no service yet).
    ///
    /// T-7313: only the lines in scope are paced. The lines at a merge share it, so its group is in scope whole or not
    /// at all; a group left out keeps its pace until an edit reaches it.
    pub(super) fn pace_merges(&mut self, adopt: bool) -> bool {
        let scope = self.scope();
        // the groups, `was`, `pace` and `hs` go by place in `ids`; `pace_in` and the sets it names go by line
        let ids = &scope.lines;
        let at = |l: u32| ids.binary_search(&l).ok();
        let mut root: Vec<usize> = (0..ids.len()).collect();
        fn top(root: &mut [usize], mut x: usize) -> usize {
            while root[x] != x {
                root[x] = root[root[x]];
                x = root[x];
            }
            x
        }
        let cap = &self.svc.cap;
        let mut met = vec![false; ids.len()];
        let merges: Vec<usize> = cap.resources_of_lines(ids.iter().copied(), false).into_iter().map(|r| r as usize).filter(|&r| cap.wire_kind(r) == 12).collect();
        for &r in &merges {
            let us = cap.users_of(r);
            let Some(first) = us.first().and_then(|u| at(u.line)) else { continue };
            for k in us.iter().filter_map(|u| at(u.line)).filter(|&k| k != first) {
                let (a, b) = (top(&mut root, first), top(&mut root, k));
                root[a] = b;
                met[k] = true;
                met[first] = true;
            }
        }
        // the groups with a full merge, by level
        let mut full: Vec<(usize, usize)> = vec![];
        for &r in &merges {
            if let Some(k) = cap.users_of(r).first().and_then(|u| at(u.line)) {
                let rho = if adopt { cap.rho_on(&self.net, r) } else { cap.rho[r] };
                for lev in self.net.slots().filter(|&lev| rho[lev] >= PACE_FULL_RHO) {
                    full.push((top(&mut root, k), lev));
                }
            }
        }
        let was: Vec<[f32; SLOTS]> = ids.iter().map(|&l| self.net.line_pace_of(l)).collect();
        let mut pace = vec![[0.0f32; SLOTS]; ids.len()];
        let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for p in (0..ids.len()).filter(|&p| met[p]) {
            let g = top(&mut root, p);
            groups.entry(g).or_default().push(p);
        }
        let n = self.net.line_count();
        let line = |p: usize| ids[p] as usize;
        self.pace_in.resize(n, [PaceIn::default(); SLOTS]);
        for lines in groups.values() {
            let g = top(&mut root, lines[0]);
            // lines are pushed in id order, so the first is the group's least
            let group = (ids[lines[0]], lines.len() as u32);
            for lev in self.net.slots() {
                let is_full = full.contains(&(g, lev));
                // (headway, the line's place, set by the player, the set it was in when last paced: NO_SET
                // when it has moved since); a count line's headway within `PACE_HOLD` of the one it
                // was last paced from, and no longer than its pace, counts as that one
                let mut hs: Vec<(f64, usize, bool, u32)> = vec![];
                for &p in lines {
                    let l = line(p);
                    let ls = &self.svc.lines[l];
                    // T-3542: a slot its hours share between rows runs no one headway to pace
                    if !self.net.line_ok(l as u32) || !ls.ok || !ls.running || ls.is_loop() || ls.is_bus() || self.net.mixed(l, lev).is_some() || self.net.daily_of(l).is_some() {
                        continue;
                    }
                    let last = self.pace_in[l][lev];
                    let c = self.net.trains_at(l, lev);
                    if let Some(a) = self.net.auto_at(l, lev) {
                        if a > 0 {
                            let h = a as f64;
                            hs.push((h, p, true, if last.h == h { last.set } else { NO_SET }));
                        }
                    } else if self.net.line_trains[l].is_some() {
                        let trip = self.drawn_trip(l)[lev];
                        if c > 0 && trip > 0.0 {
                            let h = trip / c as f64;
                            let keeps = was[p][lev] == 0.0 || h <= was[p][lev] as f64;
                            if !adopt && last.fresh && last.h > 0.0 && keeps {
                                // just paced: its headway moved with its own pacing, which is what
                                // it is now paced from
                                self.pace_in[l][lev].h = h;
                                self.pace_in[l][lev].fresh = false;
                                hs.push((h, p, false, last.set));
                            } else if !adopt && last.h > 0.0 && keeps && (h - last.h).abs() <= PACE_HOLD * last.h {
                                hs.push((last.h, p, false, last.set));
                            } else {
                                hs.push((h, p, false, NO_SET));
                            }
                        }
                    }
                }
                let h_of = |p: usize| hs.iter().find(|x| x.1 == p).map_or(0.0, |x| x.0);
                let same = lines.iter().all(|&p| {
                    let last = self.pace_in[line(p)][lev];
                    last.h == h_of(p) && last.full == is_full && last.group == group
                });
                if adopt {
                    // the sets the loaded pacing has: count lines at one pace, and a headway line
                    // whose headway is that pace
                    let mut set_of: std::collections::HashMap<u32, u32> = Default::default();
                    for x in hs.iter().filter(|x| !x.2 && was[x.1][lev] > 0.0) {
                        set_of.entry(was[x.1][lev].to_bits()).or_insert(ids[x.1]);
                    }
                    for &p in lines {
                        self.pace_in[line(p)][lev] = PaceIn { h: 0.0, full: is_full, group, set: NO_SET, fresh: false };
                    }
                    for x in &hs {
                        let key = if x.2 { (x.0 as f32).to_bits() } else { was[x.1][lev].to_bits() };
                        let set = set_of.get(&key).copied().unwrap_or(ids[x.1]);
                        self.pace_in[line(x.1)][lev] = PaceIn { h: x.0, full: is_full, group, set, fresh: false };
                    }
                }
                if adopt || same {
                    for &p in lines {
                        pace[p][lev] = was[p][lev];
                    }
                    continue;
                }
                for &p in lines {
                    self.pace_in[line(p)][lev] = PaceIn { h: 0.0, full: is_full, group, set: NO_SET, fresh: false };
                }
                hs.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut i = 0;
                while i < hs.len() {
                    let top_h = hs[i].0;
                    // a line that has not moved stays out of a set it was not in: the sets' edges
                    // stay where they were, or one line moving shifts every edge below it
                    let mut set = hs[i].3;
                    let mut j = i + 1;
                    while j < hs.len() && hs[j].0 * (1.0 + PACE_SHARE) >= top_h {
                        if hs[j].3 != NO_SET {
                            if set == NO_SET {
                                set = hs[j].3;
                            } else if set != hs[j].3 {
                                break;
                            }
                        }
                        j += 1;
                    }
                    // every count line of the set, the slowest too, a little over the longest, so a
                    // round trip drifting by a second as the others' holds move keeps them in step
                    let mut keep = if hs[i].2 { top_h } else { top_h * (1.0 + PACE_SLACK) };
                    // a set that ran one pace keeps it while every line can run it and it is
                    // within `PACE_HOLD` of the new one
                    let old = was[hs[i].1][lev] as f64;
                    if !hs[i].2 && old >= top_h && old <= keep * (1.0 + PACE_HOLD) && (i..j).all(|k| !hs[k].2 && was[hs[k].1][lev] as f64 == old) {
                        keep = old;
                    }
                    for k in i..j {
                        if !hs[k].2 && j - i > 1 {
                            pace[hs[k].1][lev] = keep as f32;
                        }
                        self.pace_in[line(hs[k].1)][lev] = PaceIn { h: hs[k].0, full: is_full, group, set: ids[hs[i].1], fresh: true };
                    }
                    i = j;
                }
                // a full merge is shared out evenly between the count lines through it: each that
                // could run more often runs the even share of what they run together, so the full
                // track's queue is not all one line's (T-2960 saw 3:39 and 7:02 for two alike)
                if is_full {
                    let count: Vec<(usize, f64)> = hs.iter().filter(|x| !x.2).map(|x| (x.1, x.0)).collect();
                    let rate: f64 = count.iter().map(|&(p, _)| self.net.line_tph[line(p)][lev] as f64).sum();
                    if count.len() > 1 && rate > 0.0 {
                        // `rate` is read after the pacing already slowed these lines, so the even
                        // headway is the one at which the lines, each no faster than its own, run
                        // that much together: the same one again on the next edit, where 3600 k / rate
                        // grew by what the lines left at their own headway ran under it (T-3252)
                        let (mut lo, mut hi) = (0.0f64, count.iter().map(|x| x.1).fold(3600.0 * count.len() as f64 / rate, f64::max));
                        for _ in 0..60 {
                            let mid = 0.5 * (lo + hi);
                            let together: f64 = count.iter().map(|&(p, h)| {
                                let own = 3600.0 / h.max(mid);
                                // a line not paced yet may run less than its own headway, for the track's sake
                                if was[p][lev] > 0.0 { own } else { own.min(self.net.line_tph[line(p)][lev] as f64) }
                            }).sum();
                            if together > rate { lo = mid } else { hi = mid }
                        }
                        let even = hi;
                        for &(p, h) in &count {
                            if h < even * (1.0 - PACE_SLACK) {
                                pace[p][lev] = pace[p][lev].max(even as f32);
                            }
                        }
                    }
                }
            }
        }
        if adopt || was == pace {
            return false;
        }
        // T-4239: a line paced otherwise runs other trains over the same round trip
        // (`running_trains`): what a settle kept it by at that level no longer holds
        self.net.settle_kept.retain(|e| at(e.0).map_or(true, |p| was[p][e.1] == pace[p][e.1]));
        self.net.line_pace.resize(n, [0.0; SLOTS]);
        for (p, new) in pace.into_iter().enumerate() {
            self.net.line_pace[line(p)] = new;
        }
        true
    }

    /// The settle is over: the paced lines' headways have moved with their own pacing (`PaceIn::fresh`).
    fn pacing_done(&mut self) {
        for &l in &self.scope().lines {
            self.pace_in[l as usize].iter_mut().for_each(|p| p.fresh = false);
        }
    }

    /// The lines `settle_counts`, `auto_counts` and `trim_auto` work on: running with trains set, not daily.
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

    /// The settle without `pace_merges`.
    pub(super) fn settle_unpaced(&mut self, full: bool) -> Vec<u32> {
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
                if !moved && (round > 0 || still) { break; }
            }
        } else {
            affected.extend(self.settle_counts(full));
        }
        // Edited lines have taken their share of full track before any counts are trimmed.
        self.settle_edited.clear();
        if auto && self.trim_auto() { affected.extend(self.settle_counts(full)); }
        for _ in 0..AUTO_ROUNDS {
            if !self.cap_counts() { break; }
            affected.extend(self.settle_counts(full));
        }
        debug_assert!(self.over_cap_counts().is_empty(), "manual counts still over cap after {AUTO_ROUNDS} rounds");
        self.cap_lines.clear();
        affected.extend(first.into_iter().filter_map(|(l, old)| (self.net.trains_of(l as usize) != old).then_some(l)));
        affected.sort_unstable(); affected.dedup(); affected
    }

    /// Whether a resource this full (`Capacity::rho`) is asked for more than it carries, past what a cut's rounding leaves.
    fn over_full(rho: f64) -> bool {
        rho > 2.0 - FULL_RHO
    }

    /// T-7499: no line starts a settle on over-full track, whose queue would lengthen the round trip its trains are
    /// counted from: the rates there are cut to what it carries, in proportion (`Capacity::fill`). Returns the lines it moved.
    fn cut_to_capacity(&mut self) -> Vec<u32> {
        let ids: Vec<u32> = self.scope().lines.iter().copied().filter(|&l| self.settled_line(l as usize)).collect();
        let worst = self.svc.cap.bottlenecks_of(self.net.line_count(), &ids);
        let over: [bool; SLOTS] = std::array::from_fn(|lev| ids.iter().any(|&l| Self::over_full(worst[l as usize][lev].0)));
        if !over.contains(&true) { return vec![]; }
        let was = self.rates_of(&ids);
        self.fill_rates(&ids, &over);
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

    pub(crate) fn count_caps(&self, l: usize, rows: &[(usize, Vec<usize>)], most: &[(f64, u32); SLOTS], paired: &[(f64, u32); SLOTS]) -> Vec<Option<(u32, u32)>> {
        let trip = self.drawn_trip(l);
        let halves = self.svc.lines[l].paired();
        rows.iter().map(|(_, slots)| slots.iter().filter_map(|&s| {
            let (tph, r) = if paired[s].1 != u32::MAX { paired[s] } else { most[s] };
            if r == u32::MAX { return None; }
            train_cap(halves, trip[s], Self::limit_s(tph)).map(|n| (n, r))
        }).min()).collect()
    }

    /// A line on train counts with more than one train in some row, which a cap can hold (one train always fits).
    fn capped_line(&self, l: usize) -> bool {
        self.net.line_auto[l].is_none() && self.settled_line(l)
            && self.net.trains_of(l).is_some_and(|t| ROW_PLACES[self.net.rows(l) - ROWS_MIN].iter().any(|&k| t[k] > 1))
    }

    /// Of `cap_lines`, those with more trains than their own track takes, and the counts it takes.
    fn over_cap_counts(&self) -> Vec<(usize, [u32; 5])> {
        let scope = self.scope();
        self.cap_lines.iter().map(|&l| l as usize).filter(|&l| scope.on.get(l) == Some(&true) && self.capped_line(l)).filter_map(|l| {
            let own = |lone: bool| self.svc.cap.line_own_limits(&self.net, l as u32, lone);
            let most = own(true);
            let paired = if self.lone_level(l) { own(false) } else { most };
            let rows = self.net.row_slots(l);
            let old = self.net.trains_of(l)?;
            let mut counts = old;
            for ((k, _), cap) in rows.iter().zip(self.count_caps(l, &rows, &most, &paired)) {
                if let Some((n, _)) = cap { counts[*k] = old[*k].min(n); }
            }
            (counts != old).then_some((l, counts))
        }).collect()
    }

    fn cap_counts(&mut self) -> bool {
        let changes = self.over_cap_counts();
        if changes.is_empty() { return false; }
        for (l, counts) in changes {
            self.net.set_trains_of(l, Some(counts));
        }
        self.counts_lowered = true;
        true
    }

    /// Per row, the most trains each count line sharing track with the lines `edited` (but not one of them) can have
    /// with the other lines as they run, in line order.
    pub(super) fn shared_caps_of(&self, edited: &[ScheduleBefore]) -> Vec<(u32, Vec<Option<(u32, u32)>>)> {
        let ids: Vec<u32> = edited.iter().map(|s| s.line).collect();
        let near = self.sharing_closure(&ids);
        let lines: Vec<usize> = near.lines.iter().filter(|l| ids.binary_search(l).is_err()).map(|&l| l as usize).filter(|&l| self.capped_line(l)).collect();
        if lines.is_empty() { return vec![]; }
        let most = self.svc.cap.line_limits(&self.net);
        let lone: Vec<u32> = lines.iter().filter(|&&l| self.lone_level(l)).map(|&l| l as u32).collect();
        let paired = (!lone.is_empty()).then(|| self.svc.cap.line_limits_of(&self.net, false, &lone));
        lines.into_iter().map(|l| {
            let tight = paired.as_ref().filter(|_| self.lone_level(l)).unwrap_or(&most);
            (l as u32, self.count_caps(l, &self.net.row_slots(l), &most[l], &tight[l]))
        }).collect()
    }

    /// The first line outside `edited` left with more trains in a row than it can have there, where that cap fell from
    /// `before`'s (`shared_caps_of`), and the resource that sets it. A line already over a cap that holds refuses nothing.
    pub(super) fn cap_fell_below(&self, before: &[(u32, Vec<Option<(u32, u32)>>)], edited: &[ScheduleBefore]) -> Option<(u32, u32)> {
        self.shared_caps_of(edited).into_iter().find_map(|(l, caps)| {
            let was = before.binary_search_by_key(&l, |b| b.0).ok().map(|i| &before[i].1);
            let trains = self.net.trains_of(l as usize)?;
            self.net.row_slots(l as usize).into_iter().zip(caps).enumerate().find_map(|(row, ((k, _), cap))| {
                let (n, r) = cap?;
                let old = was.and_then(|w| *w.get(row)?);
                (trains[k] > n && old.is_none_or(|(o, _)| n < o)).then_some((l, r))
            })
        })
    }

    /// T-625: each headway line's counts, the fewest trains that keep its headway over the round
    /// trip as it stands, with no track-limit clamp. `last`: no further rounds follow, so only counts
    /// that come down are taken (a count that keeps rising round after round is on shared track that
    /// fills up).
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
            let mut counts = old;
            for (k, slots) in self.net.row_slots(l).into_iter().filter(|(k, _)| !keep[*k]) {
                // T-3542: a row over several slots takes the most any of them needs
                let want = slots.iter().map(|&lev| {
                    let slack = if timed[l][lev] { 1.0 } else { AUTO_SLACK };
                    fleet_for(trip[lev], each, auto[k], slack)
                }).max().unwrap_or(0);
                if want < old[k] || !last { counts[k] = want; }
            }
            if counts != old {
                self.net.set_trains_of(l, Some(counts));
                moved = true;
            }
        }
        moved
    }

    /// T-625: drop from each headway line the whole trains that wait at the ends because the track
    /// they use is full, trimming to the whole trains that fit plus any part train (`ceil(fit / each) * each`)
    /// so shorter headways below the limit never give fewer trains (T-7137). Track exact daily trains
    /// alone overfill keeps them, held out of service (T-752).
    fn trim_auto(&mut self) -> bool {
        let lines: Vec<u32> = self.scope().lines.iter().copied().filter(|&l| self.net.line_auto[l as usize].is_some() && self.settled_line(l as usize)).collect();
        let mut trimmed = false;
        let worst = self.svc.cap.bottlenecks_of(self.net.line_count(), &lines);
        for l in lines.into_iter().map(|l| l as usize) {
            let Some(mut counts) = self.net.trains_of(l) else { continue };
            let empty = match self.switching { Some((s, e)) if s == l as u32 => e, Some(_) | None => [true; 5] };
            let trip = self.drawn_trip(l);
            let each = if self.svc.lines[l].paired() { 2 } else { 1 };
            for (k, slots) in self.net.row_slots(l).into_iter().filter(|(k, _)| empty[*k]) {
                // T-3542: a row over several slots keeps what its busiest needs (none trimmed where
                // its track is over full)
                let n = counts[k];
                let keep = slots.iter().map(|&lev| {
                    if Self::over_full(worst[l][lev].0) { return n; }
                    let fit = self.svc.lines[l].busy_trains(&self.net, l, lev, trip[lev], self.net.line_tph[l][lev] as f64);
                    if self.net.running_trains(l, lev, trip[lev]) - fit <= 1e-4 { return n; }
                    n.min(each * (fit / each as f64 - 1e-6).ceil().max(0.0) as u32)
                }).max().unwrap_or(n);
                if keep < n { counts[k] = keep; trimmed = true; }
            }
            self.net.set_trains_of(l, Some(counts));
        }
        trimmed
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
        let ls = self.svc.lines.get(l);
        let c = self.net.weekend_places_by(l, |slots, h| {
            // a loop's two directions each keep the headway with half its trains (T-798); a row
            // over several slots takes the most any of them needs (T-3542)
            let ls = ls?;
            let each = if ls.paired() { 2 } else { 1 };
            Some(slots.iter().map(|&lev| fleet_for(ls.round_trip[lev], each, h, AUTO_SLACK)).max().unwrap_or(0))
        })?;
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
        match (self.net.rest_solved && self.net.line_tph_rest.len() == self.net.line_count(), lone) {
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
        }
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

    /// T-7462: a load's weekends: the daily timetables' rates set, as `sync_daily_rates` sets the weekdays', since a later
    /// settle sets only those in its scope; and what the saved weekend pacing goes with, noted as `pace_merges(true)` does for the weekdays'
    /// (`pace_in_rest`): on the weekend trains (`own`), rates and pace, over the weekdays' service, whose round trips and
    /// merge crossings weekends run too. Read before any edit moves a headway, or the edit would count as already paced for.
    fn note_weekend_pace(&mut self, own: &[(usize, [u32; 5])]) {
        let pace: Vec<_> = (0..self.net.line_count() as u32).map(|l| self.net.line_pace_rest_of(l)).collect();
        let week = self.swap_in_weekend(own);
        let week_pace = std::mem::replace(&mut self.net.line_pace, pace);
        let week_pace_in = std::mem::take(&mut self.pace_in);
        std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
        self.set_daily_weekend(0..self.net.line_count() as u32);
        self.pace_merges(true);
        std::mem::swap(&mut self.net.line_tph, &mut self.net.line_tph_rest);
        self.pace_in_rest = std::mem::replace(&mut self.pace_in, week_pace_in);
        self.net.line_pace = week_pace;
        self.put_back_weekdays(week);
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

    // Older saves sized weekend rates on a different round trip from the one drawn, or past what the track carries.
    pub(crate) fn stale_weekend_lines(&self) -> Vec<u32> {
        if !self.net.rest_solved { return vec![]; }
        let most = self.weekend_limits(true);
        // A saved cycle can stop outside both swing bounds. End waits are rebuilt on load,
        // so the same held rate can have a different trip before the first edit.
        let kept: std::collections::HashSet<_> = self.net.settle_kept_rest.iter()
            .map(|&(id, lev, rate, _, _)| (id, lev, rate)).collect();
        (0..self.net.line_count()).filter(|&l| self.settled_line(l)).filter_map(|l| {
            if self.net.slots().any(|lev| Self::over_full(self.net.line_tph_on(l, WEEKEND, lev) as f64 / most[l][lev].0)) { return Some(l as u32); }
            let counts = self.net.count_fleet(l, WEEKEND)?;
            let trip = self.drawn_trip(l);
            let paired = self.svc.lines[l].paired();
            self.net.slots().any(|lev| {
                let count = if paired { paired_count(counts[lev]) } else { counts[lev] } as f64;
                let rate = self.net.line_tph_on(l, WEEKEND, lev);
                let (near, wide) = Swing::bounds(count, false);
                (rate as f64 * trip[lev] / 3600.0 - count).abs() > near.max(wide)
                    && !kept.contains(&(l as u32, lev, rate.to_bits()))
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

    /// T-7462: only the lines in scope are read and set. Every line is where the weekend service is made (the first line
    /// with weekends of its own, the first settle after a load) and where the last such line goes.
    pub(super) fn settle_weekend_with(&mut self, full: bool, resolve: &[u32]) -> Vec<u32> {
        let n = self.net.line_count();
        let every = 0..n as u32;
        let scope = self.scope();
        // a line anywhere with weekends of its own keeps them settled apart
        let any = scope.lines.iter().any(|&l| self.sets_weekend(l)) || self.net.rest_solved && every.clone().any(|l| self.sets_weekend(l));
        if !any && !self.net.rest_solved {
            self.svc_rest = None;
            return vec![];
        }
        if any && self.weekend_as_saved {
            self.note_weekend_pace(&self.weekend_own());
            return vec![];
        }
        let before = (self.net.line_tph_rest.clone(), self.net.rest_solved);
        // the weekend service as the last weekend settle and the edits since left it; at first
        // (or after a load) the weekdays' worked out again on the weekend rates below
        let kept = self.svc_rest.take().filter(|_| any && before.1);
        let fresh = kept.is_none();
        let walk: Vec<u32> = if fresh { every.collect() } else { scope.lines.clone() };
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
                self.even_loops(&walk);
                self.trains_from_counts(&walk);
            }
            // T-3584: lines sharing track are paced on the weekends' headways too, from the weekends' own
            // pacing (a save's as its load noted it), at first from the weekdays'
            let (pace, pace_in) = if before.1 {
                let pace = (0..n as u32).map(|l| self.net.line_pace_rest_of(l)).collect();
                (pace, std::mem::take(&mut self.pace_in_rest))
            } else {
                (self.net.line_pace.clone(), self.pace_in.clone())
            };
            let (week_pace, week_pace_in) = (std::mem::replace(&mut self.net.line_pace, pace), std::mem::replace(&mut self.pace_in, pace_in));
            self.settle_edited = std::mem::take(&mut self.settle_edited_rest);
            self.settle_reshare = std::mem::take(&mut self.settle_reshare_rest);
            self.cut_to_capacity();
            self.settle_counts(full);
            self.settle_edited.clear();
            for _ in 0..PACE_ROUNDS {
                if !self.pace_merges(false) {
                    break;
                }
                self.settle_counts(full);
            }
            self.pacing_done();
            self.net.line_pace_rest = std::mem::replace(&mut self.net.line_pace, week_pace);
            self.pace_in_rest = std::mem::replace(&mut self.pace_in, week_pace_in);
            self.net.line_tph_rest.clone_from(&self.net.line_tph);
            // a loop's counts set by hand were made even (as its weekday counts are), which it keeps
            let even: Vec<(usize, [u32; 5])> = own.iter().filter(|&&(l, _)| self.net.line_weekend[l].counts.is_some()).filter_map(|&(l, _)| self.net.trains_of(l).map(|t| (l, t))).collect();
            self.net.settle_kept_rest = std::mem::replace(&mut self.net.settle_kept, week_kept);
            self.put_back_weekdays(week);
            for (l, t) in even {
                let (m, x) = unplace(t);
                self.net.line_weekend[l].counts = Some(m);
                self.net.line_x[l].weekend_counts = x;
            }
            self.net.line_tph = week_tph;
            self.net.rates_settled = settled;
            let mut service = self.svc_week.take().unwrap();
            std::mem::swap(&mut self.svc, &mut service);
            self.svc_rest = Some(service);
            self.net.rest_solved = true;
        }
        let on = |l: usize, t: &[[f32; SLOTS]], s: bool| if s { t.get(l).copied() } else { self.net.line_tph.get(l).copied() };
        let moved: Vec<u32> = walk.into_iter().filter(|&l| on(l as usize, &before.0, before.1) != on(l as usize, &self.net.line_tph_rest, self.net.rest_solved)).collect();
        // their weekend departures are drawn again
        self.svc.note_changed(&moved);
        moved
    }

    fn fill_rates(&mut self, ids: &[u32], active: &[bool; SLOTS]) {
        for lev in (0..SLOTS).filter(|&lev| active[lev]) {
            let want: Vec<(u32, f64)> = ids.iter().map(|&id| (id, self.net.line_tph[id as usize][lev] as f64)).collect();
            for (&id, got) in ids.iter().zip(self.svc.cap.fill(&self.net, &want, lev)) {
                self.net.line_tph[id as usize][lev] = got as f32;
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
        if !self.settle_reshare.is_empty() {
            #[cfg(test)]
            let mut t_rs = crate::track::scans::start();
            let seeds = std::mem::take(&mut self.settle_reshare);
            self.reshare_full(&ids, &seeds, &mut affected);
            #[cfg(test)]
            crate::track::scans::lap(&mut t_rs, "sc.reshare_full");
        }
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
            let worst = self.svc.cap.bottlenecks_of(self.net.line_count(), &ids);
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
                    let sign = if short >= SETTLED { 1 } else if short <= -SETTLED { -1 } else { 0 };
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
                    // T-3482: a line the edit changed has no share yet until its rate stops moving.
                    let edited = self.settle_edited.binary_search_by_key(&id, |e| e.0).is_ok_and(|k| self.settle_edited[k].1[lev]) && last_rates.as_ref().map_or(true, |p| (rates[j][lev] - p[j][lev]).abs() > EDITED_SETTLED_TPH);
                    let held = short > 0.0 && on_full && !edited;
                    let sw = &swings[j][lev];
                    let left = (id, lev, rates[j][lev].to_bits(), trips[j][lev].to_bits(), self.net.kept_key(id as usize, lev));
                    keep[j][lev] = (sw.near_turns >= SWING_TURNS && short > 0.0) || sw.held || self.net.settle_kept.contains(&left);
                    // T-1787: on an edit a settled line is left as it is, not probed and stepped
                    // with the rest of its level: on shared track each line moved re-times its
                    // neighbours. A held line is stepped, as the fill shares full track by what each
                    // fleet would run.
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
                self.fill_rates(&ids, &active);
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
            // T-517: no track carries more trains than its capacity; a fleet's surplus waits at the ends
            #[cfg(test)]
            let mut tr = crate::track::scans::start();
            self.fill_rates(&ids, &active);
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

    /// T-3655: a line the edit gave other trains or another headway (`seeds`) on full track takes
    /// its share there from its new fleet, at once. Held (T-517), it would keep the rate it came
    /// with however its fleet changed, and a damped step from the old shares races its neighbours
    /// to whichever steps first. So it and every line on full track with it, and on full track
    /// with those in turn, run what their fleets would over their round trips as they stand, and
    /// one fill cuts them together, the rest keeping their rates (`Capacity::fill`): the share
    /// follows the fleets on that track, not the rates they came with. A line the share leaves off
    /// its fleet and not held (track it freed, a round trip that moved) joins them, as does track
    /// the share filled, and the fill is made again, up to `RESHARE_PASSES` times. Lines left near
    /// their fleets are settled under them (below); anything else the settle's steps take.
    fn reshare_full(&mut self, ids: &[u32], seeds: &[(u32, [bool; SLOTS])], affected: &mut Vec<u32>) {
        // (each list below is by place in `ids`)
        let n = ids.len();
        let at = |l: u32| ids.binary_search(&l).ok();
        let mut group = vec![[false; SLOTS]; n];
        // per line and level, the rate it started the last fill at and its fleet's rate then, and
        // whether that fill cut it
        let mut last: Vec<[Option<(f64, f64)>; SLOTS]> = vec![[None; SLOTS]; n];
        let mut cut = vec![[false; SLOTS]; n];
        // per line and level, uncut: the most it ran under its fleet's rate, and whether its
        // shortfall turned (a round trip that jumps as a hold comes and goes)
        let mut under: Vec<[Option<f64>; SLOTS]> = vec![[None; SLOTS]; n];
        let mut turned = vec![[0u8; SLOTS]; n];
        for pass in 0..=RESHARE_PASSES {
            let worst = self.svc.cap.bottlenecks_of(self.net.line_count(), ids);
            let shared: [bool; SLOTS] = std::array::from_fn(|lev| group.iter().any(|g| g[lev]));
            // as `settle_counts` keeps it (T-1283)
            let kept = |w: &TrackWorld, i: usize, lev: usize, trip: f64| w.net.settle_kept.contains(&(i as u32, lev, w.net.line_tph[i][lev].to_bits(), trip.to_bits(), w.net.kept_key(i, lev)));
            let mut new = vec![[false; SLOTS]; n];
            // what each line could run with the others' rates as they stand (T-679)
            let most = if pass == 0 { self.svc.cap.line_limits_of(&self.net, true, &seeds.iter().map(|e| e.0).collect::<Vec<_>>()) } else { vec![] };
            for (j, &id) in ids.iter().enumerate() {
                let i = id as usize;
                let trip = self.drawn_trip(i);
                for lev in self.net.slots() {
                    let short = self.net.running_trains(i, lev, trip[lev]) - self.net.line_tph[i][lev] as f64 * trip[lev] / 3600.0;
                    let full = self.on_full_track(&worst, id, lev);
                    new[j][lev] = if pass == 0 {
                        // on full track, or a fleet that would fill it
                        let fleet = || if trip[lev] > 0.0 { self.net.running_trains(i, lev, trip[lev]) * 3600.0 / trip[lev] } else { 0.0 };
                        seeds.binary_search_by_key(&id, |e| e.0).is_ok_and(|k| seeds[k].1[lev]) && (full || fleet() > most[i][lev].0)
                    } else {
                        // it would be stepped: off its fleet and not held, at a level shared out
                        shared[lev] && short.abs() >= SETTLED.max((RESHARE_CLOSE * self.net.running_trains(i, lev, trip[lev])).min(RESHARE_NEAR)) && !(short > 0.0 && full) && !kept(self, i, lev, trip[lev])
                    };
                }
            }
            if pass == RESHARE_PASSES || (pass == 0 && !new.iter().flatten().any(|&x| x)) {
                break;
            }
            // the lines on full track with the new ones or the group join them, and those on full
            // track with them in turn
            let cap = &self.svc.cap;
            let mut joined: Vec<u32> = (0..n).filter(|&j| new[j].contains(&true) || group[j].contains(&true)).map(|j| ids[j]).collect();
            while !joined.is_empty() {
                let mut more = vec![];
                for r in cap.resources_of_lines(joined.into_iter(), false).into_iter().map(|r| r as usize).filter(|&r| cap.limits(r)) {
                    let us = cap.users_of(r);
                    for lev in self.net.slots().filter(|&lev| cap.rho[r][lev] >= FULL_RHO) {
                        let on: Vec<usize> = us.iter().filter(|u| cap.caps(r, u)).filter_map(|u| at(u.line)).collect();
                        if !on.iter().any(|&j| new[j][lev] || group[j][lev]) { continue; }
                        for j in on.into_iter().filter(|&j| !group[j][lev] && !new[j][lev]) {
                            let i = ids[j] as usize;
                            if self.on_full_track(&worst, ids[j], lev) && !kept(self, i, lev, self.drawn_trip(i)[lev]) {
                                more.push((j, lev));
                            }
                        }
                    }
                }
                joined = more.iter().map(|m| ids[m.0]).collect();
                for (j, lev) in more { new[j][lev] = true; }
            }
            if !new.iter().flatten().any(|&x| x) {
                break;
            }
            let mut levels = [false; SLOTS];
            for j in 0..n {
                for lev in 0..SLOTS {
                    if new[j][lev] { group[j][lev] = true; levels[lev] = true; }
                }
            }
            let was = self.rates_of(ids);
            for lev in (0..SLOTS).filter(|&lev| levels[lev]) {
                let places: Vec<usize> = (0..n).filter(|&j| group[j][lev]).collect();
                let want: Vec<(u32, f64)> = places.iter().map(|&j| {
                    let i = ids[j] as usize;
                    let trip = self.drawn_trip(i)[lev];
                    let fleet = if self.net.trains_in(i, lev) == 0.0 || trip <= 0.0 { 0.0 } else { self.net.running_trains(i, lev, trip) * 3600.0 / trip };
                    let x = self.net.line_tph[i][lev] as f64;
                    // a line the last fill left at its fleet's rate: the rate its fleet runs at the
                    // round trip that rate gives (a round trip moving with the rate, through its
                    // holds, swings a plain repeat about it), by the secant of the last two; where
                    // its shortfall turned, by that secant where they are far apart (`RESHARE_STALE`:
                    // from a stale start, a held share a load left, halving crawls), else halfway
                    // between them (a hold's jump, where no rate fits, stalls the secant on one side)
                    let mut tph = fleet;
                    if let Some((px, pg)) = last[j][lev].filter(|_| !cut[j][lev]) {
                        if fleet > x { under[j][lev] = Some(under[j][lev].map_or(x, |u| u.max(x))); }
                        if (fleet - x) * (pg - px) < 0.0 {
                            if (x - px).abs() <= RESHARE_BRACKET * x { turned[j][lev] += 1; }
                            tph = if (x - px).abs() > RESHARE_STALE * x.max(px) {
                                x + (fleet - x) * (x - px) / ((x - px) - (fleet - pg))
                            } else {
                                0.5 * (x + px)
                            };
                        } else if (x - px).abs() > 1e-9 {
                            let s = ((fleet - pg) / (x - px)).clamp(-4.0, 0.8);
                            tph = (x + (fleet - x) / (1.0 - s)).max(0.0);
                        }
                    }
                    last[j][lev] = Some((x, fleet));
                    (ids[j], tph)
                }).collect();
                for ((j, &(id, w)), got) in places.into_iter().zip(&want).zip(self.svc.cap.fill(&self.net, &want, lev)) {
                    self.net.line_tph[id as usize][lev] = got as f32;
                    cut[j][lev] = got < w;
                }
            }
            // only the lines whose rates the fill moved: a resource none of them uses solves as it
            // did (the same service to the bit as updating every line, at a fraction of the time)
            let moved = self.moved_from(ids, &was);
            let d = self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[], &[])));
            SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
            affected.extend(d.recomputed);
        }
        // what the passes leave off its fleet at a level shared out: one over it is taken under it
        // (to the most it ran under it, or a little under it), which only shortens round trips
        // (less on the track), so every line there ends at or under its fleet; one within
        // `RESHARE_NEAR` trains under it stays there, as `settle_counts` keeps a line that swings
        // (T-1283), or within `RESHARE_JUMP` where its shortfall turned: a round trip that jumps as
        // a hold comes and goes has no rate that fits it exactly, and a step would step every line
        // of the level, each on its full track with the rest.
        let levels: [bool; SLOTS] = std::array::from_fn(|lev| group.iter().any(|g| g[lev]));
        if !levels.contains(&true) { return; }
        let off = |w: &TrackWorld, worst: &[[(f64, u32); SLOTS]], i: usize, lev: usize| -> Option<(f64, f64)> {
            let t = w.drawn_trip(i)[lev];
            let short = w.net.running_trains(i, lev, t) - w.net.line_tph[i][lev] as f64 * t / 3600.0;
            let kept = w.net.settle_kept.contains(&(i as u32, lev, w.net.line_tph[i][lev].to_bits(), t.to_bits(), w.net.kept_key(i, lev)));
            (levels[lev] && short.abs() >= SETTLED && !(short > 0.0 && w.on_full_track(worst, i as u32, lev)) && !kept).then_some((short, t))
        };
        // (a few times: a round trip can still grow a little as others' rates fall, through the
        // order they meet in)
        for _ in 0..RESHARE_LOWER {
            let worst = self.svc.cap.bottlenecks_of(self.net.line_count(), ids);
            let was = self.rates_of(ids);
            let mut lowered = false;
            for (j, &id) in ids.iter().enumerate() {
                let i = id as usize;
                for lev in self.net.slots() {
                    if let Some((_, t)) = off(self, &worst, i, lev).filter(|x| x.0 < 0.0 && x.1 > 0.0) {
                        let x = self.net.line_tph[i][lev] as f64;
                        let at = ((self.net.running_trains(i, lev, t) - RESHARE_UNDER) * 3600.0 / t).max(0.0);
                        self.net.line_tph[i][lev] = under[j][lev].filter(|&u| u < x && u > at).unwrap_or(at) as f32;
                        lowered = true;
                    }
                }
            }
            if !lowered { break; }
            let moved = self.moved_from(ids, &was);
            let d = self.svc.update_scoped(&self.net, &[], &moved, true, Some((&[], &[], &[])));
            SETTLE_UPDATES.with(|c| c.set(c.get() + 1));
            affected.extend(d.recomputed);
        }
        let worst = self.svc.cap.bottlenecks_of(self.net.line_count(), ids);
        for (j, &id) in ids.iter().enumerate() {
            let i = id as usize;
            for lev in self.net.slots() {
                if let Some((_, t)) = off(self, &worst, i, lev).filter(|x| x.0 > 0.0 && x.0 < if turned[j][lev] >= SWING_TURNS { RESHARE_JUMP } else { RESHARE_NEAR }) {
                    self.net.settle_kept.push((id, lev, self.net.line_tph[i][lev].to_bits(), t.to_bits(), self.net.kept_key(i, lev)));
                }
            }
        }
    }
}

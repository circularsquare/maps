//! Each train its own timetable (T-3346 stage 2, notes/T-3346.md). The capacity pass gives every
//! train of a run in a slot the same holds: the mean wait at each passing station (`overtake`, kind
//! 13) and the mean following loss behind a slower line it is timetabled with
//! (`capacity::follow_best`, kind 11). Here the timetable is worked out train by train, against
//! the other line's trains as they run:
//!
//! - a slower train at a passing station waits for exactly the faster trains that would catch it
//!   before its next one (`overtake::train_waits`);
//! - a faster train with nowhere to pass is timed behind the slower train ahead of it, running
//!   slower from where it would otherwise come within the spacing of it (`follow_one`).
//!
//! A run keeps at most `MAX_VARS` variants per slot, and each weekday departure names one by its
//! place in the day (`Run::pattern`, read only through `Service::run_deps` into `Trip::var`).
//! Weekend departures of a line with its own weekends run the slot's timetable, and a pair of lines
//! only one of which has its own weekends is not timed. Demand, round trips and fleets keep the
//! means; a train that waited longer stands less at its last stop (`LineSvc::trip_len_var`).
//! Variants are derived, never saved, and worked out again after every edit has settled and its
//! departures are placed (`retime`), for the clusters of lines timed together whose inputs moved.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::rc::Rc;

use super::capacity::{FOLLOW_PASSING, FOLLOW_TIMED};
use super::net::Network;
use super::overtake::{self, Pass, PASS_CLEAR_S};
use super::params::*;
use super::profile::{self, Hold, Profile};
use super::moves::{self, Move, Moves, Pair, Train};
use super::service::{TimingKey, hold_plan, lattice_deps, lattice_deps_local, lattice_deps_local_moved, lattice_deps_moved, profile_with_plan, Cal, Dep, Lattice, LineSvc, Service, Variant, HANDOVER_MAX_S, HANDOVER_TOL_S, NO_PLACE};

/// Variants per run and slot, besides the slot's own timetable: all a trip's `var` (a byte) can name. Merging past it makes
/// trains wait where nothing passes them, so it is as high as it goes.
pub const MAX_VARS: usize = u8::MAX as usize;
/// The numbers a trip's profile index keeps per (line, run, slot): every `Trip::var`, a byte
/// (`((line * 2 + run) * SLOTS + slot) * PROFILE_VARS + var`). The index only names a profile; `profile_meta` holds
/// no more rows than a line has.
pub const PROFILE_VARS: usize = 1 << u8::BITS;
const _: () = assert!(MAX_VARS < PROFILE_VARS);
/// T-3929: the least a faster train that caught a slower one before the first passing station
/// reaches it after the slower one (s): about a 400 m train's length at line speed, so the slower
/// one is off the running line. (The plan's `PASS_CLEAR_S` there would hold every such train for
/// the share of its averaged loss the slot spreads past that station.)
const LEAD_IN_CLEAR_S: f64 = 10.0;
/// T-3931: how late at an end a train may be before its line stands a headway more there (s): under
/// the 1 s a train ready after a departure still takes it (`service::HANDOVER_TOL_S`).
const END_TOL_S: f64 = 0.5;
/// T-8683: a count line stands at most one whole gap at its ends for every this many of its trains. Each gap takes a
/// train out of running, so a short line would run far less often for one late train.
const TRAINS_PER_END_GAP: u32 = 10;
/// T-8089: how long after a faster train passes a slower one leaves where its line is short of time (s). Above the half
/// second `step` rounds down to no wait, so the slower one always leaves behind it.
const LATE_LEAD_S: f64 = 1.0;
/// Waits and losses are rounded up to whole steps of this (s) before variants are told apart.
pub(crate) const STEP_S: f64 = 2.0;
const DAY: f64 = 86400.0;
/// The weekday the variants are worked out on (local day number; any day, every day around it
/// taken as a weekday).
pub(crate) const DAY_REF: i64 = 10;
/// How far around the reference day the other line's trains are worked out (s): a run, a stand
/// and a headway either side.
const AROUND_S: f64 = 10.0 * 3600.0;

mod group;
pub use group::GroupKey;

/// By line, then by run and what each was built from.
pub type Memo = HashMap<u32, HashMap<(u8, Vec<u64>), std::sync::Arc<Profile>>>;
type Plans = HashMap<(u32, u8, Vec<u64>), Rc<profile::HoldPlan>>;

/// Profiles built this time, and those built last time to take again (`Service::timing_memo`).
struct Built {
    old: Memo,
    new: Memo,
    /// Each run's departures, worked out once for this retime (T-4449): the lattices are fixed
    /// through it, and each of the three passes asks for them again.
    around: HashMap<(u32, u8), Rc<Vec<Dep>>>,
    /// Each line's moves (T-4544), fixed through the retime as the lattices are.
    moves: Vec<Moves>,
    days: HashMap<(u32, u8), Rc<Vec<Vec<(f64, f64, u32)>>>>,
    /// Each run's stand lost to moves per weekday departure, as `days` lays them out (T-4546).
    lost: HashMap<(u32, u8), Rc<Vec<Vec<f64>>>>,
    /// The pairs of trains timed directly with each other, by the line whose timetable is worked out against the other's (T-4548).
    pairs: HashMap<u32, Vec<Pair>>,
    /// Set for `spaced_pairs`' trial, which only finds the pairs a move takes along.
    trial: bool,
    /// What each run's holds do on its hops, once for all the timetables built with them.
    plans: Plans,
    /// Per run, the parts of those plans the holds have in common.
    plan_memos: HashMap<(u32, u8, Vec<u64>), profile::PlanMemo>,
}

impl Built {
    fn around(&mut self, lat: &Lattice, l: u32, r: usize) -> Rc<Vec<Dep>> {
        let mv = self.moves.get(l as usize).cloned().unwrap_or_default();
        self.around.entry((l, r as u8)).or_insert_with(|| Rc::new(around(lat, &mv, r))).clone()
    }

    /// `day_deps` of every slot.
    fn days(&mut self, lat: &Lattice, l: u32, r: usize) -> Rc<Vec<Vec<(f64, f64, u32)>>> {
        let mv = self.moves.get(l as usize).cloned().unwrap_or_default();
        self.days.entry((l, r as u8)).or_insert_with(|| Rc::new(day_deps(lat, &mv, r))).clone()
    }

    /// `train_lost` of every slot.
    fn lost(&mut self, svc: &Service, lat: &Lattice, l: u32, r: usize) -> Rc<Vec<Vec<f64>>> {
        let mv = self.moves.get(l as usize).cloned().unwrap_or_default();
        self.lost.entry((l, r as u8)).or_insert_with(|| Rc::new(train_lost(svc, lat, &mv, l as usize, r))).clone()
    }

    /// `profile_with`, or the same profile built before: by line, run, its free run (a rebuilt run
    /// differs there), the line's dwell and turnaround, and the holds.
    fn prof(&mut self, ls: &LineSvc, l: u32, r: usize, stop_holds: &[f64], holds: &[Hold]) -> std::sync::Arc<Profile> {
        let run = &ls.runs[r];
        let mut key: Vec<u64> = vec![run.free.duration.to_bits(), run.len.to_bits(), run.free.phases.len() as u64, ls.stand.dwell_s.to_bits(), ls.stand.terminus_s.to_bits()];
        key.push(fold(run.stand_words()));
        key.extend(stop_holds.iter().map(|x| x.to_bits()));
        key.push(u64::MAX);
        key.extend(holds.iter().flat_map(|h| [h.s.to_bits(), h.delay.to_bits(), h.span.to_bits()]));
        let k = (r as u8, key);
        let new = self.new.entry(l).or_default();
        if let Some(p) = new.get(&k) {
            return p.clone();
        }
        let p = match self.old.get_mut(&l).and_then(|m| m.remove(&k)) {
            Some(p) => p,
            None => {
                // the holds' part of a timetable reads the run and the holds only (not the stops' standing)
                let mut pk: Vec<u64> = vec![run.free.duration.to_bits(), run.len.to_bits(), run.free.phases.len() as u64];
                pk.extend(holds.iter().flat_map(|h| [h.s.to_bits(), h.delay.to_bits(), h.span.to_bits()]));
                let memo = self.plan_memos.entry((l, r as u8, pk[..3].to_vec())).or_default();
                let plan = self.plans.entry((l, r as u8, pk)).or_insert_with(|| Rc::new(hold_plan(run, holds, memo))).clone();
                std::sync::Arc::new(profile_with_plan(ls.stand, run, stop_holds, &plan))
            }
        };
        new.insert(k, p.clone());
        p
    }
}

/// One run's variants in one slot, and its pattern.
struct Timed {
    line: u32,
    run: usize,
    lev: usize,
    vars: Vec<Variant>,
    pattern: Vec<(u32, u8)>,
}

/// A line's pattern with every day around the reference day a weekday: what the variants are
/// worked out on.
fn weekday(lat: &Lattice) -> Lattice {
    Lattice { cal: Cal::all(DAY_REF, WEEKDAYS), ..lat.clone() }
}

/// Lines `retime` times together: those joined through a wait at a passing station or a following
/// loss (owners, users and the plan's lines), and those resources in their order. Each cluster's
/// variants are worked out from its own lines alone.
struct Cluster {
    lines: Vec<u32>,
    res: Vec<usize>,
}

/// Whether line `l`'s trains are timed one by one against other lines' (`clusters`). A line that isn't has only its slots'
/// own timetables, whatever departures it has.
pub(crate) fn timed_together(svc: &Service, l: u32) -> bool {
    clusters(svc).iter().any(|c| c.lines.contains(&l))
}

fn clusters(svc: &Service) -> Vec<Cluster> {
    let cap = &svc.cap;
    let n = svc.lines.len();
    let mut up: Vec<usize> = (0..n).collect();
    fn root(up: &mut [usize], mut x: usize) -> usize {
        while up[x] != x {
            up[x] = up[up[x]];
            x = up[x];
        }
        x
    }
    let mut res = vec![];
    let mut on = vec![false; n];
    for r in (0..cap.res.len()).filter(|&r| cap.wait_point(r).is_some() || cap.is_follow(r)) {
        let mut ls: Vec<usize> = cap.users_of(r).iter().map(|u| u.line as usize).collect();
        ls.extend(cap.wait_point(r).map(|(f, _)| f as usize));
        ls.extend(cap.plans_of(r).iter().flat_map(|p| [p.fast.0 as usize, p.slow.0 as usize]));
        ls.retain(|&l| l < n);
        let Some(&a) = ls.first() else { continue };
        for &b in &ls {
            on[b] = true;
            let (ra, rb) = (root(&mut up, a), root(&mut up, b));
            up[ra.max(rb)] = ra.min(rb);
        }
        res.push((r, a));
    }
    let mut by: BTreeMap<usize, Cluster> = BTreeMap::new();
    for l in (0..n).filter(|&l| on[l]) {
        let r = root(&mut up, l);
        by.entry(r).or_insert_with(|| Cluster { lines: vec![], res: vec![] }).lines.push(l as u32);
    }
    for (r, a) in res {
        let k = root(&mut up, a);
        by.get_mut(&k).unwrap().res.push(r);
    }
    by.into_values().collect()
}

/// Bits of every number in `xs`, folded (FNV-1a over the words).
fn fold(xs: impl Iterator<Item = u64>) -> u64 {
    xs.fold(0xcbf2_9ce4_8422_2325, |h, x| (h ^ x).wrapping_mul(0x100_0000_01b3))
}

fn fold_prof(p: &Profile) -> u64 {
    fold(p.phases.iter().flat_map(|x| [x.t, x.s, x.v, x.a]).chain(p.arr.iter().copied()).chain(p.dep.iter().copied()).chain([p.duration, p.dwell, p.hold]).map(f64::to_bits))
}

/// Everything `retime` reads for one cluster, as bits: its waits and following losses with their
/// users, delays and plans (shared), and each line's pattern, `moves`, dwell, turnaround, stands and
/// timetables. The resources are put in the order of what they hold (`c.res` too, which the passes
/// read in): an edit elsewhere renumbers them, and their order would otherwise move the key (and the
/// last bits of a wait summed from two at one stop).
fn cluster_key(net: &Network, svc: &Service, c: &mut Cluster, last: Option<&GroupKey>, changed: &[bool], moves: impl Fn(usize) -> Vec<u64>) -> GroupKey {
    let mut chunks: Vec<(Vec<u64>, usize)> = c.res.iter().map(|&r| (res_key(net, svc, r), r)).collect();
    chunks.sort();
    c.res = chunks.iter().map(|x| x.1).collect();
    let mut shared: Vec<u64> = chunks.into_iter().flat_map(|x| x.0).collect();
    shared.push(u64::MAX - 1);
    shared.extend(net.period_slot().map(|s| s as u64));
    shared.extend(net.slots().map(|s| s as u64));
    GroupKey::read(last, changed, &c.lines, shared, |l, key| {
        let li = l as usize;
        let ls = &svc.lines[li];
        if let Some(lat) = svc.lattice(net, li) {
            key.extend(lat.tph.iter().map(|x| x.to_bits() as u64));
            key.extend(lat.off.iter().chain(&lat.phase).chain([&lat.lead, &lat.shift]).map(|x| x.to_bits()));
            key.push(lat.rest_on as u64);
            key.extend(lat.period_slot.map(|s| s as u64));
            key.extend(lat.hours.words());
            if let Some(d) = &lat.daily {
                d.words(key);
            }
            key.extend(moves(li));
        }
        key.extend(ls.close_stands().map(f64::to_bits));
        key.extend([ls.stand.dwell_s.to_bits(), ls.stand.terminus_s.to_bits(), ls.is_loop() as u64, ls.one_way as u64]);
        key.extend(net.line_split_of(l).iter().map(|x| x.to_bits() as u64));
        key.extend(net.slots().map(|lev| svc.spare(net, li, lev).to_bits()));
        key.extend(net.end_k_of(li).iter().map(|o| o.map_or(u64::MAX, |[a, b]| (a as u64) << 32 | b as u64)));
        for run in &ls.runs {
            key.extend([run.free.duration.to_bits(), run.len.to_bits(), run.free.phases.len() as u64, fold_prof(&run.free), fold(run.stand_words())]);
            key.extend([fold(run.segs.iter().map(|&x| x.raw() as u64)), fold(run.seg_off.iter().chain(&run.node_s).map(|x| x.to_bits()))]);
            for lev in net.slots() {
                key.extend([run.prof[lev].duration.to_bits(), fold_prof(&run.prof[lev])]);
                key.extend(run.stop_holds[lev].iter().map(|x| x.to_bits()));
                key.extend(run.holds[lev].iter().flat_map(|h| [h.s.to_bits(), h.delay.to_bits(), h.span.to_bits()]));
            }
        }
    })
}

/// The weekday patterns of the lines `on` marks.
fn weekday_lats(net: &Network, svc: &Service, on: &[bool]) -> Vec<Option<Lattice>> {
    on.iter().enumerate().map(|(l, &on)| if on { svc.lattice(net, l).map(|x| weekday(&x)) } else { None }).collect()
}

/// One wait or following loss as bits: its users, delays and plans.
fn res_key(net: &Network, svc: &Service, r: usize) -> Vec<u64> {
    let cap = &svc.cap;
    let mut key = vec![];
    for u in cap.users_of(r) {
        key.extend([u.line as u64, u.run as u64, u.stop as u64, u.at.to_bits(), u.occ.to_bits(), u.owner as u64]);
    }
    key.extend(cap.delay[r].iter().map(|x| x.to_bits()));
    match cap.wait_point(r) {
        Some((f, k)) => key.extend([1, f as u64, k as u64]),
        None => key.push(2),
    }
    for p in cap.plans_of(r) {
        p.key_into(net, &mut key);
    }
    key
}

/// What a cluster's lines' variants are now: anything else that sets them (a rebuilt line starts
/// with none) shows here, and its cluster is worked out again.
fn state(svc: &Service, lines: &[u32], last: Option<&GroupKey>, changed: &[bool]) -> GroupKey {
    GroupKey::read(last, changed, lines, vec![], |l, out| {
        for run in &svc.lines[l as usize].runs {
            for lev in 0..SLOTS {
                out.extend([run.vars[lev].len() as u64, fold(run.pattern[lev].iter().map(|&(p, v)| (p as u64) << 8 | v as u64))]);
                out.extend(run.vars[lev].iter().map(|v| v.prof.duration.to_bits()));
            }
        }
    })
}

/// The five fitting passes on `res` (`lead_in`, `passing_waits`, `floor`, `following`, `tail_follow`) with their
/// `install`s, used by both `retime` and `spaced_pairs`. `redone`: the lines timed again, cleared before.
fn fit(
    net: &Network,
    svc: &mut Service,
    redone: &[u32],
    lats: &[Option<Lattice>],
    built: &mut Built,
    res: &[usize],
    owed: &[u32],
    #[cfg(test)] mut t_step: Option<&mut std::time::Instant>,
) -> Vec<(u32, [Option<[u32; 2]>; SLOTS])> {
    // (before the waits: a slower train waits for the faster ones as they run)
    let lead = lead_in(net, svc, lats, built, res);
    install(svc, lead, lats);
    floor(net, svc, redone, 0..2, lats, owed, built);
    #[cfg(test)]
    if let Some(t) = t_step.as_deref_mut() {
        crate::track::scans::lap(t, "tm.lead_in");
    }
    // (each run's waits installed and floored before a slower one reads its trains)
    let by = wait_resources_of(&svc.cap, res.iter().copied());
    for run in faster_first(&svc.cap, &by) {
        let passing = passing_waits(net, svc, lats, built, run, &by[&run]);
        install(svc, passing, lats);
        floor(net, svc, &[run.0], run.1 as usize..run.1 as usize + 1, lats, owed, built);
    }
    #[cfg(test)]
    if let Some(t) = t_step.as_deref_mut() {
        crate::track::scans::lap(t, "tm.passing_waits");
    }
    let mut found = search_end_k(net, svc, lats, built, &by, owed);
    #[cfg(test)]
    if let Some(t) = t_step.as_deref_mut() {
        crate::track::scans::lap(t, "tm.search_end_k");
    }
    let follow = following(net, svc, lats, built, res);
    install(svc, follow, lats);
    #[cfg(test)]
    if let Some(t) = t_step.as_deref_mut() {
        crate::track::scans::lap(t, "tm.following");
    }
    // T-4858: faster trains catching a slower train past the last passing station (after the slower
    // trains' actual passing waits and any floor are known)
    let tail = tail_follow(net, svc, lats, built, res);
    install(svc, tail, lats);
    #[cfg(test)]
    if let Some(t) = t_step.as_deref_mut() {
        crate::track::scans::lap(t, "tm.tail_follow");
    }
    search_headway_end_k(net, svc, lats, &mut found);
    found
}

/// T-6454: the pairs of trains timed together at the player's spacing (without the game's gap/auto moves), for every
/// timing cluster that has a line in `lines`, cached in `Service::spaced` by each cluster's key. Leaves `timing_keys`,
/// the lines' timetables, `pairs` and changed flags untouched, and keeps `timing_memo` entries for untouched clusters.
/// `changed`: as `retime`'s.
pub(super) fn spaced_pairs(net: &Network, svc: &mut Service, lines: &[u32], changed: &[bool]) {
    if svc.timing_held.is_some() {
        return;
    }
    let n = svc.lines.len();
    let mut in_lines = vec![false; n];
    for &l in lines {
        if (l as usize) < n {
            in_lines[l as usize] = true;
        }
    }
    let mut cl: Vec<Cluster> = clusters(svc).into_iter().filter(|c| c.lines.iter().any(|&l| in_lines[l as usize])).collect();
    if cl.is_empty() {
        svc.spaced.clear();
        return;
    }
    let player_moves = |svc: &Service, l: usize| moves::sorted(moves::player(&svc.moves_of(l)));
    let mut kept: HashMap<u32, (GroupKey, Vec<Pair>)> = HashMap::new();
    let mut todo: Vec<(usize, GroupKey)> = vec![];
    for (i, c) in cl.iter_mut().enumerate() {
        let last = svc.spaced.remove(&c.lines[0]);
        let k = cluster_key(net, svc, c, last.as_ref().map(|x| &x.0), changed, |l| moves::words(&player_moves(svc, l)));
        match last.filter(|x| x.0 == k) {
            Some(same) => {
                kept.insert(c.lines[0], same);
            }
            None => todo.push((i, k)),
        }
    }
    if todo.is_empty() {
        svc.spaced = kept;
        return;
    }
    let mut redo = vec![false; n];
    let mut owner = vec![u32::MAX; n];
    let mut res: Vec<usize> = vec![];
    for &(i, _) in &todo {
        let c0 = cl[i].lines[0];
        for &l in &cl[i].lines {
            redo[l as usize] = true;
            owner[l as usize] = c0;
        }
        res.extend(cl[i].res.iter().copied());
    }
    let redone: Vec<u32> = (0..n as u32).filter(|&l| redo[l as usize]).collect();
    let lats = weekday_lats(net, svc, &redo);
    let saved_moves = svc.moves.clone();
    for l in (0..saved_moves.len()).filter(|&l| redo[l]) {
        svc.moves[l] = player_moves(svc, l);
    }
    // Keep the original Arc pointers so unchanged lines stay pointer-equal for RunSnap (T-7316).
    let saved_lines: Vec<(usize, std::sync::Arc<super::service::LineSvc>)> = (0..n)
        .filter(|&l| redo[l])
        .map(|l| (l, svc.lines.get_arc(l).unwrap().clone()))
        .collect();
    let mut saved_pairs: Vec<(u32, Vec<Pair>)> = vec![];
    for &l in &redone {
        if let Some(ps) = svc.pairs.remove(&l) {
            saved_pairs.push((l, ps));
        }
    }
    clear(svc, &redo);
    // Keep timing_memo entries for clusters spaced_pairs did not touch, and reuse/keep profiles for the retime after.
    let mut memo = std::mem::take(&mut svc.timing_memo);
    let old: Memo = redone.iter().filter_map(|l| memo.remove_entry(l)).collect();
    let mut built = Built { old, new: HashMap::new(), moves: svc.moves.clone(), around: HashMap::new(), pairs: HashMap::new(), trial: true, days: HashMap::new(), lost: HashMap::new(), plans: HashMap::new(), plan_memos: HashMap::new() };
    if !res.is_empty() {
        let _ = fit(net, svc, &redone, &lats, &mut built, &res, &[], #[cfg(test)] None);
    }
    let mut by_cl: HashMap<u32, Vec<Pair>> = HashMap::new();
    for (l, ps) in std::mem::take(&mut built.pairs) {
        let c0 = owner[l as usize];
        if c0 != u32::MAX {
            by_cl.entry(c0).or_default().extend(ps.into_iter().filter(|p| svc.runs_variant(p.timed)));
        }
    }
    svc.moves = saved_moves;
    for (l, ls) in saved_lines {
        svc.lines.set_arc(l, ls);
    }
    for (l, ps) in saved_pairs {
        svc.pairs.insert(l, ps);
    }
    for (l, m) in built.old.into_iter().chain(built.new) {
        memo.entry(l).or_default().extend(m);
    }
    svc.timing_memo = memo;
    for (i, k) in todo {
        let c0 = cl[i].lines[0];
        let mut ps = by_cl.remove(&c0).unwrap_or_default();
        ps.sort_by_key(|p| (p.timed, p.other));
        kept.insert(c0, (k, ps));
    }
    svc.spaced = kept;
}

/// Work out the variants again (after an edit has settled and its phases are placed): only for
/// the clusters whose inputs or variants moved since last time (T-4132), so an edit times the
/// lines sharing waits with what it changed and keeps the rest. `changed`: per line, whether anything
/// its keys read can have moved since they were written (`TrackWorld::note_moved_lines`).
pub fn retime(net: &Network, svc: &mut Service, owed: &[u32], changed: &[bool]) -> Vec<(u32, [Option<[u32; 2]>; SLOTS])> {
    if svc.timing_held.is_some() {
        return vec![];
    }
    #[cfg(test)]
    let mut t_step = crate::track::scans::start();
    let n = svc.lines.len();
    let mut cl = clusters(svc);
    let mut keys: Vec<(GroupKey, GroupKey)> = cl
        .iter_mut()
        .map(|c| {
            let last = svc.timing_keys.get(&c.lines[0]);
            let key = cluster_key(net, svc, c, last.map(|x| &x.0), changed, |l| moves::words(&svc.moves_of(l)));
            (key, state(svc, &c.lines, last.map(|x| &x.1), changed))
        })
        .collect();
    let mut redo = vec![false; n];
    let mut stood: Vec<bool> = cl.iter().zip(&keys).map(|(c, k)| svc.timing_keys.get(&c.lines[0]) == Some(k)).collect();
    if !owed.is_empty() {
        let mut owed_set = vec![false; n];
        for &l in owed {
            if (l as usize) < n {
                owed_set[l as usize] = true;
            }
        }
        for (i, c) in cl.iter().enumerate() {
            if c.lines.iter().any(|&l| owed_set[l as usize]) {
                stood[i] = false;
            }
        }
    }
    for (c, _) in cl.iter().zip(&stood).filter(|x| !*x.1) {
        c.lines.iter().for_each(|&l| redo[l as usize] = true);
    }
    // a line in no cluster has no variants
    let mut in_cl = vec![false; n];
    cl.iter().flat_map(|c| &c.lines).for_each(|&l| in_cl[l as usize] = true);
    for l in (0..n).filter(|&l| !in_cl[l]) {
        let ls = &svc.lines[l];
        redo[l] |= ls.timed.is_some() || ls.runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty()) || r.pattern.iter().any(|p| !p.is_empty()));
    }
    // T-3896: the variants are in the line's phase tables, which the page reads again only for the
    // lines noted as changed: any line timed otherwise than before is noted, edited or not
    let redone: Vec<u32> = (0..n as u32).filter(|&l| redo[l as usize]).collect();
    let before: Vec<Vec<std::sync::Arc<Vec<Variant>>>> = redone.iter().map(|&l| svc.lines[l as usize].runs.iter().flat_map(|r| r.vars.iter().cloned()).collect()).collect();
    let lats = weekday_lats(net, svc, &redo);
    clear(svc, &redo);
    #[cfg(test)]
    {
        crate::track::scans::count("tm.clusters", cl.len());
        crate::track::scans::count("tm.clusters_redone", stood.iter().filter(|s| !**s).count());
        crate::track::scans::count("tm.lines_redone", redone.len());
        crate::track::scans::lap(&mut t_step, "tm.clusters_keys");
    }
    // the profiles built last time for the lines worked out again, to take again; the rest stay
    let mut memo = std::mem::take(&mut svc.timing_memo);
    let old: Memo = redone.iter().filter_map(|l| memo.remove_entry(l)).collect();
    memo.retain(|&l, _| in_cl.get(l as usize) == Some(&true));
    let mut built = Built { old, new: HashMap::new(), moves: svc.moves.clone(), around: HashMap::new(), pairs: HashMap::new(), trial: false, days: HashMap::new(), lost: HashMap::new(), plans: HashMap::new(), plan_memos: HashMap::new() };
    #[cfg(test)]
    crate::track::scans::lap(&mut t_step, "tm.memo");
    // the waits and following losses of the clusters worked out again, each cluster's in its key's order
    let res: Vec<usize> = cl.iter().zip(&stood).filter(|x| !*x.1).flat_map(|x| x.0.res.iter().copied()).collect();
    let found = if !res.is_empty() {
        fit(net, svc, &redone, &lats, &mut built, &res, owed, #[cfg(test)] Some(&mut t_step))
    } else {
        owed.iter().copied().filter(|&l| (l as usize) < n).map(|l| (l, [None; SLOTS])).collect()
    };
    svc.pairs.extend(std::mem::take(&mut built.pairs));
    memo.extend(built.new);
    svc.timing_memo = memo;
    // a cluster that stands: its lines timed again where they have variants (an update marks a line
    // it touched untimed)
    for l in (0..n).filter(|&l| changed[l] && in_cl[l] && !redo[l]) {
        if svc.lines[l].runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty())) {
            let want = svc.lattice(net, l).map(|x| weekday(&x).timing_key(&svc.moves_of(l)));
            if svc.lines[l].timed != want {
                svc.lines.make_mut(l).timed = want;
            }
        }
    }
    for (i, c) in cl.iter().enumerate().filter(|x| !stood[x.0]) {
        keys[i].1 = state(svc, &c.lines, None, changed);
    }
    svc.timing_keys = cl.iter().map(|c| c.lines[0]).zip(keys).collect();
    let moved: Vec<u32> = redone.iter().zip(&before).filter(|(&l, b)| svc.lines[l as usize].runs.iter().flat_map(|r| r.vars.iter()).ne(b.iter())).map(|x| *x.0).collect();
    svc.note_changed(&moved);
    #[cfg(test)]
    crate::track::scans::lap(&mut t_step, "tm.end");
    found
}

/// T-3931/T-7202: whether `search_headway_end_k` sizes line `l`'s round trip in slot `lev` on its
/// trains' own waits: a running headway line there, run both ways and not round. `floor` leaves
/// these runs their own waits; a moved train among them keeps the per-train floor and sizes no
/// stored gap, so a move never changes the line's round trip or fleet.
fn own_end_slot(net: &Network, svc: &Service, l: usize, lev: usize) -> bool {
    let ls = &svc.lines[l];
    ls.running && !ls.is_loop() && !ls.one_way && l < net.line_count() && net.auto_at(l, lev).is_some_and(|a| a > 0)
}

/// T-3931/T-4369/T-7192: whether line `l`'s trains in slot `lev` keep their full waits and stand whole headways more at the
/// end instead: headway own-end slots, and count slots with a stored `line_end_k`.
fn has_end_wait(net: &Network, svc: &Service, l: usize, lev: usize) -> bool {
    own_end_slot(net, svc, l, lev) || net.end_k_of(l)[lev].is_some()
}

/// The stand run `r`'s trains have at its far end before their next departure on slot `lev`'s
/// timetable (s), without stored overtake waits: the line's close stand and `share` (the share at
/// the last stop) of a headway line's spare time (`Service::lattice`).
fn stand_at(net: &Network, svc: &Service, l: usize, r: usize, lev: usize, share: f64) -> f64 {
    svc.lines[l].close_stand(r) + if r == 0 { share } else { 1.0 - share } * svc.spare(net, l, lev)
}

/// T-7202: `stand_at` plus the run's stored overtake wait (`LineSvc::gaps_s`).
pub(super) fn whole_stand(net: &Network, svc: &Service, l: usize, r: usize, lev: usize, share: f64) -> f64 {
    stand_at(net, svc, l, r, lev, share) + svc.lines[l].gaps_s(net, l, lev, r)
}

/// The stand run `r`'s trains have at its far end before their next departure on slot `lev`'s
/// timetable (s), without stored overtake waits: the line's close stand and the share of a headway
/// line's spare time the spacing put at that end (`Service::lattice`).
fn slot_stand(net: &Network, svc: &Service, l: usize, r: usize, lev: usize) -> f64 {
    stand_at(net, svc, l, r, lev, net.line_split_of(l as u32)[lev] as f64)
}

/// What a faster train of run `r` may lose on the way over the slot's timetable and still make its
/// next departure (`lead_in`, `following`, `tail_follow`). Leaves out the stored overtake wait:
/// that is sized on these losses, and a loss taking it would keep it for good.
fn loss_slack(net: &Network, svc: &Service, l: usize, r: usize, lev: usize) -> f64 {
    (slot_stand(net, svc, l, r, lev) - svc.lines[l].min_stand(r)).max(0.0)
}

#[cfg(test)]
thread_local! {
    pub(crate) static END_K_SEARCHES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Whole gaps (of `hw` s) by which a train leaving at `d` with own-timetable trip+turn `own`
/// misses the next departure in `next` (same slot, stretch, and local day) that the slot's
/// `mean` train takes; 0 when it makes it.
fn missed_gaps(d: f64, place: u32, hw: f64, lev: usize, mean: f64, own: f64, shift: f64, next: &[Dep]) -> u32 {
    if own <= mean + END_TOL_S {
        return 0;
    }
    let ready = d + mean.max(own);
    let i = next.partition_point(|x| x.0 < d + mean - HANDOVER_TOL_S);
    let Some(&(nd, nlev, _, nplace, _)) = next.get(i) else { return 0 };
    let day = |t: f64| ((t + shift) / DAY).floor() as i64;
    if nlev as usize != lev || nplace == NO_PLACE || nplace >> 16 != place >> 16 || day(nd) != day(d) {
        return 0;
    }
    let miss = ready - nd;
    if miss > END_TOL_S {
        ((miss - END_TOL_S) / hw).ceil() as u32
    } else {
        0
    }
}

/// T-7192/T-7202: search whole-gap end stands (`Network::line_end_k`) for the lines `owed` by an
/// edit (or an old save's first load). Count slots are searched here, before `following`; headway slots
/// are filled by `search_headway_end_k` after `tail_follow`.
fn search_end_k(
    net: &Network,
    svc: &Service,
    lats: &[Option<Lattice>],
    built: &mut Built,
    by: &BTreeMap<(u32, u8), Vec<usize>>,
    owed: &[u32],
) -> Vec<(u32, [Option<[u32; 2]>; SLOTS])> {
    if owed.is_empty() {
        return vec![];
    }
    #[cfg(test)]
    END_K_SEARCHES.with(|c| c.set(c.get() + 1));
    let n = svc.lines.len();
    let mut want_line = vec![false; n];
    for &l in owed {
        if (l as usize) < n {
            want_line[l as usize] = true;
        }
    }
    let mut out = vec![];
    for l in (0..n).filter(|&l| want_line[l]) {
        let mut ks = [None; SLOTS];
        if let Some(lat) = lats[l].as_ref() {
            let ws0 = by.get(&(l as u32, 0)).map_or(&[][..], |v| v.as_slice());
            let ws1 = by.get(&(l as u32, 1)).map_or(&[][..], |v| v.as_slice());
            for lev in net.slots() {
                if svc.lines[l].count_own_end_slot(net, &svc.cap, l, lev) {
                    ks[lev] = count_end_wait_k(net, svc, lats, built, l, lev, lat, &[ws0, ws1]);
                }
            }
        }
        out.push((l as u32, ks));
    }
    out
}

/// The stored whole gaps (of headway slot `lev`'s own rate) that the end of run `r` must stand more
/// for the train leaving at `d`, in a gap of `hw`, to make its next departure.
#[allow(clippy::too_many_arguments)]
fn end_gaps(net: &Network, svc: &Service, l: usize, r: usize, lev: usize, d: f64, hw: f64, place: u32, shift: f64, next: &[Dep]) -> u32 {
    let tph = net.weekday_tph(l, lev);
    if !(tph > 0.0) {
        return 0;
    }
    let slot_hw = 3600.0 / tph;
    let ls = &svc.lines[l];
    let own = ls.prof_of(r, lev, ls.runs[r].var_at(lev, place)).duration + ls.min_stand(r);
    let g = missed_gaps(d, place, hw, lev, ls.trip_len(r, lev), own, shift, next);
    if (hw - slot_hw).abs() <= 1e-6 {
        g
    } else {
        (g as f64 * hw / slot_hw - 1e-9).ceil() as u32
    }
}

/// T-7202: fill headway-slot whole-gap end stands into `found` after `tail_follow`, from the
/// timetables the trains really got. Only gaps above 0 are stored (`None` means 0).
fn search_headway_end_k(
    net: &Network,
    svc: &Service,
    lats: &[Option<Lattice>],
    found: &mut [(u32, [Option<[u32; 2]>; SLOTS])],
) {
    for (l_u32, ks) in found.iter_mut() {
        let l = *l_u32 as usize;
        if !net.slots().any(|lev| own_end_slot(net, svc, l, lev)) {
            continue;
        }
        let Some(lat) = lats[l].as_ref() else { continue };
        let ls = &svc.lines[l];
        let mv = svc.moves_of(l);
        if ls.timed.is_none() || ls.timed != Some(lat.timing_key(&mv)) {
            continue;
        }
        let mut need = [[0u32; 2]; SLOTS];
        for r in 0..2 {
            let mut next: Vec<Dep> = vec![];
            lattice_deps_local(lat, 1 - r, DAY_REF as f64 * DAY - 3.0 * 3600.0, (DAY_REF + 2) as f64 * DAY, &mut next);
            next.iter_mut().for_each(|x| x.0 -= lat.shift);
            let deps = day_deps(lat, &[], r);
            let moved = moved_places(lat, &mv, r);
            for lev in net.slots().filter(|&lev| own_end_slot(net, svc, l, lev) && !ls.runs[r].pattern[lev].is_empty()) {
                for &(d, hw, place) in deps[lev].iter().filter(|x| !moved[lev].contains(&x.2)) {
                    need[lev][r] = need[lev][r].max(end_gaps(net, svc, l, r, lev, d, hw, place, lat.shift, &next));
                }
            }
        }
        for lev in net.slots() {
            if own_end_slot(net, svc, l, lev) && need[lev][0] + need[lev][1] > 0 {
                ks[lev] = Some(need[lev]);
            }
        }
    }
}

/// T-7192: for an eligible count line `l` in slot `lev`, search `k = [k0, k1]` from `[0, 0]`
/// upward (smallest total `s = k0 + k1` first, then balanced with run 0 first) and return the
/// first `k` with `s <= N / TRAINS_PER_END_GAP` at whose headway `base_rt / (N - s)` no unmoved train on
/// either run misses its next departure. Returns `None` if there are no passing waits or no such `k`
/// passes (caller uses `floor`).
fn count_end_wait_k(
    net: &Network,
    svc: &Service,
    lats: &[Option<Lattice>],
    built: &mut Built,
    l: usize,
    lev: usize,
    lat: &Lattice,
    ws: &[&[usize]; 2],
) -> Option<[u32; 2]> {
    if ws[0].is_empty() && ws[1].is_empty() {
        return None;
    }
    let ls = &svc.lines[l];
    let n = net.trains_at(l, lev);
    let close = ls.close_stands();
    let base_rt = ls.round_trip_of(ls.runs[0].prof[lev].duration, ls.runs[1].prof[lev].duration, close);
    if !(base_rt > 0.0 && n > 1) {
        return None;
    }
    let mean = [ls.trip_len(0, lev), ls.trip_len(1, lev)];
    let stand = [0, 1].map(|r| ls.min_stand(r));
    let mv = svc.moves_of(l);
    let mut run_data: [Option<WaitSetup>; 2] = [None, None];
    for r in 0..2 {
        if ws[r].is_empty() {
            continue;
        }
        let lo = DAY_REF as f64 * DAY - 3.0 * 3600.0 - lat.shift - ls.runs[r].prof[lev].duration;
        let hi = (DAY_REF + 1) as f64 * DAY - lat.shift + ls.runs[r].prof[lev].duration + 3600.0;
        run_data[r] = stations_of(net, svc, lats, built, l as u32, r, lev, ws[r], Some((lo, hi)));
    }
    if run_data[0].is_none() && run_data[1].is_none() {
        return None;
    }
    let phase_raw = net.line_phase_of(l as u32)[lev] as f64;
    for s in 0..=n / TRAINS_PER_END_GAP {
        let hw_k = base_rt / (n - s) as f64;
        let tph_k = (3600.0 / hw_k) as f32;
        if !(tph_k > 0.0) {
            continue;
        }
        let h = 3600.0 / tph_k as f64;
        let mut lat_k = lat.clone();
        lat_k.tph[lev] = tph_k;
        lat_k.off[lev] = mean[0] % h;
        lat_k.phase[lev] = phase_raw.rem_euclid(h);
        let mut need = [0u32; 2];
        for r in 0..2 {
            let Some(ref setup) = run_data[r] else { continue };
            let deps = day_deps(&lat_k, &[], r);
            let deps = &deps[lev];
            if deps.is_empty() {
                continue;
            }
            let moved = moved_places(&lat_k, &mv, r);
            let times: Vec<(f64, f64)> = deps.iter().map(|d| (d.0, d.1.min(setup.hcap))).collect();
            let (reps, which) = cluster_waits(&times, &overtake::train_waits(&times, &setup.stations), &setup.stations);
            let mut next: Vec<Dep> = vec![];
            lattice_deps_local(&lat_k, 1 - r, DAY_REF as f64 * DAY - 3.0 * 3600.0, (DAY_REF + 2) as f64 * DAY, &mut next);
            next.iter_mut().for_each(|x| x.0 -= lat_k.shift);
            for (idx, &(d, hw, place)) in deps.iter().enumerate() {
                if moved[lev].contains(&place) {
                    continue;
                }
                let wait_s = reps[which[idx]].iter().sum::<i64>() as f64 * STEP_S;
                let own = setup.base.duration + wait_s + stand[r];
                need[r] = need[r].max(missed_gaps(d, place, hw, lev, mean[r], own, lat_k.shift, &next));
            }
        }
        if need[0] + need[1] <= s {
            let mut k = need;
            let mut extra = s - (need[0] + need[1]);
            while extra > 0 {
                if k[0] <= k[1] { k[0] += 1; } else { k[1] += 1; }
                extra -= 1;
            }
            return Some(k);
        }
    }
    None
}

/// A line's variants, patterns and timing, kept through a trial that times no train (`Service::timing_held`).
#[derive(Clone, Debug)]
pub struct Held {
    runs: Vec<([std::sync::Arc<Vec<Variant>>; SLOTS], [Vec<(u32, u8)>; SLOTS])>,
    timed: Option<TimingKey>,
}

/// A line's variants taken off it, None for a line with none.
pub fn take(ls: &mut super::service::LineSvc) -> Option<Held> {
    if !ls.runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty())) {
        return None;
    }
    let runs = ls.runs.iter_mut().map(|r| (std::mem::take(&mut r.vars), std::mem::take(&mut r.pattern))).collect();
    Some(Held { runs, timed: ls.timed.take() })
}

/// The variants a trial's rebuilds took (`Service::timing_held`) back on lines that have none
/// now; the next `retime` keeps them where what they read is as it was, and works the rest out.
pub fn put_back(svc: &mut Service, held: Vec<(u32, Held)>) {
    for (l, h) in held {
        let i = l as usize;
        let Some(ls) = svc.lines.get(i) else { continue };
        if ls.runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty())) {
            continue;
        }
        let ls = svc.lines.make_mut(i);
        for (r, (vars, pattern)) in ls.runs.iter_mut().zip(h.runs) {
            (r.vars, r.pattern) = (vars, pattern);
        }
        ls.timed = h.timed;
    }
}

/// Each line's variants and patterns dropped, and the line untimed, where `redo`.
fn clear(svc: &mut Service, redo: &[bool]) {
    svc.pairs.retain(|&l, _| !redo.get(l as usize).copied().unwrap_or(true));
    for l in (0..svc.lines.len()).filter(|&l| redo.get(l).copied().unwrap_or(false)) {
        let ls = &svc.lines[l];
        let has_any = ls.timed.is_some()
            || ls.runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty()) || r.pattern.iter().any(|p| !p.is_empty()));
        if !has_any {
            continue;
        }
        let ls = svc.lines.make_mut(l);
        for r in ls.runs.iter_mut() {
            for lev in 0..SLOTS {
                if !r.vars[lev].is_empty() {
                    r.vars[lev] = std::sync::Arc::default();
                }
                r.pattern[lev].clear();
            }
        }
        ls.timed = None;
    }
}

/// The stand a run's trains have at its last stop before their next departure (s), on average over
/// a slot's weekday departures: `whole_stand`, less how much longer the
/// run's trains take on their own timetables than on the slot's. None for a run without variants
/// in that slot, a loop or a line run one way.
fn stand_at_end(net: &Network, svc: &Service, l: usize, r: usize, lev: usize) -> Option<f64> {
    let ls = &svc.lines[l];
    let run = &ls.runs[r];
    if ls.is_loop() || ls.one_way || run.pattern[lev].is_empty() {
        return None;
    }
    let n = run.pattern[lev].len() as f64;
    let excess = run.pattern[lev].iter().map(|&(_, v)| ls.prof_of(r, lev, v).duration - run.prof[lev].duration).sum::<f64>() / n;
    Some(whole_stand(net, svc, l, r, lev, net.line_split_of(l as u32)[lev] as f64) - excess)
}

/// T-3346 stage 2's floor, for the waits at passing stations: a run whose trains, on their own
/// timetables, would not on average make their next departure at its far end (a stand there under `TURN_MIN_S`, or the line's turnaround
/// where that is shorter) runs that slot's timetable instead, as before. Its round trip and fleet
/// are sized on the slot's (the averaged waits at the plan's best phase); where the trains really
/// run at another phase, timing them train by train would leave them standing a whole headway at
/// the end for their next departure, holding up the trains behind.
///
/// T-4546, T-7214, T-8028: and a train a move touches (itself or its next departure moved, or timed with one the player moved:
/// `beside_moved`) whose own timetable leaves it short of that at its far end before the departure it really takes next
/// (`LineSvc::stand_left`, the same test as `move_range`) runs the slot's timetable alone; the rest of the run keeps
/// its variants. A train no move touches keeps its own waits, so no faster one runs through it. A
/// neighbor of a moved train is also left alone where it is sure to raise its headway line's stored end wait when
/// `search_headway_end_k` reads it next (the line is in `owed`): the raised wait has the line timed once more, and
/// dropping the train first would hide it. Only `runs` of `lines` are checked, each once after its timetables are
/// installed: once single trains are dropped, a second check would average over the ones left and could clear the run.
fn floor(net: &Network, svc: &mut Service, lines: &[u32], runs: std::ops::Range<usize>, lats: &[Option<Lattice>], owed: &[u32], built: &Built) {
    for l in lines.iter().map(|&l| l as usize) {
        let need = [0, 1].map(|r| svc.lines[l].min_stand(r) - 1.0);
        for lev in net.slots() {
            if has_end_wait(net, svc, l, lev) {
                continue;
            }
            for r in runs.clone() {
                if stand_at_end(net, svc, l, r, lev).is_some_and(|s| s < need[r]) {
                    let run = &mut svc.lines.make_mut(l).runs[r];
                    if !run.vars[lev].is_empty() {
                        run.vars[lev] = std::sync::Arc::default();
                    }
                    run.pattern[lev].clear();
                }
            }
        }
        let has_vars = svc.lines[l].runs.iter().any(|r| r.vars.iter().any(|v| !v.is_empty()));
        let own_moves = built.moves.get(l).is_some_and(|m| !m.is_empty());
        let beside = if has_vars { beside_moved(built, lats, l as u32) } else { Default::default() };
        if let (Some(lat), true) = (lats[l].as_ref(), has_vars && (own_moves || !beside.is_empty())) {
            let trips = svc.ref_trips(net, l);
            let ls = &svc.lines[l];
            let (t0, t1) = (DAY_REF as f64 * DAY - 3.0 * 3600.0 - ls.shift, (DAY_REF + 1) as f64 * DAY - ls.shift);
            let searched = owed.contains(&(l as u32));
            let mut next: [Option<Vec<Dep>>; 2] = [None, None];
            let moved_draws: HashMap<(u8, u64), f64> = trips.iter().filter(|t| t.moved != 0.0).map(|t| ((t.run, t.draw.to_bits()), t.moved as f64)).collect();
            let mut dep_buf: Vec<Dep> = vec![];
            let mut drop: Vec<(usize, usize, u32)> = vec![];
            for t in &trips {
                let (r, lev) = (t.run as usize, t.level as usize);
                if t.dep < t0 || t.dep >= t1 || t.var == 0 || !runs.contains(&r) {
                    continue;
                }
                let next_moved = t.next.and_then(|nx| moved_draws.get(&(ls.after(r) as u8, nx.to_bits())).copied());
                // count losses from moves, never stand a move adds (moving earlier or next moved later), so kept
                // variants still make their unmoved `hand_over` pairing without jumping a headway
                let eff = ls.stand_left(t).map(|left| left - next_moved.unwrap_or(0.0).max(0.0) + (t.moved as f64).min(0.0));
                if !eff.is_some_and(|s| s < need[r]) {
                    continue;
                }
                dep_buf.clear();
                lattice_deps(lat, r, t.dep - 1.0, t.dep + 1.0, &mut dep_buf);
                let Some(&(_, _, hw, place, _)) = dep_buf.iter().find(|x| (x.0 - t.dep).abs() < 0.5 && x.3 != NO_PLACE) else { continue };
                let unmoved = t.moved == 0.0 && next_moved.is_none();
                if unmoved && !beside.contains(&Train { line: l as u32, run: t.run, lev: t.level, place }) {
                    continue;
                }
                let raises = searched && unmoved && own_end_slot(net, svc, l, lev) && {
                    let next = next[r].get_or_insert_with(|| {
                        let mut v = vec![];
                        lattice_deps(lat, 1 - r, t0, t1 + DAY, &mut v);
                        v
                    });
                    end_gaps(net, svc, l, r, lev, t.dep, hw, place, lat.shift, next) > net.end_k_of(l)[lev].map_or(0, |k| k[r])
                };
                if !raises {
                    drop.push((r, lev, place));
                }
            }
            for (r, lev, place) in drop {
                let run = &mut svc.lines.make_mut(l).runs[r];
                run.pattern[lev].retain(|x| x.0 != place);
                if run.pattern[lev].is_empty() && !run.vars[lev].is_empty() {
                    run.vars[lev] = std::sync::Arc::default();
                }
            }
        }
        if svc.lines[l].timed.is_some() && svc.lines[l].runs.iter().all(|r| r.vars.iter().all(|v| v.is_empty())) {
            svc.lines.make_mut(l).timed = None;
        }
    }
}

/// T-8028: line `l`'s trains that the waits and following so far time with a train the player moved
/// (`Built::pairs`). None in a trial: dropping one there would split a pair the move should take along.
fn beside_moved(built: &Built, lats: &[Option<Lattice>], l: u32) -> std::collections::BTreeSet<Train> {
    let mut moved: HashMap<(u32, u8), Vec<HashSet<u32>>> = HashMap::new();
    let mut out = std::collections::BTreeSet::new();
    if built.trial {
        return out;
    }
    for p in built.pairs.get(&l).into_iter().flatten() {
        let o = p.other;
        let Some(mv) = built.moves.get(o.line as usize).filter(|m| !m.is_empty()) else { continue };
        let Some(lat) = lats[o.line as usize].as_ref() else { continue };
        let places = moved.entry((o.line, o.run)).or_insert_with(|| moved_places(lat, &moves::player(mv), o.run as usize));
        if places[o.lev as usize].contains(&o.place) {
            out.insert(p.timed);
        }
    }
    out
}

fn install(svc: &mut Service, done: Vec<Timed>, lats: &[Option<Lattice>]) {
    for t in done {
        let mv = svc.moves_of(t.line as usize);
        let ls = svc.lines.make_mut(t.line as usize);
        ls.runs[t.run].vars[t.lev] = std::sync::Arc::new(t.vars);
        ls.runs[t.run].pattern[t.lev] = t.pattern;
        ls.timed = lats[t.line as usize].as_ref().map(|x| x.timing_key(&mv));
    }
}

/// A run's weekday departures over the reference day (game time), per slot, with their
/// headways and places in the day: each place once in its slot, the day being the same every weekday.
fn day_deps(lat: &Lattice, mv: &[Move], r: usize) -> Vec<Vec<(f64, f64, u32)>> {
    let mut buf: Vec<Dep> = vec![];
    lattice_deps_local_moved(lat, mv, r, DAY_REF as f64 * DAY - 3.0 * 3600.0, (DAY_REF + 1) as f64 * DAY, &mut buf);
    let mut seen: Vec<std::collections::HashSet<u32>> = vec![Default::default(); SLOTS];
    let mut out = vec![vec![]; SLOTS];
    for (d, l, hw, place, _) in buf {
        let lev = l as usize;
        if lev >= SLOTS || place == NO_PLACE || !seen[lev].insert(place) {
            continue;
        }
        out[lev].push((d - lat.shift, hw, place));
    }
    out
}

/// The places of a run's weekday departures (`day_deps`) that moves shift, per slot: in the day moved or not, and
/// not at the same time in both.
fn moved_places(lat: &Lattice, mv: &[Move], r: usize) -> Vec<HashSet<u32>> {
    if mv.is_empty() {
        return vec![Default::default(); SLOTS];
    }
    let (still, moved) = (day_deps(lat, &[], r), day_deps(lat, mv, r));
    let off = |a: &[(f64, f64, u32)], b: &[(f64, f64, u32)]| {
        let at: HashMap<u32, f64> = b.iter().map(|x| (x.2, x.0)).collect();
        a.iter().filter(|x| at.get(&x.2).map_or(true, |&d| (d - x.0).abs() > 1e-6)).map(|x| x.2).collect::<Vec<u32>>()
    };
    still.iter().zip(&moved).map(|(a, b)| off(a, b).into_iter().chain(off(b, a)).collect()).collect()
}

/// T-4546: per weekday departure of a run, laid out as `day_deps` has them, the seconds of its train's stand at the
/// far end that moves take: its own move later, and the move earlier of the departure that train takes next (the
/// other run's departure nearest where the train would be ready with no move). Empty for a line with no moves.
/// A train's own timetable and `retime`'s waits are fitted into what is left (`lead_in`, `following`, `floor`).
fn train_lost(svc: &Service, lat: &Lattice, mv: &[Move], l: usize, r: usize) -> Vec<Vec<f64>> {
    let none = vec![vec![]; SLOTS];
    let ls = &svc.lines[l];
    if mv.is_empty() || lat.daily.is_some() || ls.is_loop() || ls.one_way || r > 1 {
        return none;
    }
    let (a, b) = (DAY_REF as f64 * DAY - 3.0 * 3600.0, (DAY_REF + 1) as f64 * DAY);
    let (earlier, later) = moves::reach(mv);
    // (unmoved local time, move) of a run's departures, as `day_deps` keeps them
    let moves_of = |r: usize| {
        let mut buf: Vec<Dep> = vec![];
        lattice_deps_local(lat, r, a - later, b + earlier, &mut buf);
        let mut seen: Vec<std::collections::HashSet<u32>> = vec![Default::default(); SLOTS];
        let mut out = vec![vec![]; SLOTS];
        for (d, l, hw, place, _) in buf {
            let lev = l as usize;
            let m = moves::secs(mv, r, d - lat.shift, hw, lat.shift + lat.lead, lat.row_at(d - lat.shift));
            if lev >= SLOTS || place == NO_PLACE || !(d + m >= a && d + m < b) || !seen[lev].insert(place) {
                continue;
            }
            out[lev].push((d - lat.shift, m, hw));
        }
        out
    };
    let (mine, other) = (moves_of(r), moves_of(1 - r));
    let mut next: Vec<(f64, f64, f64)> = other.into_iter().flatten().collect();
    next.sort_by(|x, y| x.0.total_cmp(&y.0));
    if next.is_empty() {
        return none;
    }
    mine.iter()
        .enumerate()
        .map(|(lev, v)| {
            if v.is_empty() {
                return vec![];
            }
            let ready = ls.trip_len(r, lev);
            v.iter()
                .map(|&(d, m, _)| {
                    let r0 = d + ready;
                    let i = next.partition_point(|x| x.0 < r0 - HANDOVER_TOL_S);
                    match next.get(i) {
                        Some(&(nd, nm, nhw)) if nd - r0 <= HANDOVER_MAX_S.min(nhw.max(1.0)) + HANDOVER_TOL_S => {
                            m.max(0.0) + (-nm).max(0.0)
                        }
                        _ => 0.0,
                    }
                })
                .collect()
        })
        .collect()
}

/// A train's lost stand (`train_lost`) in slot `lev`, its `i`th departure there.
fn lost_at(lost: &[Vec<f64>], lev: usize, i: usize) -> f64 {
    lost.get(lev).and_then(|v| v.get(i)).copied().unwrap_or(0.0)
}

/// A run's departures around the reference day, every slot, game time.
fn around(lat: &Lattice, mv: &[Move], r: usize) -> Vec<Dep> {
    let mut buf = vec![];
    lattice_deps_moved(lat, mv, r, DAY_REF as f64 * DAY - AROUND_S, (DAY_REF + 1) as f64 * DAY + AROUND_S, &mut buf);
    buf
}

/// The game times another line's trains can meet trains leaving at `deps` that run `dur` (s):
/// from an hour before the first (less the other's run, which the caller takes off) to the last's
/// arrival and an hour.
fn window(deps: &[(f64, f64, u32)], dur: f64) -> (f64, f64) {
    let (a, b) = deps.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), d| (a.min(d.0), b.max(d.0)));
    (a - 3600.0, b + dur + 3600.0)
}

/// When a profile's train first reaches offset `s` (before standing there).
fn reach(p: &Profile, s: f64) -> f64 {
    profile::time_at(&p.phases, (s - 0.5).max(0.0))
}

/// When it leaves or passes `s`.
fn leave(p: &Profile, s: f64) -> f64 {
    profile::time_at(&p.phases, s)
}

/// Rounded up to whole `STEP_S`.
fn step(x: f64) -> i64 {
    if x < 0.5 { 0 } else { (x / STEP_S).ceil() as i64 }
}

/// At most `MAX_VARS` keys that every departure's own fits under (each part no smaller), and per
/// departure which: alike keys merge, the pair that adds the least waiting first, of any two
/// (T-3931: on lines whose trains drift against each other's, count lines, the keys that sort
/// together are rarely alike, and merging only those added enough waiting to put whole runs back
/// on the slot's timetable, `floor`). `ok(key, is)`: whether every departure in `is` may run that
/// key's timetable; a merge every departure of may is taken first, and only where none is left one
/// that may not.
fn cluster(each: &[Vec<i64>], ok: impl Fn(&[i64], &[usize]) -> bool) -> (Vec<Vec<i64>>, Vec<usize>) {
    // (key, its departures)
    let mut keys: Vec<(Vec<i64>, Vec<usize>)> = vec![];
    let mut sorted: Vec<usize> = (0..each.len()).collect();
    sorted.sort_by(|&a, &b| each[a].cmp(&each[b]));
    for i in sorted {
        match keys.last_mut() {
            Some(x) if x.0 == each[i] => x.1.push(i),
            _ => keys.push((each[i].clone(), vec![i])),
        }
    }
    let max = |a: &[i64], b: &[i64]| a.iter().zip(b).map(|(x, y)| *x.max(y)).collect::<Vec<i64>>();
    // what a merge adds (the waiting every departure of both gains), past every merge all of whose
    // departures may run it where one may not
    const UNSAFE: f64 = 1e15;
    let cost = |a: &(Vec<i64>, Vec<usize>), b: &(Vec<i64>, Vec<usize>)| {
        let m = max(&a.0, &b.0);
        let add = |k: &(Vec<i64>, Vec<usize>)| m.iter().zip(&k.0).map(|(x, y)| (x - y) as f64).sum::<f64>() * k.1.len() as f64;
        add(a) + add(b) + if ok(&m, &a.1) && ok(&m, &b.1) { 0.0 } else { UNSAFE }
    };
    if keys.len() <= MAX_VARS {
        let mut which = vec![0; each.len()];
        for (k, key) in keys.iter().enumerate() {
            key.1.iter().for_each(|&i| which[i] = k);
        }
        return (keys.into_iter().map(|k| k.0).collect(), which);
    }
    // every pair's cost, and per key the cheapest other (the scan per merge is then one per key)
    let mut c: Vec<Vec<f64>> = vec![vec![f64::INFINITY; keys.len()]; keys.len()];
    for i in 0..keys.len() {
        for j in i + 1..keys.len() {
            let x = cost(&keys[i], &keys[j]);
            (c[i][j], c[j][i]) = (x, x);
        }
    }
    let low = |row: &[f64]| row.iter().enumerate().fold((f64::INFINITY, 0), |b, (j, &x)| if x < b.0 { (x, j) } else { b });
    let mut near: Vec<(f64, usize)> = c.iter().map(|r| low(r)).collect();
    while keys.len() > MAX_VARS {
        let bi = (0..keys.len()).min_by(|&a, &b| near[a].0.total_cmp(&near[b].0)).unwrap();
        let (bi, bj) = (bi.min(near[bi].1), bi.max(near[bi].1));
        let b = keys.remove(bj);
        c.remove(bj);
        c.iter_mut().for_each(|row| {
            row.remove(bj);
        });
        near.remove(bj);
        keys[bi] = (max(&keys[bi].0, &b.0), keys[bi].1.iter().chain(&b.1).copied().collect());
        for j in (0..keys.len()).filter(|&j| j != bi) {
            let x = cost(&keys[bi], &keys[j]);
            (c[bi][j], c[j][bi]) = (x, x);
        }
        for i in 0..keys.len() {
            let (x, j) = near[i];
            near[i] = if i == bi || j == bi || j == bj {
                low(&c[i])
            } else {
                let j = if j > bj { j - 1 } else { j };
                if c[i][bi] < x { (c[i][bi], bi) } else { (x, j) }
            };
        }
    }
    let mut which = vec![0; each.len()];
    for (k, key) in keys.iter().enumerate() {
        for &i in &key.1 {
            which[i] = k;
        }
    }
    let reps: Vec<Vec<i64>> = keys.into_iter().map(|k| k.0).collect();
    for (i, e) in each.iter().enumerate() {
        // the representative it fits under and may run that adds the least, if not its own
        let add = |k: usize| reps[k].iter().zip(e).map(|(r, x)| r - x).sum::<i64>();
        if let Some(k) = (0..reps.len()).filter(|&k| reps[k].iter().zip(e).all(|(r, x)| r >= x) && ok(&reps[k], &[i])).min_by_key(|&k| add(k)) {
            if add(k) < add(which[i]) || !ok(&reps[which[i]], &[i]) {
                which[i] = k;
            }
        }
    }
    (reps, which)
}

/// A pattern from each departure's place and variant (1-based), sorted by place.
fn pattern_of(deps: &[(f64, f64, u32)], which: &[usize]) -> Vec<(u32, u8)> {
    let mut p: Vec<(u32, u8)> = deps.iter().zip(which).map(|(d, &w)| (d.2, w as u8 + 1)).collect();
    p.sort_unstable();
    p
}

/// Passing-station wait resources (`Tag::Wait`) from `res`, grouped by `(slow_line, slow_run)`.
fn wait_resources_of(cap: &super::capacity::Capacity, res: impl Iterator<Item = usize>) -> BTreeMap<(u32, u8), Vec<usize>> {
    let mut by: BTreeMap<(u32, u8), Vec<usize>> = BTreeMap::new();
    for r in res {
        if cap.wait_point(r).is_some() {
            if let Some(o) = cap.users_of(r).iter().find(|u| u.owner) {
                by.entry((o.line, o.run)).or_default().push(r);
            }
        }
    }
    by
}

/// The runs of `by` in the order to work out their waits: each after the faster runs it waits for, whose trains it then sees
/// as they really run. Of runs that wait for each other round a ring, one goes first and reads the next on its average waits.
fn faster_first(cap: &super::capacity::Capacity, by: &BTreeMap<(u32, u8), Vec<usize>>) -> Vec<(u32, u8)> {
    fn visit(cap: &super::capacity::Capacity, by: &BTreeMap<(u32, u8), Vec<usize>>, run: (u32, u8), seen: &mut HashSet<(u32, u8)>, out: &mut Vec<(u32, u8)>) {
        let Some(ws) = by.get(&run) else { return };
        if !seen.insert(run) {
            return;
        }
        for p in ws.iter().filter_map(|&w| cap.plans_of(w).first()) {
            visit(cap, by, p.fast, seen, out);
        }
        out.push(run);
    }
    let (mut seen, mut out) = (HashSet::new(), vec![]);
    for &run in by.keys() {
        visit(cap, by, run, &mut seen, &mut out);
    }
    out
}

/// Shared passing-station setup for one slow run and slot (`passing_waits` and `count_end_wait_k`).
struct WaitSetup {
    base: std::sync::Arc<Profile>,
    base_holds: Vec<f64>,
    hcap: f64,
    stations: Vec<Station>,
    who: Vec<Vec<Train>>,
}

/// Build the delay-free base profile and faster-train pass list for `(l, r, lev)` from `ws`.
/// `win`: explicit `(lo, hi)` window, or `None` to size from `built.days(lat, l, r)[lev]`.
fn stations_of(
    net: &Network,
    svc: &Service,
    lats: &[Option<Lattice>],
    built: &mut Built,
    l: u32,
    r: usize,
    lev: usize,
    ws: &[usize],
    win: Option<(f64, f64)>,
) -> Option<WaitSetup> {
    let cap = &svc.cap;
    let (ls, Some(lat)) = (&svc.lines[l as usize], lats[l as usize].as_ref()) else { return None };
    // a pair where one line runs its own weekends is left averaged: its weekend trains would
    // meet trains the variants were not worked out against
    if ws.iter().any(|&w| cap.wait_point(w).is_some_and(|(f, _)| lats[f as usize].as_ref().map_or(true, |x| x.rest_on != lat.rest_on))) {
        return None;
    }
    let run = &ls.runs[r];
    let mut base_holds = run.stop_holds[lev].clone();
    for &w in ws {
        let o = cap.users_of(w).iter().find(|u| u.owner).unwrap();
        if let Some(x) = base_holds.get_mut(o.stop as usize) {
            *x -= cap.delay[w][lev];
        }
    }
    base_holds.iter_mut().for_each(|x| if *x < 1e-6 { *x = 0.0 });
    let b = built.prof(ls, l, r, &base_holds, &run.holds[lev]);
    let (lo, hi) = match win {
        Some(w) => w,
        None => {
            let days = built.days(lat, l, r);
            if days[lev].is_empty() {
                return None;
            }
            window(&days[lev], b.duration)
        }
    };
    let mut stations: BTreeMap<usize, Vec<(Pass, Train)>> = BTreeMap::new();
    let mut hcap = f64::INFINITY;
    for &w in ws {
        let (f, k) = cap.wait_point(w).unwrap();
        let o = cap.users_of(w).iter().find(|u| u.owner).unwrap();
        let Some(plan) = cap.plans_of(w).first() else { continue };
        let (fl, Some(flat)) = (&svc.lines[f as usize], lats[f as usize].as_ref()) else { continue };
        let cap_h = plan.headway_cap(net);
        hcap = hcap.min(cap_h);
        let fr = plan.fast.1 as usize;
        let k = k as usize;
        let (pt, q, nb) = (plan.points[k], plan.points[k + 1], plan.points[plan.next_passing(k)]);
        let s_leave = b.dep[o.stop as usize];
        let clear = overtake::clearance(s_leave - b.arr[o.stop as usize]);
        let run_s = reach(&b, nb.at) - s_leave;
        let s_to_q = reach(&b, q.at) - s_leave;
        let fdeps = built.around(flat, f, fr);
        let passes = stations.entry(o.stop as usize).or_default();
        for &(d, flev, hf, place, _) in fdeps.iter().filter(|x| x.0 >= lo - fl.runs[fr].prof[x.1 as usize].duration && x.0 < hi) {
            // each faster train as it runs (`lead_in`)
            let fp = fl.prof_of(fr, flev as usize, fl.runs[fr].var_at(flev as usize, place));
            let x = leave(fp, pt.fat);
            let lead = PASS_CLEAR_S.max(reach(fp, q.fat) - x + plan.spacing - s_to_q);
            passes.push((Pass { at: d + x, lead, run_f: reach(fp, nb.fat) - x, run_s, spacing: plan.spacing, clear, most: hf.min(cap_h) + lead }, Train { line: f, run: fr as u8, lev: flev, place }));
        }
    }
    let (stations, who): (Vec<(usize, f64, Vec<Pass>)>, Vec<Vec<Train>>) = stations
        .into_iter()
        .map(|(j, mut v)| {
            v.sort_by(|a, b| a.0.at.total_cmp(&b.0.at));
            let (ps, ts): (Vec<Pass>, Vec<Train>) = v.into_iter().unzip();
            ((j, b.dep[j], ps), ts)
        })
        .unzip();
    Some(WaitSetup { base: b, base_holds, hcap, stations, who })
}

/// A passing station on a slower run: the stop, when a train with no waits leaves it after its departure (s), and the
/// faster trains there (`overtake::train_waits`).
type Station = (usize, f64, Vec<Pass>);

/// Conflict-free clustering (`passing_waits` and `count_end_wait_k`) of trains that leave at `times` and wait `waits`
/// at `stations`.
fn cluster_waits(times: &[(f64, f64)], waits: &[Vec<f64>], stations: &[Station]) -> (Vec<Vec<i64>>, Vec<usize>) {
    let each: Vec<Vec<i64>> = waits.iter().map(|w| w.iter().map(|&x| step(x)).collect()).collect();
    // a train runs a merged timetable only where it meets no faster train at a station its own does not
    let secs = |k: &[i64]| k.iter().map(|&x| x as f64 * STEP_S).collect::<Vec<f64>>();
    let own: Vec<u64> = each.iter().zip(times).map(|(k, t)| overtake::conflicts(t.0, stations, &secs(k))).collect();
    cluster(&each, |k, is| {
        let k = secs(k);
        is.iter().all(|&i| overtake::conflicts(times[i].0, stations, &k) & !own[i] == 0)
    })
}

/// Slower run `(l, r)` at its passing stations `ws`: each train waits for the faster trains that would catch it. T-8089: where no longer
/// stand at the end mends it (`has_end_wait`) and the waits would lose one train its next departure
/// (`Service::hand_over`), every train of the run and slot gives up the gap behind each faster train, though never the
/// pass (`LATE_LEAD_S`). Were it only the late ones, they would leave stations before the trains ahead on their own line.
fn passing_waits(net: &Network, svc: &Service, lats: &[Option<Lattice>], built: &mut Built, (l, r): (u32, u8), ws: &[usize]) -> Vec<Timed> {
    let mut out = vec![];
    let (ls, Some(lat)) = (&svc.lines[l as usize], lats[l as usize].as_ref()) else { return out };
    let run = &ls.runs[r as usize];
    let days = built.days(lat, l, r as usize);
    for lev in net.slots() {
        let deps = &days[lev];
        if deps.is_empty() {
            continue;
        }
        let Some(setup) = stations_of(net, svc, lats, built, l, r as usize, lev, ws, None) else { continue };
        let times: Vec<(f64, f64)> = deps.iter().map(|d| (d.0, d.1.min(setup.hcap))).collect();
        let mut stations = setup.stations;
        let mut waits = overtake::train_waits(&times, &stations);
        if !ls.is_loop() && !ls.one_way && !has_end_wait(net, svc, l as usize, lev) {
            let lost = built.lost(svc, lat, l, r as usize);
            let room = run.prof[lev].duration + loss_slack(net, svc, l as usize, r as usize, lev) + ls.early_s(net, l)[r as usize];
            let own = |w: &[f64]| setup.base.duration + w.iter().map(|&x| step(x)).sum::<i64>() as f64 * STEP_S;
            if waits.iter().enumerate().any(|(i, w)| own(w) > room - lost_at(&lost, lev, i)) {
                for p in stations.iter_mut().flat_map(|s| s.2.iter_mut()) {
                    p.most += LATE_LEAD_S - p.lead;
                    p.lead = LATE_LEAD_S;
                }
                waits = overtake::train_waits(&times, &stations);
            }
        }
        let (reps, which) = cluster_waits(&times, &waits, &stations);
        note_waits(&mut built.pairs, (l, r, lev as u8), &deps, &waits, &stations, &setup.who);
        let vars = reps
            .iter()
            .map(|rep| {
                let mut sh = setup.base_holds.clone();
                for ((j, ..), &w) in stations.iter().zip(rep) {
                    sh[*j] += w as f64 * STEP_S;
                }
                let prof = built.prof(ls, l, r as usize, &sh, &run.holds[lev]);
                Variant { stop_holds: sh, holds: run.holds[lev].clone(), prof }
            })
            .collect();
        out.push(Timed { line: l, run: r as usize, lev, vars, pattern: pattern_of(&deps, &which) });
    }
    out
}

/// T-3929 / T-4858: a faster run behind one or more slower runs on stretches with passing stations
/// (`FOLLOW_PASSING`). The slower trains step aside only from the first passing station on, so a
/// faster train reaching the stretch close behind a slower one catches it on the way there,
/// whatever the two lines' phases (they drift wherever the rates are no simple ratio). Such a train
/// is timed behind it to that station (`follow_one`), reaching it `LEAD_IN_CLEAR_S` after the
/// slower one: a loss on top of the slot's timetable, no more than its stand at the far end allows.
/// The rest run the slot's timetable. A run with none to time is left alone.
fn lead_in(net: &Network, svc: &Service, lats: &[Option<Lattice>], built: &mut Built, res: &[usize]) -> Vec<Timed> {
    let cap = &svc.cap;
    let by = follow_by_owner(cap, res);
    let mut out = vec![];
    for (&(f, fr), rs) in &by {
        let fl = &svc.lines[f as usize];
        let Some(flat) = lats[f as usize].as_ref() else { continue };
        let frun = &fl.runs[fr as usize];
        // Collect all `FOLLOW_PASSING` plans for this faster run (supporting multiple slower lines with different
        // destinations sharing a trunk, or multiple stretches along the run).
        let mut items: Vec<(super::capacity::User, &overtake::Plan, overtake::Point)> = vec![];
        for &rr in rs {
            let us = cap.users_of(rr);
            let mut p_iter = cap.plans_of(rr).iter();
            for u in us.iter().filter(|u| !u.owner) {
                if u.stop != FOLLOW_PASSING {
                    continue;
                }
                let Some(plan) = p_iter.next() else { continue };
                let Some(slat) = lats[u.line as usize].as_ref() else { continue };
                if flat.rest_on != slat.rest_on {
                    continue;
                }
                let Some(p1) = plan.points.iter().find(|p| p.passing).copied() else { continue };
                items.push((*u, plan.as_ref(), p1));
            }
        }
        if items.is_empty() {
            continue;
        }
        // Group plans sharing the same `(a, p1.fat)` lead-in stretch (e.g. multiple locals sharing a trunk);
        // pick the first stretch along the run if disjoint stretches exist (most runs have one).
        items.sort_by(|x, y| x.1.at[1].total_cmp(&y.1.at[1]).then_with(|| x.2.fat.total_cmp(&y.2.fat)));
        let (a, p1_fat) = (items[0].1.at[1], items[0].2.fat);
        items.retain(|x| (x.1.at[1] - a).abs() < 1.0 && (x.2.fat - p1_fat).abs() < 1.0);
        // Merge stop offsets before `p1` from all plans in the group (exact `plan.at[0] - plan.at[1]` delta per plan,
        // so a siding or outer track of different length into `p1` never shifts `a`).
        let mut xs: Vec<f64> = vec![a];
        for &(_, plan, p1) in &items {
            xs.extend(plan.points.iter().take_while(|p| !p.passing).map(|p| p.fat).filter(|&x| x > a + 1.0 && x < p1.fat - 1.0));
        }
        xs.sort_by(f64::total_cmp);
        xs.dedup_by(|x, y| (*x - *y).abs() < 1.0);
        xs.push(p1_fat);
        let spacing = items.iter().map(|x| x.1.spacing).fold(0.0, f64::max);
        let slow_deps_all: Vec<_> = items.iter().map(|&(su, _, _)| built.around(lats[su.line as usize].as_ref().unwrap(), su.line, su.run as usize)).collect();
        let days = built.days(flat, f, fr as usize);
        let lost = built.lost(svc, flat, f, fr as usize);
        for lev in net.slots() {
            if flat.tph[lev] <= 0.0 || !items.iter().any(|&(su, _, _)| lats[su.line as usize].as_ref().is_some_and(|s| s.tph[lev] > 0.0)) {
                continue;
            }
            let deps = &days[lev];
            if deps.is_empty() {
                continue;
            }
            let slack = loss_slack(net, svc, f as usize, fr as usize, lev);
            let room = slack - 2.0 * STEP_S;
            if room <= 0.0 {
                continue;
            }
            let e0 = &frun.prof[lev];
            let (lo, hi) = window(&deps, e0.duration);
            let e_at: Vec<f64> = xs.iter().map(|&x| reach(e0, x)).collect();
            // the slower trains leaving each node, and at the passing station their arrival and
            // `LEAD_IN_CLEAR_S` (in `follow_one`'s terms, less the spacing it adds); no spacing at
            // the stretch's start, as in the plan (`Plan::sweep`), so its offsets time no one
            let mut slow: Vec<Slow> = vec![];
            for (&(su, plan, p1), slow_deps) in items.iter().zip(&slow_deps_all) {
                let slat = lats[su.line as usize].as_ref().unwrap();
                if slat.tph[lev] <= 0.0 {
                    continue;
                }
                let sl = &svc.lines[su.line as usize];
                let srun = &sl.runs[su.run as usize];
                let delta = plan.at[0] - plan.at[1];
                // T-5527: from a terminal both leave with no stop before `a`, the order they leave in (they part only over its
                // scissors, where the quicker way through could put the later train first)
                let throat = sl.stop_node(su.run as usize, 0) == fl.stop_node(fr as usize, 0)
                    && frun.stop_s.get(1).is_some_and(|&s| a < s)
                    && srun.stop_s.get(1).is_some_and(|&s| a + delta < s);
                for &(d, slev, _, place, _) in slow_deps.iter().filter(|x| x.0 >= lo - srun.prof[x.1 as usize].duration && x.0 < hi) {
                    let p = &srun.prof[slev as usize];
                    let mut t: Vec<f64> = xs.iter().map(|&x| d + leave(p, x + delta)).collect();
                    t[0] = f64::NEG_INFINITY;
                    *t.last_mut().unwrap() = d + reach(p, p1.at) + LEAD_IN_CLEAR_S - spacing;
                    slow.push((d + reach(p, a + delta), t, Train { line: su.line, run: su.run, lev: slev, place }, if throat { d } else { f64::INFINITY }));
                }
            }
            slow.sort_by(|x, y| x.0.total_cmp(&y.0));
            // (a moved train's room is what its move leaves: `train_lost`)
            let each: Vec<(f64, f64, f64)> = deps
                .iter()
                .enumerate()
                .map(|(n, &(d, _, _))| {
                    let e: Vec<f64> = e_at.iter().map(|t| d + t).collect();
                    let cap_room = (room - step(lost_at(&lost, lev, n)) as f64 * STEP_S).max(0.0);
                    fit_one(&xs, &e, e[0], d, &slow, spacing, cap_room)
                })
                .collect();
            note_follow(&mut built.pairs, (f, fr, lev as u8), &deps, &each, e_at[0], &slow);
            if each.iter().all(|x| step(x.0) == 0 && step(x.2) == 0) {
                continue;
            }
            let items: Vec<_> = each.iter().enumerate().map(|(n, &(st, x0, dl))| (st, x0, dl, lost_at(&lost, lev, n), 0)).collect();
            let (reps, which) = cluster_follow(&items);
            // T-5527: enforce the target loss by `p1` so spread holds don't bleed past `p1`
            let retry = FollowRetry { base_sh: &frun.stop_holds[lev], base_holds: &frun.holds[lev], stand_at: a, span_end: p1_fat, base_dur: e0.duration, max_tries: 8, want_at: Some((p1_fat, reach(e0, p1_fat))) };
            let vars = reps.iter().map(|&(stand, x0, d, lost_s, _)| fit_variant(fl, built, f, fr as usize, &retry, stand, x0, d, (slack - lost_s).max(0.0))).collect();
            out.push(Timed { line: f, run: fr as usize, lev, vars, pattern: pattern_of(&deps, &which) });
        }
    }
    out
}

/// One faster train behind the slower train ahead on a stretch with nowhere to pass: a stand at
/// the stretch's start where it reaches it too close, then from `x0` on slower running that loses
/// `delay`, so it is never within the spacing of the slower train at a node of the stretch. `e`:
/// its times at the stretch's start and at each node checked (`xs`, offsets in its run), with no
/// following loss; `s`: the slower train's there. Returns (stand, x0, delay).
fn follow_one(xs: &[f64], e: &[f64], s: &[f64], spacing: f64) -> (f64, f64, f64) {
    let stand = (s[0] + spacing - e[0]).max(0.0);
    let short: Vec<f64> = (0..xs.len()).map(|i| s[i] + spacing - e[i] - stand).collect();
    let Some(first) = (1..xs.len()).find(|&i| short[i] > 0.0) else { return (stand, xs[0], 0.0) };
    let end = xs[xs.len() - 1];
    // slower running from a node before it first comes too close, whichever loses least: it runs
    // at its own speed up to there (a loss spread from x0 to the end is taken as even by distance)
    let mut best = (f64::INFINITY, xs[0]);
    for j in 0..first {
        let x0 = xs[j];
        let d = (j + 1..xs.len()).map(|i| short[i] / ((xs[i] - x0) / (end - x0)).max(1e-6)).fold(0.0, f64::max);
        if d < best.0 {
            best = (d, x0);
        }
    }
    (stand, best.1, best.0)
}

/// Faster runs timetabled together with the one slower run on a stretch with no passing station
/// (`FOLLOW_TIMED`, T-2419): each train timed behind the slower train ahead of it.
fn following(net: &Network, svc: &Service, lats: &[Option<Lattice>], built: &mut Built, res: &[usize]) -> Vec<Timed> {
    let cap = &svc.cap;
    // per faster run, its following losses: only a run with one, behind one slower run, is timed
    let by = follow_by_owner(cap, res);
    let mut out = vec![];
    for (&(f, fr), rs) in &by {
        let [rr] = rs[..] else { continue };
        let us = cap.users_of(rr);
        let o = *us.iter().find(|u| u.owner).unwrap();
        let slow: Vec<_> = us.iter().filter(|u| !u.owner).collect();
        let [su] = slow[..] else { continue };
        if su.stop != FOLLOW_TIMED {
            continue;
        }
        let fl = &svc.lines[f as usize];
        let sl = &svc.lines[su.line as usize];
        let (Some(flat), Some(slat)) = (lats[f as usize].as_ref(), lats[su.line as usize].as_ref()) else { continue };
        if flat.rest_on != slat.rest_on {
            continue;
        }
        let (frun, srun) = (&fl.runs[fr as usize], &sl.runs[su.run as usize]);
        // a run already timed train by train at a passing station keeps that
        if frun.vars.iter().any(|v| !v.is_empty()) {
            continue;
        }
        let (a, b, spacing) = (o.at, o.occ, su.at);
        // the slower run's offset where the faster run's is `a`: the same track entry
        let Some(i0) = frun.seg_off.iter().position(|&x| x == a) else { continue };
        let js: Vec<usize> = (0..srun.segs.len()).filter(|&j| srun.segs[j] == frun.segs[i0] && (i0 + 1 >= frun.segs.len() || srun.segs.get(j + 1) == frun.segs.get(i0 + 1))).collect();
        let [j0] = js[..] else { continue };
        let delta = srun.seg_off[j0] - a;
        let mut xs: Vec<f64> = vec![a];
        xs.extend(frun.node_s.iter().copied().filter(|&x| x > a + 1.0 && x < b - 1.0));
        xs.push(b);
        let slow_deps = built.around(slat, su.line, su.run as usize);
        let days = built.days(flat, f, fr as usize);
        let lost = built.lost(svc, flat, f, fr as usize);
        let slow_timed = sl.timed.is_some() && sl.timed == Some(slat.timing_key(&svc.moves_of(su.line as usize)));
        for lev in net.slots() {
            if flat.tph[lev] <= 0.0 || slat.tph[lev] <= 0.0 {
                continue;
            }
            let deps = &days[lev];
            if deps.is_empty() {
                continue;
            }
            // its holds without the averaged following loss
            let d_mean = cap.delay[rr][lev];
            let mut holds = frun.holds[lev].clone();
            if d_mean > 0.0 {
                let want = Hold { s: a, delay: d_mean, span: (b - a).max(0.0) };
                if let Some(i) = holds.iter().position(|h| *h == want) {
                    holds.remove(i);
                }
            }
            let e0 = built.prof(fl, f, fr as usize, &frun.stop_holds[lev], &holds);
            // the most a train may lose here: its round trip and fleet are sized on the averaged
            // loss, so one losing more than its stand at the far end allows over that (less
            // `TURN_MIN_S`) would miss its next departure and another train be drawn for it; past
            // this it is held behind the slower train on screen (the train guard), as before
            let slack = loss_slack(net, svc, f as usize, fr as usize, lev);
            let room = d_mean + slack - 2.0 * STEP_S;
            let (lo, hi) = window(&deps, e0.duration);
            // the faster train reaching each node, the slower one leaving it
            let e_at: Vec<f64> = xs.iter().map(|&x| reach(&e0, x)).collect();
            // the slower trains as they run (their own variants included), by when they reach the start
            let mut slow: Vec<Slow> = slow_deps
                .iter()
                .filter(|x| x.0 >= lo - srun.prof[x.1 as usize].duration && x.0 < hi)
                .map(|&(d, slev, _, place, _)| {
                    let var = if slow_timed { srun.var_at(slev as usize, place) } else { 0 };
                    let p = sl.prof_of(su.run as usize, slev as usize, var);
                    (d + reach(p, a + delta), xs.iter().map(|&x| d + leave(p, x + delta)).collect(), Train { line: su.line, run: su.run, lev: slev, place }, f64::INFINITY)
                })
                .collect();
            slow.sort_by(|x, y| x.0.total_cmp(&y.0));
            let each: Vec<(f64, f64, f64)> = deps
                .iter()
                .enumerate()
                .map(|(n, &(d, _, _))| {
                    let e: Vec<f64> = e_at.iter().map(|t| d + t).collect();
                    let cap_room = (room - step(lost_at(&lost, lev, n)) as f64 * STEP_S).max(0.0);
                    fit_one(&xs, &e, e[0], d, &slow, spacing, cap_room)
                })
                .collect();
            note_follow(&mut built.pairs, (f, fr, lev as u8), &deps, &each, e_at[0], &slow);
            // told apart by stand and loss, each in whole steps, and where the loss starts
            let items: Vec<_> = each.iter().enumerate().map(|(n, &(st, x0, dl))| (st, x0, dl, lost_at(&lost, lev, n), 0)).collect();
            let (reps, which) = cluster_follow(&items);
            // base_dur is the slot's averaged profile (`frun.prof[lev]`), not `e0` (which removed `d_mean`)
            let retry = FollowRetry { base_sh: &frun.stop_holds[lev], base_holds: &holds, stand_at: a, span_end: b, base_dur: frun.prof[lev].duration, max_tries: 4, want_at: None };
            let vars = reps.iter().map(|&(stand, x0, d, lost_s, _)| fit_variant(fl, built, f, fr as usize, &retry, stand, x0, d, (slack - lost_s).max(0.0))).collect();
            out.push(Timed { line: f, run: fr as usize, lev, vars, pattern: pattern_of(&deps, &which) });
        }
    }
    out
}

/// T-4858: faster trains catching a slower train past the last passing station of a `FOLLOW_PASSING`
/// stretch (e.g. a single passing station in the middle of a corridor, or a slower train that hit its
/// wait cap / floor there): timed behind that slower train from the last passing station to the end
/// of the shared stretch, preserving any `lead_in` holds before the first passing station.
fn tail_follow(net: &Network, svc: &Service, lats: &[Option<Lattice>], built: &mut Built, res: &[usize]) -> Vec<Timed> {
    let cap = &svc.cap;
    // Skip any run that itself owns passing waits (a 3-tier middle line keeps its own passing waits); a line's waits
    // and losses are in one cluster, so `res` holds them all
    let mut has_waits: std::collections::HashSet<(u32, u8)> = Default::default();
    for &r in res {
        if cap.wait_point(r).is_some() {
            if let Some(o) = cap.users_of(r).iter().find(|u| u.owner) {
                has_waits.insert((o.line, o.run));
            }
        }
    }
    let mut by = follow_by_owner(cap, res);
    by.retain(|k, _| !has_waits.contains(k));
    let mut out = vec![];
    for (&(f, fr), rs) in &by {
        let fl = &svc.lines[f as usize];
        let Some(flat) = lats[f as usize].as_ref() else { continue };
        let frun = &fl.runs[fr as usize];
        let mut items: Vec<(super::capacity::User, &overtake::Plan, usize)> = vec![];
        for &rr in rs {
            let us = cap.users_of(rr);
            let mut p_iter = cap.plans_of(rr).iter();
            for u in us.iter().filter(|u| !u.owner) {
                if u.stop != FOLLOW_PASSING {
                    continue;
                }
                let Some(plan) = p_iter.next() else { continue };
                let Some(slat) = lats[u.line as usize].as_ref() else { continue };
                if flat.rest_on != slat.rest_on {
                    continue;
                }
                let Some(last_p) = plan.points.iter().rposition(|p| p.passing) else { continue };
                let end = plan.points.last().unwrap();
                if end.fat <= plan.points[last_p].fat + 1.0 {
                    continue;
                }
                items.push((*u, plan.as_ref(), last_p));
            }
        }
        if items.is_empty() {
            continue;
        }
        items.sort_by(|x, y| x.1.points[x.2].fat.total_cmp(&y.1.points[y.2].fat));
        let p_last_fat = items[0].1.points[items[0].2].fat;
        let end_fat = items[0].1.points.last().unwrap().fat;
        items.retain(|x| (x.1.points[x.2].fat - p_last_fat).abs() < 1.0 && (x.1.points.last().unwrap().fat - end_fat).abs() < 1.0);
        let mut xs: Vec<f64> = vec![p_last_fat];
        for &(_, plan, lp) in &items {
            xs.extend(plan.points[lp + 1..plan.points.len() - 1].iter().map(|p| p.fat).filter(|&x| x > p_last_fat + 1.0 && x < end_fat - 1.0));
        }
        xs.sort_by(f64::total_cmp);
        xs.dedup_by(|x, y| (*x - *y).abs() < 1.0);
        xs.push(end_fat);
        let spacing = items.iter().map(|x| x.1.spacing).fold(0.0, f64::max);
        let slow_deps_all: Vec<_> = items.iter().map(|&(su, _, _)| built.around(lats[su.line as usize].as_ref().unwrap(), su.line, su.run as usize)).collect();
        let days = built.days(flat, f, fr as usize);
        let lost = built.lost(svc, flat, f, fr as usize);
        for lev in net.slots() {
            if flat.tph[lev] <= 0.0 || !items.iter().any(|&(su, _, _)| lats[su.line as usize].as_ref().is_some_and(|s| s.tph[lev] > 0.0)) {
                continue;
            }
            let deps = &days[lev];
            if deps.is_empty() {
                continue;
            }
            let slack = loss_slack(net, svc, f as usize, fr as usize, lev);
            let e_base = &frun.prof[lev];
            let (lo, hi) = window(&deps, e_base.duration);
            let mut slow: Vec<Slow> = vec![];
            for (&(su, plan, lp), slow_deps) in items.iter().zip(&slow_deps_all) {
                let slat = lats[su.line as usize].as_ref().unwrap();
                if slat.tph[lev] <= 0.0 {
                    continue;
                }
                let sl = &svc.lines[su.line as usize];
                let srun = &sl.runs[su.run as usize];
                let slow_timed = sl.timed.is_some() && sl.timed == Some(slat.timing_key(&svc.moves_of(su.line as usize)));
                let p_last_at = plan.points[lp].at;
                let end_at = plan.points.last().unwrap().at;
                // Map each `x` in `xs` to `srun`'s offset via the plan's own points (exact even after detours)
                let tail_pts = &plan.points[lp..];
                let s_off: Vec<f64> = xs
                    .iter()
                    .map(|&x| {
                        tail_pts
                            .iter()
                            .min_by(|a, b| (a.fat - x).abs().total_cmp(&(b.fat - x).abs()))
                            .map_or(end_at, |pt| pt.at + (x - pt.fat))
                    })
                    .collect();
                for &(d, slev, _, place, _) in slow_deps.iter().filter(|x| x.0 >= lo - srun.prof[x.1 as usize].duration && x.0 < hi) {
                    let var = if slow_timed { srun.var_at(slev as usize, place) } else { 0 };
                    let p = sl.prof_of(su.run as usize, slev as usize, var);
                    let s_dep = d + leave(p, p_last_at);
                    let mut t: Vec<f64> = s_off.iter().map(|&sx| d + leave(p, sx)).collect();
                    t[0] = f64::NEG_INFINITY;
                    slow.push((s_dep, t, Train { line: su.line, run: su.run, lev: slev, place }, f64::INFINITY));
                }
            }
            slow.sort_by(|x, y| x.0.total_cmp(&y.0));
            if slow.is_empty() {
                continue;
            }
            let each: Vec<(f64, f64, f64, f64, u8)> = deps
                .iter()
                .enumerate()
                .map(|(n, &(d, _, place))| {
                    let v0 = frun.var_at(lev, place);
                    let e0 = fl.prof_of(fr as usize, lev, v0);
                    let used = (e0.duration - e_base.duration).max(0.0);
                    let lost_v = lost_at(&lost, lev, n);
                    let room = (slack - used - 2.0 * STEP_S - step(lost_v) as f64 * STEP_S).max(0.0);
                    if room <= 0.0 {
                        return (0.0, p_last_fat, 0.0, lost_v, v0);
                    }
                    let e: Vec<f64> = xs.iter().map(|&x| d + reach(e0, x)).collect();
                    // Slower train ahead after `p_last`: the last slower train that left `p_last` before `f` passes `p_last`
                    let f_pass = d + leave(e0, p_last_fat);
                    let (st, x0, dl) = fit_one(&xs, &e, f_pass, d, &slow, spacing, room);
                    (st, x0, dl, lost_v, v0)
                })
                .collect();
            if each.iter().all(|x| step(x.0) == 0 && step(x.2) == 0) {
                continue;
            }
            // Keep existing `lead_in` variant `v0` separate when clustering so lead-in holds are preserved
            let (reps, which) = cluster_follow(&each);
            let vars = reps
                .iter()
                .map(|&(stand, x0, d, lost_s, v0)| {
                    let (base_holds, base_sh) = if v0 == 0 {
                        (&frun.holds[lev], &frun.stop_holds[lev])
                    } else {
                        (&frun.vars[lev][v0 as usize - 1].holds, &frun.vars[lev][v0 as usize - 1].stop_holds)
                    };
                    let retry = FollowRetry { base_sh, base_holds, stand_at: p_last_fat, span_end: end_fat, base_dur: e_base.duration, max_tries: 4, want_at: None };
                    fit_variant(fl, built, f, fr as usize, &retry, stand, x0, d, (slack - lost_s).max(0.0))
                })
                .collect();
            out.push(Timed { line: f, run: fr as usize, lev, vars, pattern: pattern_of(&deps, &which) });
        }
    }
    out
}

/// A slower train a faster one is timed behind (`lead_in`, `following`): when it reaches the stretch's start, its times at
/// the nodes checked, the train, and when it left a terminal it shares with the faster one with no stop between (infinite
/// for none).
type Slow = (f64, Vec<f64>, Train, f64);

/// How many of `slow` (sorted by when they reach the stretch's start) are ahead of a faster train reaching it at `at`,
/// having left at `d`: those there before it, and any later one that left a shared terminal no later.
fn slow_ahead(slow: &[Slow], at: f64, d: f64) -> usize {
    let i = slow.partition_point(|s| s.0 <= at);
    slow[i..].iter().rposition(|s| s.3 <= d).map_or(i, |j| i + j + 1)
}

/// T-4548: the pairs of faster trains timed behind the slower train ahead of them (`follow_one`'s stand and loss, `each`, per
/// departure of `deps`), each with that train: `slow` by when its train reaches the stretch, `e0` when a faster one with no
/// departure delay does.
fn note_follow(out: &mut HashMap<u32, Vec<Pair>>, (f, fr, lev): (u32, u8, u8), deps: &[(f64, f64, u32)], each: &[(f64, f64, f64)], e0: f64, slow: &[Slow]) {
    for (&(d, _, place), &(st, _, dl)) in deps.iter().zip(each) {
        if step(st) == 0 && step(dl) == 0 || place == NO_PLACE {
            continue;
        }
        let i = slow_ahead(slow, d + e0, d);
        if let Some(s) = i.checked_sub(1).map(|i| slow[i].2).filter(|s| s.place != NO_PLACE) {
            out.entry(f).or_default().push(Pair { timed: Train { line: f, run: fr, lev, place }, other: s });
        }
    }
}

/// T-4548: the pairs of slower trains with the faster train each waits for (the pass that set the time it leaves a station at,
/// `overtake::train_waits`), `who` being the trains of `stations`' passes.
fn note_waits(out: &mut HashMap<u32, Vec<Pair>>, (l, r, lev): (u32, u8, u8), deps: &[(f64, f64, u32)], waits: &[Vec<f64>], stations: &[Station], who: &[Vec<Train>]) {
    for (&(d, _, place), ws) in deps.iter().zip(waits) {
        let mut acc = 0.0;
        for (((_, off, passes), ids), &w) in stations.iter().zip(who).zip(ws) {
            acc += w;
            if step(w) == 0 || place == NO_PLACE {
                continue;
            }
            let leaves = d + off + acc;
            if let Some(i) = passes.iter().position(|p| (p.at + p.lead - leaves).abs() < 1e-3).filter(|&i| ids[i].place != NO_PLACE) {
                out.entry(l).or_default().push(Pair { timed: Train { line: l, run: r, lev, place }, other: ids[i] });
            }
        }
    }
}

/// Group `is_follow` resources by their owning faster `(line, run)`.
fn follow_by_owner(cap: &super::capacity::Capacity, res: &[usize]) -> BTreeMap<(u32, u8), Vec<usize>> {
    let mut by: BTreeMap<(u32, u8), Vec<usize>> = BTreeMap::new();
    for &r in res.iter().filter(|&&r| cap.is_follow(r)) {
        if let Some(o) = cap.users_of(r).iter().find(|u| u.owner) {
            by.entry((o.line, o.run)).or_default().push(r);
        }
    }
    by
}

/// Fit one faster train behind the slower train ahead (`slow_ahead` + `follow_one`), capped to `room`.
/// Does not short-circuit on `room <= 0`: `lead_in` and `following` still pick `x0` from `follow_one`.
fn fit_one(xs: &[f64], e: &[f64], at: f64, d: f64, slow: &[Slow], spacing: f64, room: f64) -> (f64, f64, f64) {
    let i = slow_ahead(slow, at, d);
    if i == 0 {
        return (0.0, xs[0], 0.0);
    }
    let (st, x0, dl) = follow_one(xs, e, &slow[i - 1].1, spacing);
    let over = st + dl - room;
    if over <= 0.0 {
        return (st, x0, dl);
    }
    let d2 = (dl - over).max(0.0);
    ((st - (over - (dl - d2))).max(0.0), x0, d2)
}

/// Retry parameters for building a follow-timed variant (`lead_in`, `following`, `tail_follow`).
struct FollowRetry<'a> {
    base_sh: &'a [f64],
    base_holds: &'a [Hold],
    stand_at: f64,
    span_end: f64,
    base_dur: f64,
    max_tries: u8,
    want_at: Option<(f64, f64)>,
}

/// Build one follow-timed variant, shortening delay then stand until its profile fits `slack`
/// (and, when `want_at` is set, keeping the T-5527 target loss at that offset).
fn fit_variant(
    fl: &LineSvc,
    built: &mut Built,
    f: u32,
    fr: usize,
    cfg: &FollowRetry<'_>,
    mut stand: f64,
    x0: f64,
    mut d: f64,
    slack: f64,
) -> Variant {
    let mut tries = 0u8;
    let mut want = stand + d;
    loop {
        let mut h = cfg.base_holds.to_vec();
        if stand > 0.0 {
            h.push(Hold { s: cfg.stand_at, delay: stand, span: 0.0 });
        }
        if d > 0.0 {
            h.push(Hold { s: x0, delay: d, span: (cfg.span_end - x0).max(0.0) });
        }
        h.sort_by(|x, y| x.s.total_cmp(&y.s).then(x.delay.total_cmp(&y.delay)));
        let prof = built.prof(fl, f, fr, cfg.base_sh, &h);
        let over = prof.duration - cfg.base_dur - slack + 1.0;
        tries += 1;
        if let Some((at, base_reach)) = cfg.want_at {
            let short = want - (reach(&prof, at) - base_reach);
            if short > 0.5 && -over > 0.5 && tries <= cfg.max_tries {
                stand += short.min(-over);
                continue;
            }
        }
        if over <= 0.0 || tries > cfg.max_tries || stand + d <= 0.0 {
            break Variant { stop_holds: cfg.base_sh.to_vec(), holds: h, prof };
        }
        let d2 = (d - over).max(0.0);
        stand = (stand - (over - (d - d2))).max(0.0);
        d = d2;
        want = want.min(stand + d);
    }
}

/// `cluster` for following keys `(stand, x0, delay, lost, v0)`: alike ones merge to the larger stand
/// and delay and the earlier start, keeping unlike `(lost, v0)` apart as a last resort. Trains with
/// neither stand nor delay run one timetable whatever their start and `lost`, so their keys share the
/// smallest of each (the latest start, 0), which moves nothing they merge with.
fn cluster_follow(items: &[(f64, f64, f64, f64, u8)]) -> (Vec<(f64, f64, f64, f64, u8)>, Vec<usize>) {
    let mut starts: Vec<f64> = items.iter().map(|x| x.1).collect();
    starts.sort_by(f64::total_cmp);
    starts.dedup();
    // an earlier start is the larger key's part, as `cluster` merges by the larger part
    let keys: Vec<Vec<i64>> = items
        .iter()
        .map(|&(st, x0, dl, lost, v0)| {
            let (start, lost) = if step(st) == 0 && step(dl) == 0 { (starts.len() - 1, 0) } else { (starts.iter().position(|&s| s == x0).unwrap(), step(lost)) };
            vec![step(st), -(start as i64), step(dl), lost, v0 as i64]
        })
        .collect();
    // (by what each train did lose: one with no stand or delay may not take on another's past its room)
    let (reps, which) = cluster(&keys, |m, is| is.iter().all(|&i| step(items[i].3) == m[3] && keys[i][4] == m[4]));
    let mut out: Vec<_> = reps.into_iter().map(|k| (k[0] as f64 * STEP_S, starts[(-k[1]) as usize], k[2] as f64 * STEP_S, 0.0f64, k[4] as u8)).collect();
    // the most any of its trains did lose, which the key of one with no stand or delay leaves out
    for (x, &k) in items.iter().zip(&which) {
        out[k].3 = out[k].3.max(step(x.3) as f64 * STEP_S);
    }
    (out, which)
}

#[cfg(test)]
mod tests;

//! One owner for which platforms a turning run end uses (`Network::end_turn`, T-7000), the finder of the ways between a
//! line's runs and a platform track (`Network::turn_ways`, T-7911), and where the crossovers of a lacking way could go
//! (`Network::turn_tries`).

use super::{entry, entry_field, part_field, path_dir, path_edge, path_key, Network, PathEntry, View};
use crate::track::compile::{TrackId, WAY_AB, WAY_BA};
use crate::track::derived::PathStretch;
use crate::track::runs::RunStop;
use crate::track::shunt::WALK_LEGS;
use crate::track::throat::{Fit, THROAT_MAX_M};

/// A path between one of a line's runs and a platform the run's own route does not use, in the direction trains run it.
#[derive(Clone, Debug, PartialEq)]
pub struct AltWay {
    pub entries: Vec<PathEntry>,
    /// Index in the run's path where this way joins it.
    pub join_idx: u32,
    /// Metres from the start of `path[join_idx]` to the join point, or `None` when joining at the end of
    /// `path[join_idx]` (`seg_off[join_idx + 1]`).
    pub join_off: Option<f64>,
}

/// Where a line's run turns back at a stop on a piece of 2+ tracks: the track `slot_in` it arrives on and the track
/// `slot_out` across the crossover it leaves on.
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct TurnNeed {
    pub(in crate::track) station: u32,
    pub(in crate::track) edge: u32,
    pub(in crate::track) dir_in: u32,
    pub(in crate::track) slot_in: usize,
    pub(in crate::track) slot_out: usize,
    pub(in crate::track) is_terminal: bool,
}

impl TurnNeed {
    /// A train arriving at `station` on `edge` in direction `dir_in` on `slot_in` and leaving on `slot_out`.
    pub(in crate::track) fn at(net: &Network, station: u32, edge: u32, dir_in: u32, slot_in: usize, slot_out: usize) -> TurnNeed {
        let is_terminal = net.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        TurnNeed { station, edge, dir_in, slot_in, slot_out, is_terminal }
    }
}

/// Where a run ends at a station on a piece of 2+ tracks.
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct EndStand {
    pub(in crate::track) station: u32,
    pub(in crate::track) edge: u32,
    pub(in crate::track) dir_in: u32,
    /// The station's side it arrives at (`Network::arrive_side`).
    pub(in crate::track) side: u8,
    /// The track it arrives on.
    pub(in crate::track) slot: usize,
    pub(in crate::track) terminal: bool,
}

/// Where a walk out from a platform starts: the piece, the place along it, its direction, and the two tracks.
pub(in crate::track) type TurnStart = (u32, f64, bool, [usize; 2]);

/// A crossover that could give a platform the way in or out it lacks: between `need`'s two tracks, the first spot out from
/// `start`, the way trains take it on their way in where `facing`.
#[derive(Clone, Copy, Debug)]
pub(in crate::track) struct TurnTry {
    pub(in crate::track) need: TurnNeed,
    pub(in crate::track) start: TurnStart,
    pub(in crate::track) facing: bool,
    /// Both crossovers there at once, one each way, at this place of `Network::past_joints`, that far out from the platform,
    /// m: one alone may open no way.
    pub(in crate::track) past: Option<(usize, f64)>,
}

/// Where `ways` (in, out) lacks just one: whether that is the way out, and the other.
fn lacks_one(ways: &[Option<AltWay>; 2]) -> Option<(bool, &AltWay)> {
    match ways {
        [Some(way), None] => Some((true, way)),
        [None, Some(way)] => Some((false, way)),
        _ => None,
    }
}

impl TurnTry {
    /// The crossover between the two tracks of `start`, the first of them arriving.
    pub(in crate::track) fn from_start(station: u32, start: TurnStart, facing: bool) -> TurnTry {
        let (edge, _, fwd, [slot_in, slot_out]) = start;
        TurnTry { need: TurnNeed { station, edge, dir_in: u32::from(fwd), slot_in, slot_out, is_terminal: true }, start, facing, past: None }
    }

    /// How far out from the platform `start` lies, m.
    pub(in crate::track) fn from_m(&self) -> f64 {
        self.past.map_or(0.0, |x| x.1)
    }

    /// The one crossover here (whether it is the facing one) that can help a platform with these `ways`. Past a joint one can't
    /// where both are lacking.
    fn helps(&self, ways: &[Option<AltWay>; 2]) -> Option<bool> {
        if self.past.is_none() { Some(self.facing) } else { lacks_one(ways).map(|(leaves, _)| !leaves) }
    }
}

/// A platform besides the route's own that a turning end uses.
#[derive(Clone, Debug, PartialEq)]
pub struct EndAlt {
    /// `track`'s key.
    pub key: u8,
    pub track: TrackId,
    /// Leaves the arriving run and ends at the stop on `track`.
    pub way_in: AltWay,
    /// Leaves the stop on `track` and joins the departing run.
    pub way_out: AltWay,
}

/// How far `Network::track_ways` has come from a platform.
struct Reach {
    node: u32,
    /// The end of the last piece at `node`, and the slot there.
    code: u32,
    slot: usize,
    dist: f64,
    crossovers: u32,
    entries: Vec<PathEntry>,
}

fn place(p: PathEntry) -> (u32, u8, u32) {
    (path_edge(p), path_key(p), part_field(p))
}

/// Why a turning end at a station with several platforms uses one, or fewer than its list. The numbers go to the app (`END_WHY` in `app/src/game/endWhy.ts`),
/// which shows the highest where a station's ends differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndWhy {
    /// Trains leave the platform forward: they turn beyond the station.
    Past = 1,
    NoTerminal = 2,
    MissingCrossover = 4,
    /// A leg of the Terminal's crossover is missing and has no room.
    NoRoom = 5,
}

impl EndWhy {
    /// `why` as the app reads it, 0 for none.
    pub fn code(why: Option<EndWhy>) -> f64 {
        why.map_or(0.0, |w| w as u8 as f64)
    }
}

/// Which platforms a run's turning end uses, decided once in `Network::end_turn` when service is built.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EndTurn {
    /// Terminus station node (`None` when the run does not turn back at its end).
    pub station: Option<u32>,
    /// Arrival platform track key.
    pub arrival_key: Option<u8>,
    /// The other platforms its trains use, each with a way in and out. Empty without a Terminal (E30), or without a list
    /// (`RunStop::lit`) at a station whose platforms name their tracks.
    pub alts: Vec<EndAlt>,
    /// Why its trains use fewer platforms than they could; `None` where they use all of its list, the end has no list or
    /// no second platform, or neither a Terminal nor a crossover would open one.
    pub why: Option<EndWhy>,
}

impl EndTurn {
    /// Platform places this end can stand waiting trains on (`LineSvc::end_places`).
    pub fn places(&self) -> u8 {
        1 + self.alts.len() as u8
    }
}

/// The second platform an end has where it has no list to name them (an old save's, or a station whose platforms name no
/// track): the partner of track `s_in` when that has a platform at `station`, else the nearest other platform slot, else
/// its partner (if distinct).
pub(in crate::track) fn other_platform_slot(net: &Network, station: u32, edge: u32, s_in: usize) -> Option<usize> {
    let recs = net.edge_recs.get(edge as usize)?;
    let partner = recs
        .recs()
        .get(s_in)
        .and_then(|r| r.partner)
        .and_then(|k| recs.slot_of(k))
        .map(|s| s as usize)
        .filter(|&s| s != s_in);
    if let Some(p) = partner.filter(|&p| net.slot_has_platform(station, edge, p, false)) {
        return Some(p);
    }
    (0..recs.n() as usize)
        .filter(|&s| s != s_in && net.slot_has_platform(station, edge, s, false))
        .min_by_key(|&s| s.abs_diff(s_in))
        .or(partner)
}

#[cfg(test)]
thread_local! {
    /// The stations `turn_ways` was asked about.
    pub(in crate::track) static WAYS_ASKED: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(vec![]) };
}

impl Network {
    /// The platforms A gives the end `stop`, a bit per key: its own and the one paired with it (`other_platform_slot`), or
    /// all of the station's where it has none yet.
    pub(in crate::track) fn end_pair(&self, stop: &RunStop) -> u16 {
        let keys = |places: Vec<u8>| places.into_iter().fold(0, |keys, p| keys | 1u16 << p);
        let Some(own) = stop.place else { return keys(self.station_places(stop.node)) };
        let other = [stop.side, 0, 1].into_iter().find_map(|side| {
            let (e, slot, _) = self.place_track(stop.node, side, own)?;
            let key = self.edge_recs[e as usize].recs()[other_platform_slot(self, stop.node, e, slot)?].key;
            self.arrive_place(stop.node, side, self.piece_tracks(e).find(|&t| self.track(t).key == key)?)
        });
        keys([own].into_iter().chain(other).collect())
    }

    /// Where a run whose last entry is `a` ends. None on a single track, and on a ring, whose trains change track with no
    /// crossover.
    pub(in crate::track) fn end_stand(&self, a: PathEntry) -> Option<EndStand> {
        let station = self.path_nodes(a).1;
        let edge = self.anchor_of(station).map_or(path_edge(a), |x| x.0);
        if !self.edge_ok(edge) || self.edge_tracks[edge as usize] < 2 || path_edge(a) != edge || self.edge_kind[edge as usize].spec().ring {
            return None;
        }
        let slot = self.edge_recs[edge as usize].slot_of(path_key(a))? as usize;
        let terminal = self.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        Some(EndStand { station, edge, dir_in: path_dir(a), side: self.arrive_side(a)?, slot, terminal })
    }

    /// The tracks besides its own that a Terminal end with the stop `stop` turns trains back on, nearest first: those in
    /// its list. Platforms that name no track can't be in a list, so there trains use the pair (`other_platform_slot`)
    /// unless the player set the end. So they do on a save from before the lists, whose ends get the pair for their list.
    pub(in crate::track) fn end_tracks(&self, at: &EndStand, stop: Option<&RunStop>, built_only: bool) -> Vec<(usize, TrackId)> {
        if !at.terminal {
            return vec![];
        }
        let recs = &self.edge_recs[at.edge as usize];
        let by_list = self.by_track(at.station) && !self.ends_old;
        let pair = if by_list || stop.is_some_and(|s| s.stand().fixed()) { None } else { other_platform_slot(self, at.station, at.edge, at.slot) };
        let lists = |t: TrackId| stop.is_some_and(|s| self.arrive_place(at.station, at.side, t).is_some_and(|p| s.lights(p)));
        let mut tracks: Vec<(usize, TrackId)> = self
            .piece_tracks(at.edge)
            .filter_map(|t| Some((recs.slot_of(self.track(t).key)? as usize, t)))
            .filter(|&(slot, t)| slot != at.slot && (pair == Some(slot) || by_list && lists(t)))
            .filter(|&(slot, _)| !(built_only && recs.recs()[slot].planned) && self.slot_has_platform(at.station, at.edge, slot, built_only))
            .collect();
        tracks.sort_unstable_by_key(|x| (x.0.abs_diff(at.slot), x.0));
        tracks
    }

    /// Where a turnback for `need` starts on its arrival side: `(edge, start_s, fwd, slots)`.
    pub(in crate::track) fn arrival_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let (s, fwd) = self.arrival_side(need.station, need.edge, need.dir_in)?;
        Some((need.edge, s, fwd, [need.slot_in, need.slot_out]))
    }

    /// The crossovers that could give the platforms at the slots `lacking` of the end `at` the ways they lack, in the order
    /// to try them. First the platforms whose track runs onto one of the line's two tracks further out (`throat_start`), the
    /// farthest place first, which serves the most of them. Then each platform, nearest first: from its own track straight to
    /// the line's (`straight_start`), the one trains run against its way first; or to the nearest platform that `works`.
    /// Then between the line's two tracks, for those a crossover reaches. Last, for a platform that lacks only one way,
    /// from its track to one that works straight along the track the line's run crosses over from. After all of these, both
    /// crossovers at once past each joint further out (`past_joints`).
    pub(in crate::track) fn turn_tries(&self, at: &EndStand, lacking: &[(usize, &[Option<AltWay>; 2])], works: &[usize], line: [&[PathEntry]; 2]) -> Vec<TurnTry> {
        let a_try = |start, facing| TurnTry::from_start(at.station, start, facing);
        let mut throat: [Vec<(f64, TurnTry)>; 2] = Default::default();
        for (arrives, way) in lacking.iter().filter_map(|x| lacks_one(x.1)) {
            let Some((out, start)) = self.throat_start(at, line, arrives, way) else { continue };
            let crossed = way.entries.iter().any(|&p| self.crossover(path_edge(p)).is_some());
            let to = &mut throat[usize::from(crossed)];
            if !to.iter().any(|(d, x)| (*d, x.start.0, x.facing) == (out, start.0, !arrives)) {
                to.push((out, a_try(start, !arrives)));
            }
        }
        let [first, last] = throat.map(|mut v| {
            v.sort_by(|a, b| b.0.total_cmp(&a.0));
            v.into_iter().map(|x| x.1)
        });
        let mut tries: Vec<TurnTry> = first.collect();
        let mut near: Vec<&(usize, &[Option<AltWay>; 2])> = lacking.iter().collect();
        near.sort_unstable_by_key(|x| (x.0.abs_diff(at.slot), x.0));
        let mut others = vec![];
        for &&(slot, ways) in &near {
            if let Some(leaves) = lacks_one(ways).map(|x| x.0).or_else(|| self.leaves_wrong_way(at, slot)) {
                tries.extend(self.straight_start(at, line, leaves, slot).map(|start| a_try(start, !leaves)));
            }
            let mut works = works.to_vec();
            works.sort_unstable_by_key(|&w| (w.abs_diff(slot), w));
            let track = |p: &PathEntry| (path_edge(*p), path_key(*p));
            let run = lacks_one(ways).map_or(vec![], |(leaves, _)| self.run_further_out(line, leaves));
            let on_run = |w: usize| w != at.slot && self.track_out(at, w).iter().any(|p| run.iter().any(|q| track(p) == track(q)));
            for (k, beside) in works.into_iter().enumerate().filter(|&(k, w)| k == 0 || on_run(w)) {
                let need = TurnNeed { station: at.station, edge: at.edge, dir_in: at.dir_in, slot_in: beside, slot_out: slot, is_terminal: true };
                if let Some(start) = self.arrival_start(&need) {
                    if k == 0 { &mut tries } else { &mut others }.extend([false, true].map(|facing| TurnTry { need, start, facing, past: None }));
                }
            }
        }
        tries.extend(last);
        tries.extend(others);
        tries.extend(self.past_joints(at, line).into_iter().enumerate().map(|(k, (m, start))| TurnTry { past: Some((k, m)), ..a_try(start, false) }));
        tries
    }

    /// Where a crossover between the two tracks of `line` goes past each joint out from its end `at`, nearest first: the
    /// first place further out than the joint where both runs lie on one piece. A joint is where a track the line doesn't
    /// run on meets one of its two; crossovers make none. Both are looked for within `THROAT_MAX_M` of the platform.
    pub(in crate::track) fn past_joints(&self, at: &EndStand, line: [&[PathEntry]; 2]) -> Vec<(f64, TurnStart)> {
        let Some((start_s, _)) = self.arrival_side(at.station, at.edge, at.dir_in) else { return vec![] };
        // (each piece of a run outward, with how far from the platform's end it begins, up to the next station)
        let near = |run: &mut dyn Iterator<Item = PathEntry>, arrives: bool| {
            let (mut m, mut out) = (f64::NAN, vec![]);
            for p in run {
                if m.is_nan() {
                    let (lo, hi) = self.path_window(p).unwrap_or((0.0, self.edge_len[path_edge(p) as usize]));
                    m = -(start_s - if (path_dir(p) == 0) != arrives { lo } else { hi }).abs();
                }
                if m > THROAT_MAX_M {
                    break;
                }
                out.push((m, p));
                m += self.entry_len(p);
                if self.is_station(if arrives { self.path_nodes(p).0 } else { self.path_nodes(p).1 }) {
                    break;
                }
            }
            out
        };
        let runs = [near(&mut line[0].iter().rev().copied(), true), near(&mut line[1].iter().copied(), false)];
        let own = |(c, slot): (u32, usize)| {
            let key = self.edge_recs[(c >> 1) as usize].recs()[slot].key;
            line.iter().any(|run| run.iter().any(|&p| (path_edge(p), path_key(p)) == (c >> 1, key)))
        };
        let mut out: Vec<(f64, TurnStart)> = vec![];
        for (run, other, arrives) in [(&runs[0], &runs[1], true), (&runs[1], &runs[0], false)] {
            let other: Vec<PathEntry> = other.iter().map(|x| x.1).collect();
            // (whether `p`'s outer end, or else its inner one, meets a track besides the line's)
            let met = |p: PathEntry, outer: bool| {
                let from = arrives == outer;
                let node = if from { self.path_nodes(p).0 } else { self.path_nodes(p).1 };
                let Some(slot) = self.edge_recs[path_edge(p) as usize].slot_of(path_key(p)).filter(|_| self.crossover(path_edge(p)).is_none()) else { return false };
                let end = u32::from(from != (path_dir(p) == 0));
                let on: Vec<_> = self.linked_ends_at(node, path_edge(p) << 1 | end, slot as usize).into_iter().filter(|x| self.crossover(x.0 >> 1).is_none()).collect();
                on.len() > 1 && !on.into_iter().all(own)
            };
            for k in 1..run.len() {
                if !met(run[k - 1].1, true) && !met(run[k].1, false) {
                    continue;
                }
                let start = run[k..].iter().find_map(|&(m, p)| Some((m, self.start_beside(p, (path_dir(p) == 0) != arrives, 0.0, arrives, &other)?)));
                out.extend(start.filter(|x| out.iter().all(|y| y.1 != x.1)));
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// `p` of a way or run as a train leaving the station runs it (`fwd`), from `off` m along it, beside a track of `other`:
    /// where a crossover between them starts, the arriving run's track first (`p` is on it where `arrives`).
    fn start_beside(&self, p: PathEntry, fwd: bool, off: f64, arrives: bool, other: &[PathEntry]) -> Option<TurnStart> {
        let slot_at = |p: PathEntry| self.edge_recs[path_edge(p) as usize].slot_of(path_key(p)).map(usize::from);
        let own = slot_at(p)?;
        let beside = other.iter().find(|&&q| path_edge(q) == path_edge(p) && path_key(q) != path_key(p)).and_then(|&q| slot_at(q))?;
        let (lo, hi) = self.path_window(p).unwrap_or((0.0, self.edge_len[path_edge(p) as usize]));
        Some((path_edge(p), if fwd { lo + off } else { hi - off }, fwd, if arrives { [own, beside] } else { [beside, own] }))
    }

    /// Whether trains leaving `at` over its track `slot` run against that track's way; None where it goes both ways.
    fn leaves_wrong_way(&self, at: &EndStand, slot: usize) -> Option<bool> {
        let way = self.edge_recs[at.edge as usize].way(slot, self.right_hand);
        (way == WAY_AB || way == WAY_BA).then(|| (way == WAY_AB) != (at.dir_in == 1))
    }

    /// The track at slot `slot` of the end `at` as far as it runs out without another joining it, as leaving trains run it.
    fn track_out(&self, at: &EndStand, slot: usize) -> Vec<PathEntry> {
        let key = |e: u32, slot: usize| self.edge_recs[e as usize].recs()[slot].key;
        let (mut p, mut slot, mut m) = (entry(at.edge, key(at.edge, slot), 1 - at.dir_in), slot, 0.0);
        let mut out = vec![];
        while m <= THROAT_MAX_M && !out.contains(&p) {
            out.push(p);
            m += if out.len() > 1 { self.edge_len[path_edge(p) as usize] } else { 0.0 };
            let node = self.path_nodes(p).1;
            if self.is_station(node) {
                break;
            }
            let on: Vec<_> = self.linked_ends_at(node, path_edge(p) << 1 | (1 - path_dir(p)), slot).into_iter().filter(|x| self.crossover(x.0 >> 1).is_none()).collect();
            let [(c, s)] = on[..] else { break };
            (p, slot) = (entry(c >> 1, key(c >> 1, s), c & 1), s);
        }
        out
    }

    /// The line's leaving run (`leaves`) or its arriving one from the station out, past the crossover it takes in the throat.
    fn run_further_out(&self, line: [&[PathEntry]; 2], leaves: bool) -> Vec<PathEntry> {
        let mut run: Vec<PathEntry> = if leaves { line[1].to_vec() } else { line[0].iter().rev().copied().collect() };
        let mut m = 0.0;
        let near = run.iter().take_while(|&&p| (m <= THROAT_MAX_M, m += self.entry_len(p)).0).position(|&p| self.crossover(path_edge(p)).is_some());
        run.split_off(near.map_or(0, |i| i + 1))
    }

    /// Where a crossover goes from the track `slot` of `at` straight to the line's leaving run (`leaves`), or from its
    /// arriving one: the nearest place out that has that run beside it on the track it keeps to further out.
    fn straight_start(&self, at: &EndStand, line: [&[PathEntry]; 2], leaves: bool, slot: usize) -> Option<TurnStart> {
        let other = self.run_further_out(line, leaves);
        let track = self.track_out(at, slot);
        let (k, mut start) = track.iter().enumerate().find_map(|(k, &p)| Some((k, self.start_beside(p, path_dir(p) == 0, 0.0, leaves, &other)?)))?;
        if k == 0 {
            start.1 = self.arrival_side(at.station, at.edge, at.dir_in)?.0;
        }
        Some(start)
    }

    /// Where a crossover between the line's two tracks goes, for the direction a platform of `at` lacks: `way`, the one it
    /// has, leads between it and the arriving run of `line` (`arrives`), or the leaving one. The nearest place out from the
    /// platform where its track is that run's own, with no other track joining it further out, and has the other run's beside
    /// it; where it has none, the first one out from where `way` meets the run. With how far out it is, m.
    fn throat_start(&self, at: &EndStand, line: [&[PathEntry]; 2], arrives: bool, way: &AltWay) -> Option<(f64, TurnStart)> {
        let (run, other) = if arrives { (line[0], line[1]) } else { (line[1], line[0]) };
        let plain = |ends: Vec<(u32, usize)>| ends.into_iter().filter(|x| self.crossover(x.0 >> 1).is_none()).collect::<Vec<_>>();
        let joined = |p: PathEntry, fwd: bool| {
            let node = if arrives { self.path_nodes(p).0 } else { self.path_nodes(p).1 };
            let Some(slot) = self.edge_recs[path_edge(p) as usize].slot_of(path_key(p)) else { return true };
            let on = plain(self.linked_ends_at(node, path_edge(p) << 1 | u32::from(fwd), slot as usize));
            !matches!(on[..], [(c, s)] if plain(self.linked_ends_at(node, c, s)).len() == 1)
        };
        let inward: Vec<PathEntry> = if arrives { way.entries.clone() } else { way.entries.iter().rev().copied().collect() };
        let mut best = None;
        for (k, &p) in inward.iter().enumerate() {
            let fwd = (path_dir(p) == 0) != arrives;
            if self.crossover(path_edge(p)).is_some() || joined(p, fwd) {
                break;
            }
            let out: f64 = inward[k + 1..].iter().map(|&p| self.entry_len(p)).sum();
            let Some(mut found) = self.start_beside(p, fwd, 0.0, arrives, other) else { break };
            if k + 1 == inward.len() {
                found.1 = self.arrival_side(at.station, at.edge, at.dir_in)?.0;
            }
            best = Some((out, found));
        }
        if best.is_some() {
            return best;
        }
        let mut out: f64 = inward.iter().map(|&p| self.entry_len(p)).sum();
        let mut i = way.join_idx as usize;
        let mut off = way.join_off.map_or(0.0, |off| if arrives { run.get(i).map_or(0.0, |&p| self.entry_len(p)) - off } else { off });
        while out <= THROAT_MAX_M {
            let &p = run.get(i)?;
            if let Some(found) = self.start_beside(p, (path_dir(p) == 0) != arrives, off, arrives, other) {
                return Some((out, found));
            }
            out += self.entry_len(p) - off;
            off = 0.0;
            i = if arrives { i.checked_sub(1)? } else { i + 1 };
        }
        None
    }

    /// For each of `tracks` at `station`, a line's way in from `line[0]`, which ends at the station, and its way out to
    /// `line[1]`, which starts there: over the fewest crossovers, then the shortest, on the side trains arrive.
    pub(in crate::track) fn turn_ways(&self, station: u32, tracks: &[TrackId], line: [&[PathEntry]; 2], view: View) -> Vec<[Option<AltWay>; 2]> {
        #[cfg(test)]
        WAYS_ASKED.with_borrow_mut(|at| at.push(station));
        let start = line[0].last().and_then(|&a| self.arrival_side(station, path_edge(a), path_dir(a)));
        let Some((start_s, fwd)) = start else { return vec![[None, None]; tracks.len()] };
        let runs = line.map(|path| self.stretches(path));
        let limit = self.turn_reach_m(start_s, &runs);
        tracks.iter().map(|&t| self.track_ways(station, t, start_s, fwd, &runs, limit, view)).collect()
    }

    /// How far out from `start_s` a line's ways to its platforms may take a crossover, m.
    fn turn_reach_m(&self, start_s: f64, runs: &[Vec<PathStretch>; 2]) -> f64 {
        THROAT_MAX_M.max(self.own_turn_end(start_s, runs))
    }

    /// Whether a way of `turn_ways` for a line ending with `line[0]`, or a leg of its throat, could take one of the crossovers
    /// `xos`. Can say yes of one too far along the track, never no of one it takes.
    pub(in crate::track) fn turn_ways_reach(&self, line: [&[PathEntry]; 2], xos: &[u32]) -> bool {
        let Some(&arrive) = line[0].last() else { return false };
        let station = self.path_nodes(arrive).1;
        let Some((start_s, _)) = self.arrival_side(station, path_edge(arrive), path_dir(arrive)) else { return false };
        let reach = self.turn_reach_m(start_s, &line.map(|path| self.stretches(path))) + self.platform_len(station) as f64;
        xos.iter().any(|&x| [self.edge_a[x as usize], self.edge_b[x as usize]].into_iter().any(|n| self.passage_m(station, n) <= reach))
    }

    /// How far out from `start_s` the crossover a line turns back over ends, m: 0 where its runs part over none. Where trains
    /// come in over one and leave over another within `THROAT_MAX_M` of it, the farther one.
    fn own_turn_end(&self, start_s: f64, [arrive, depart]: &[Vec<PathStretch>; 2]) -> f64 {
        let Some(first) = depart.first().map(|st| st.entry) else { return 0.0 };
        let (lo, hi) = self.path_window(first).unwrap_or((0.0, self.edge_len[path_edge(first) as usize]));
        let mut out = -(start_s - if path_dir(first) == 0 { lo } else { hi }).abs();
        let Some(parts) = arrive.iter().rev().zip(depart).position(|(a, d)| place(a.entry) != place(d.entry)) else { return 0.0 };
        out += depart[..parts].iter().map(|st| self.entry_len(st.entry)).sum::<f64>();
        let is_xo = |st: &PathStretch| self.crossover(path_edge(st.entry)).is_some();
        let (mut arrive, mut depart) = (arrive.iter().rev().skip(parts).peekable(), depart[parts..].iter().peekable());
        if ![arrive.peek(), depart.peek()].into_iter().flatten().any(|st| is_xo(st)) {
            return 0.0;
        }
        let end = |run: &mut dyn Iterator<Item = &PathStretch>| {
            let mut m = 0.0;
            for st in run {
                if m > THROAT_MAX_M {
                    break;
                }
                m += self.entry_len(st.entry);
                if is_xo(st) {
                    return m;
                }
            }
            0.0
        };
        out + end(&mut arrive).max(end(&mut depart))
    }

    /// `turn_ways` for one track: a search outward over every track that meets it, whichever way trains run there, since
    /// trains use the way in against it. It stops `limit` out and at other stations' anchors (`anchor_obstacle`).
    #[allow(clippy::too_many_arguments)]
    fn track_ways(&self, station: u32, track: TrackId, start_s: f64, fwd: bool, runs: &[Vec<PathStretch>; 2], limit: f64, view: View) -> [Option<AltWay>; 2] {
        let step = |from: Option<&Reach>, c: u32, slot: usize| -> Option<Reach> {
            let (e, fwd) = (c >> 1, c & 1 == 0);
            let key = self.edge_recs[e as usize].recs().get(slot)?.key;
            let (s, st) = match from {
                None => (start_s, self.stretch(e, start_s, 0, fwd, key, view)),
                Some(r) => (self.port_s(r.node, c), self.stretch_from(r.node, c, key, view)),
            };
            let far_s = if fwd { st.step.hi } else { st.step.lo };
            let blocked = self.anchor_obstacle(e, s, fwd, station, Some([slot, slot]), Fit::Normal, view).is_some_and(|obs| {
                self.host_at(st.far, e).is_none() || if fwd { obs < far_s - 1e-6 } else { obs > far_s + 1e-6 }
            });
            let (before, crossovers, mut entries) = from.map_or((0.0, 0, vec![]), |r| (r.dist, r.crossovers, r.entries.clone()));
            let xo = self.crossover(e).is_some();
            let dist = before + (far_s - s).abs();
            // the second crossover of a pair begins inside the limit and can end past it
            let past = if xo { before } else { dist } > limit + 1e-6;
            if blocked || past || st.entries.is_empty() || (view.built_only && !st.entries.iter().all(|&p| self.entry_built(p))) {
                return None;
            }
            entries.extend(st.entries);
            (entries.len() <= WALK_LEGS).then(|| Reach { node: st.far, code: c ^ 1, slot, dist, crossovers: crossovers + u32::from(xo), entries })
        };
        let mut ways = [None, None];
        let tr = self.track(track);
        let Some(slot) = self.edge_recs.get(tr.piece as usize).and_then(|r| r.slot_of(tr.key)) else { return ways };
        let mut open: Vec<Reach> = step(None, tr.piece << 1 | u32::from(!fwd), slot as usize).into_iter().collect();
        let mut seen = vec![];
        while let Some(i) = (0..open.len()).min_by(|&i, &j| open[i].crossovers.cmp(&open[j].crossovers).then(open[i].dist.total_cmp(&open[j].dist))) {
            let r = open.swap_remove(i);
            // (with its direction: the two ways along a loop lead to different track)
            let Some(at) = r.entries.last().copied().filter(|at| !seen.contains(at)) else { continue };
            seen.push(at);
            let links = self.linked_ends_at(r.node, r.code, r.slot);
            for (side, way) in ways.iter_mut().enumerate().filter(|x| x.1.is_none()) {
                *way = self.run_join(&runs[side], side == 0, r.node, &links).map(|(join_idx, join_off)| {
                    let mut entries = r.entries.clone();
                    if side == 0 {
                        entries.reverse();
                        for p in &mut entries {
                            *p = entry_field(path_edge(*p), path_key(*p), part_field(*p), 1 - path_dir(*p));
                        }
                    }
                    AltWay { entries, join_idx, join_off }
                });
            }
            if ways.iter().all(Option::is_some) {
                break;
            }
            open.extend(links.into_iter().filter_map(|(c, slot)| step(Some(&r), c, slot)));
        }
        ways
    }

    /// Where `run` meets a track whose end at `node` has `links` across it, nearest the station: `AltWay`'s `join_idx` and
    /// `join_off`.
    fn run_join(&self, run: &[PathStretch], arrives: bool, node: u32, links: &[(u32, usize)]) -> Option<(u32, Option<f64>)> {
        let meets = |st: &&PathStretch| {
            let p = st.entry;
            let c = path_edge(p) << 1 | if arrives { 1 - path_dir(p) } else { path_dir(p) };
            let ends = self.path_nodes(p);
            links.iter().any(|&(lc, slot)| lc == c && self.edge_recs[path_edge(p) as usize].slot_of(path_key(p)) == Some(slot as u8))
                && node == if arrives { ends.1 } else { ends.0 }
        };
        if arrives {
            let st = run.split_last()?.1.iter().rev().find(meets)?;
            Some((st.index as u32, (!st.at_end).then(|| st.off + self.entry_len(st.entry))))
        } else {
            let st = run.iter().skip(1).find(meets)?;
            Some((st.index as u32, Some(st.off)))
        }
    }

    /// Decide which platforms a turning end at `station` uses, and why only one, from its arriving and departing entries,
    /// the line's `stop` there with its list of platforms, whether to skip blueprint tracks/platforms (`built_only`), and the arriving
    /// and departing run paths `[arrive_path, depart_path]`.
    pub(in crate::track) fn end_turn(
        &self,
        station: u32,
        arrive: PathEntry,
        depart: PathEntry,
        stop: Option<&RunStop>,
        built_only: bool,
        line: [&[PathEntry]; 2],
    ) -> EndTurn {
        let e_stub = path_edge(arrive);
        let arrival_key = Some(path_key(arrive));
        let is_terminal = self.station_upgrades(station) & crate::track::upgrades::TERMINAL != 0;
        let mut why = None;
        let alts = (|| {
            let tracks = if built_only { self.built_tracks(e_stub) } else { self.edge_tracks[e_stub as usize] };
            if !self.edge_ok(e_stub) || tracks < 2 {
                return None;
            }
            let recs = &self.edge_recs[e_stub as usize];
            let slot_used = recs.slot_of(path_key(arrive))? as usize;
            let usable = |slot: usize| !(built_only && recs.recs()[slot].planned) && self.slot_has_platform(station, e_stub, slot, built_only);
            let second = other_platform_slot(self, station, e_stub, slot_used).filter(|&slot| usable(slot));
            if !self.turns_back(arrive, depart) {
                // reversing before it is back at the station: the turn was moved past it (a loop reverses nowhere)
                let moved = || line[1].windows(2).take_while(|w| self.path_nodes(w[0]).1 != station).any(|w| self.turns_back(w[0], w[1]));
                let lacks_room = |slot| {
                    let need = TurnNeed::at(self, station, e_stub, path_dir(arrive), slot_used, slot);
                    self.arrival_start(&need).is_none_or(|start| [false, true].into_iter().any(|facing| {
                        let (e, s, fwd, slots) = start;
                        self.crossover_on_side_info(station, e, s, fwd, slots, Some(facing), 0.0, Some(line), View::Planned).is_none() && !self.leg_has_room(station, start, facing, 0.0)
                    }))
                };
                let set = || stop.is_some_and(|s| s.stand().fixed());
                why = second.map(|slot| if is_terminal && !set() && moved() && lacks_room(slot) { EndWhy::NoRoom } else { EndWhy::Past });
                return None;
            }
            if path_edge(depart) != e_stub || path_key(depart) != path_key(arrive) {
                return None;
            }
            if !is_terminal {
                // the game's words never offer a tram stop a terminal
                why = second.filter(|_| !self.tram_stop(station)).map(|_| EndWhy::NoTerminal);
                return None;
            }
            let at = EndStand { station, edge: e_stub, dir_in: path_dir(arrive), side: self.arrive_side(arrive)?, slot: slot_used, terminal: true };
            let mut listed = self.end_tracks(&at, stop, built_only);
            listed.sort_unstable_by_key(|x| x.0);
            let tracks: Vec<TrackId> = listed.iter().map(|x| x.1).collect();
            let alts: Vec<EndAlt> = (self.turn_ways(station, &tracks, line, View::of_built(built_only)).into_iter().zip(&tracks))
                .filter_map(|(ways, &track)| match ways {
                    [Some(way_in), Some(way_out)] => Some(EndAlt { key: self.track(track).key, track, way_in, way_out }),
                    _ => None,
                })
                .collect();
            if alts.len() < listed.len() {
                // (a way once blueprint track is built needs no reason: the platform waits for construction)
                let planned = self.turn_ways(station, &tracks, line, View::Planned);
                let (cut_off, open): (Vec<_>, Vec<_>) = listed.iter().map(|x| x.0).zip(&planned).partition(|(_, ways)| ways.iter().any(Option::is_none));
                let works: Vec<usize> = std::iter::once(slot_used).chain(open.into_iter().map(|x| x.0)).collect();
                let lacks_room = |x: &(usize, &[Option<AltWay>; 2])| self.turn_tries(&at, &[*x], &works, line).iter().all(|t| !t.helps(x.1).is_some_and(|facing| self.leg_has_room(station, t.start, facing, t.from_m())));
                if !cut_off.is_empty() {
                    why = Some(if cut_off.iter().all(lacks_room) { EndWhy::NoRoom } else { EndWhy::MissingCrossover });
                }
            }
            Some(alts)
        })();
        EndTurn { station: Some(station), arrival_key, alts: alts.unwrap_or_default(), why }
    }
}

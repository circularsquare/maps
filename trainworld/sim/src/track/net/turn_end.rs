//! One owner for which platforms a turning run end uses (`Network::end_turn`, T-7000), the finder of the ways between a
//! line's runs and a platform track (`Network::turn_ways`, T-7911), and the arrival-side lookups D2 scissors placement
//! shares (`TurnNeed`, `other_platform_slot`, `Network::turn_need`, `Network::arrival_start`,
//! `Network::throat_crossover`).

use super::{entry_field, part_field, path_dir, path_edge, path_key, Network, PathEntry, View};
use crate::track::compile::TrackId;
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

/// The other track paired with `s_in` at a Terminal end: its partner when that is another slot with a platform at
/// `station`, else the nearest other platform slot, else its partner (if distinct).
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

    /// Turn need at arrival entry `a`, pairing its track with `other_platform_slot` on the station's 2+-track piece. None on
    /// a ring, whose trains change track with no crossover.
    pub(in crate::track) fn turn_need(&self, a: PathEntry) -> Option<TurnNeed> {
        let station = self.path_nodes(a).1;
        let e = self.anchor_of(station).map_or(path_edge(a), |x| x.0);
        if !self.edge_ok(e) || self.edge_tracks[e as usize] < 2 || path_edge(a) != e || self.edge_kind[e as usize].spec().ring {
            return None;
        }
        let s_in = self.edge_recs[e as usize].slot_of(path_key(a))? as usize;
        let s_out = other_platform_slot(self, station, e, s_in)?;
        Some(TurnNeed::at(self, station, e, path_dir(a), s_in, s_out))
    }

    /// Where a turnback for `need` starts on its arrival side: `(edge, start_s, fwd, slots)`.
    pub(in crate::track) fn arrival_start(&self, need: &TurnNeed) -> Option<(u32, f64, bool, [usize; 2])> {
        let (s, fwd) = self.arrival_side(need.station, need.edge, need.dir_in)?;
        Some((need.edge, s, fwd, [need.slot_in, need.slot_out]))
    }

    /// The crossover of `need`'s two tracks nearest its platform on the arrival side, within the terminal throat
    /// (trailing or facing as `facing` asks, either where None), on `line`'s tracks where given.
    pub(in crate::track) fn throat_crossover(
        &self,
        need: &TurnNeed,
        facing: Option<bool>,
        line: Option<[&[PathEntry]; 2]>,
        view: View,
    ) -> Option<u32> {
        let (e, s, fwd, slots) = self.arrival_start(need)?;
        self.crossover_on_side_info(need.station, e, s, fwd, slots, facing, line, view).map(|x| x.0)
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

    /// How far out from `start_s` the crossover a line turns back over ends, m: 0 where its runs part over none.
    fn own_turn_end(&self, start_s: f64, [arrive, depart]: &[Vec<PathStretch>; 2]) -> f64 {
        let Some(first) = depart.first().map(|st| st.entry) else { return 0.0 };
        let (lo, hi) = self.path_window(first).unwrap_or((0.0, self.edge_len[path_edge(first) as usize]));
        let mut out = -(start_s - if path_dir(first) == 0 { lo } else { hi }).abs();
        for (a, d) in arrive.iter().rev().zip(depart) {
            if place(a.entry) != place(d.entry) {
                let xo = [a.entry, d.entry].into_iter().find(|&p| self.crossover(path_edge(p)).is_some());
                return xo.map_or(0.0, |p| out + self.entry_len(p));
            }
            out += self.entry_len(d.entry);
        }
        0.0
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
            let partner = other_platform_slot(self, station, e_stub, slot_used).filter(|&slot| usable(slot));
            let set = || stop.is_some_and(|s| s.stand().fixed());
            let lacks_room = |slot| {
                let need = TurnNeed::at(self, station, e_stub, path_dir(arrive), slot_used, slot);
                [false, true].into_iter().any(|facing| {
                    self.throat_crossover(&need, Some(facing), Some(line), View::Planned).is_none() && !self.leg_has_room(&need, facing)
                })
            };
            if !self.turns_back(arrive, depart) {
                // reversing before it is back at the station: the turn was moved past it (a loop reverses nowhere)
                let moved = || line[1].windows(2).take_while(|w| self.path_nodes(w[0]).1 != station).any(|w| self.turns_back(w[0], w[1]));
                why = partner.map(|slot| if is_terminal && !set() && moved() && lacks_room(slot) { EndWhy::NoRoom } else { EndWhy::Past });
                return None;
            }
            if path_edge(depart) != e_stub || path_key(depart) != path_key(arrive) {
                return None;
            }
            if !is_terminal {
                // the game's words never offer a tram stop a terminal
                why = partner.filter(|_| !self.tram_stop(station)).map(|_| EndWhy::NoTerminal);
                return None;
            }
            let side = self.arrive_side(arrive)?;
            // (platforms that name no track can't be in a list: trains use the pair unless the player set the end)
            let by_track = self.by_track(station);
            let uses = |slot: usize, t: TrackId| if by_track {
                stop.is_some_and(|s| self.arrive_place(station, side, t).is_some_and(|p| s.lights(p)))
            } else {
                partner == Some(slot) && !set()
            };
            let mut listed: Vec<(usize, TrackId)> = self
                .piece_tracks(e_stub)
                .filter_map(|t| Some((recs.slot_of(self.track(t).key)? as usize, t)))
                .filter(|&(slot, t)| slot != slot_used && usable(slot) && uses(slot, t))
                .collect();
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
                let mut cut_off = listed.iter().zip(&planned).filter(|(_, ways)| ways.iter().any(Option::is_none)).map(|(x, _)| x.0).peekable();
                if cut_off.peek().is_some() {
                    why = Some(if cut_off.all(lacks_room) { EndWhy::NoRoom } else { EndWhy::MissingCrossover });
                }
            }
            Some(alts)
        })();
        EndTurn { station: Some(station), arrival_key, alts: alts.unwrap_or_default(), why }
    }
}

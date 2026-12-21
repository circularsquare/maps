//! Passing tracks use the station's Add a track once for all requested sides so opposite ways stay paired.
//! The button adds a platform per new track and sends stopping lines out when the tracks enter service.
//! Old saves need their original cuts and allocation order to preserve routes.

use super::addtrack::{best_windows, station_joint, station_run, LaidTracks, Windows};
use super::compile::{WAY_AB, WAY_BA};
use super::loops::snap_window;
use super::net::{Issue, Network, PlatformAt, StationData, Where, FACE_LEFT, FACE_RIGHT};
use super::tracks::Tracks;
use super::upgrades;
use super::world::{Op, TrackWorld};

/// For each way run on a piece whose tracks run `ways` (per slot, from its left looking a to b), whether its passing
/// track goes on the left: the edge nearer the way's outermost track, a tie to the way's running side; with both ways, a
/// to b picks and b to a takes the other side.
fn passing_sides(tracks: &Tracks, right_hand: bool) -> Vec<(u8, bool)> {
    let ways = tracks.run_ways(right_hand);
    let n = ways.len();
    let pick = |w: u8| {
        let on: Vec<usize> = (0..n).filter(|&s| ways[s] & w != 0).collect();
        let (first, last) = (*on.first()?, *on.last()?);
        let (l, r) = (first, n - 1 - last);
        // a to b keeps right where trains keep right
        Some(if l != r { l < r } else { (w == WAY_AB) != right_hand })
    };
    match (pick(WAY_AB), pick(WAY_BA)) {
        (Some(ab), Some(_)) => vec![(WAY_AB, ab), (WAY_BA, !ab)],
        (Some(ab), None) => vec![(WAY_AB, ab)],
        (None, Some(ba)) => vec![(WAY_BA, ba)],
        (None, None) => vec![],
    }
}

fn passing_candidate(net: &Network, n: u32) -> Result<(), Issue> {
    let here = Issue::PassingHere { node: n };
    let d = net.station_data(n).ok_or(Issue::NoSuchNode { node: n })?;
    if d.one != 0 && !(net.node_tracks(n) == 1 && net.leg_stop(n)) {
        return Err(Issue::OneTrackHere { node: n });
    }
    if net.platform_len(n) == 0 || d.berth.is_some() || d.road.is_some() || super::loops::on_loop(net, n, false) || net.station_passing_state(n) > 0 {
        return Err(here);
    }
    Ok(())
}

fn passing_allowed(net: &Network, n: u32) -> Result<(), Issue> {
    passing_candidate(net, n)?;
    if net.station_of(n).is_some_and(|s| net.station_nodes(s).len() > 1) {
        return Err(Issue::PassingHere { node: n });
    }
    Ok(())
}

fn legacy_windows(net: &Network, n: u32) -> Result<Windows, Issue> {
    let wins = if net.anchor_of(n).is_some() {
        best_windows(n, net.station_reach(n, passing_sides)?, |r, clear| {
            let wins: Windows = net.anchor_stretch(n, net.platform_reach(n) + r, &|j| station_joint(passing_sides, net, j))
                .into_iter().map(|(e, w)| (e, vec![snap_window(net.edge_len[e as usize], w)])).collect();
            let blocked = wins.iter().any(|&(e, ref spans)| spans.iter().any(|&(a, b)| net.crowded(n, e, a, b, clear, 0.0)));
            (!blocked).then_some(wins)
        })?
    } else {
        // The old bit used each piece's own turnback run and never extended a node station past it.
        net.station_joint_pieces(n, passing_sides)?.map(|e| {
            let span = super::loops::station_windows(net, e, station_run(passing_sides, net, e), super::loops::RUN_OUT_M, &|m| m == n)[0];
            if net.crowded(n, e, span.0, span.1, 0.0, 0.0) { Err(Issue::PassingHere { node: n }) } else { Ok((e, vec![span])) }
        }).collect::<Result<_, _>>()?
    };
    Ok(net.trim_fans(wins))
}

impl Network {
    pub fn passing_quote(&self, n: u32) -> f64 {
        if passing_allowed(self, n).is_err() { return f64::NAN; }
        self.station_add_quote(n, passing_sides)
    }
}

impl TrackWorld {
    pub(crate) fn passing_ops(&mut self, n: u32, free: bool) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        passing_allowed(&self.net, n)?;
        let wins = if free { legacy_windows(&self.net, n)? } else { self.net.station_segment(n, passing_sides)? };
        let wins = wins.into_iter().map(|(e, spans)| (e, false, spans)).collect();
        self.station_add_ops(n, |t, rh, _| passing_sides(t, rh), wins, false, free, |net, laid, built_planned, ops| {
            Self::passing_platforms(net, n, laid, ops)?;
            if !built_planned {
                ops.push(Op::Outer { stations: vec![n], through: false });
            }
            Ok(())
        })
    }

    fn passing_platforms(net: &Network, n: u32, laid: &LaidTracks, ops: &mut Vec<Op>) -> Result<(), Issue> {
        let here = Issue::PassingHere { node: n };
        let sd = net.station_data(n).ok_or(here.clone())?;
        let mut at = sd.at.clone();
        let Some((e, w)) = net.home_of(n) else { return Err(here) };
        let Some((_, keys)) = laid.iter().find(|x| x.0 == e) else { return Err(here) };
        // each new platform faces the old one beside it where that faces it (an island), else away from it; none
        // where the station's platforms take no room (or at a home-piece node station, which has no faces)
        let faced = matches!(w, Where::Mid(_)) && net.station_faced(n);
        let face_of = |key: u8| {
            at.all().find_map(|p| match *p {
                PlatformAt::On { piece, key: k, face, .. } if piece == e && k == key => Some(face),
                _ => None,
            })
        };
        let recs = net.edge_recs[e as usize].recs();
        let mut extra = vec![];
        for &(key, slot) in keys {
            let first = slot == 0;
            // the old track beside it: the outermost one on its side
            let beside = if first { recs.first() } else { recs.last() }.map(|r| r.key);
            let toward = if first { FACE_RIGHT } else { FACE_LEFT };
            let island = beside.and_then(face_of).is_some_and(|f| f & if first { FACE_LEFT } else { FACE_RIGHT } != 0);
            let face = if !faced { 0 } else if island { toward } else { (FACE_LEFT | FACE_RIGHT) ^ toward };
            extra.push(PlatformAt::On { piece: e, key, along: w, face });
        }
        at.extend(extra);
        ops.push(Op::Station { node: n, data: Some(StationData { at, one: 0, ..sd }) });
        Ok(())
    }

    /// T-3972: for each station in `stations` that has usable passing tracks, move stopping lines without an explicit
    /// platform pick onto the outer passing platforms (when another line passes through without stopping, or—when
    /// `!require_through`, i.e. the passing button itself—it is the sole stopping line on that side) so drawn trains
    /// match the timetable (express through on the inner track, local stopping on the outer).
    /// T-5871: runs as a step of `apply_rerouted_inner` after the edit pass has settled `Auto` stops, so it reads the
    /// lines' stored `runs` directly.
    pub(crate) fn outer_plat_ops(&self, stations: &[u32], require_through: bool) -> Vec<Op> {
        let net = &self.net;
        let outer_for = |n: u32, side: u8| -> Option<u8> {
            let (e, dir, bit) = match net.anchor_of(n) {
                Some((e, _)) => (e, side as u32, if side == 0 { WAY_AB } else { WAY_BA }),
                None => {
                    let p = &net.ports_at(n);
                    let k = (0..p.n as usize).find(|&k| p.side[k] == side)?;
                    let c = p.end[k];
                    let dir = if c & 1 == 0 { 1 } else { 0 };
                    (c >> 1, dir, if dir == 0 { WAY_AB } else { WAY_BA })
                }
            };
            if !net.edge_ok(e) {
                return None;
            }
            let recs = &net.edge_recs[e as usize];
            let cnt = recs.n() as i32;
            net.piece_tracks(e)
                .filter(|&t| net.track(t).way & bit != 0 && net.passes_beside_track(e, t, dir, false))
                .filter_map(|t| {
                    let place = net.arrive_place(n, side, t)?;
                    let slot = recs.slot_of(net.track(t).key)? as i32;
                    let left = if dir == 0 { slot } else { cnt - 1 - slot };
                    let rank = if net.right_hand { cnt - 1 - left } else { left };
                    // outermost edge of the piece first (matching `sides`), tie-breaking to the running side
                    Some(((slot.min(cnt - 1 - slot), rank), place))
                })
                .min_by_key(|x| x.0)
                .map(|x| x.1)
        };
        let mut by_line: std::collections::BTreeMap<u32, Vec<(u32, u8, u8)>> = Default::default();
        for &n in stations {
            if !net.node_ok(n) || !net.is_station(n) || !net.by_track(n) {
                continue;
            }
            let lines = rail_lines_at(net, n);
            if lines.is_empty() {
                continue;
            }
            for side in 0..2u8 {
                let Some(outer) = outer_for(n, side) else { continue };
                let mut stopping: Vec<(u32, u8)> = vec![];
                let mut has_through = false;
                for &l in &lines {
                    if net.line_stops(l).contains(&n) {
                        if let Some(&(_, _, cur)) = crate::track::runs::runs_places(net.line_runs(l)).iter().find(|x| x.0 == n && x.1 == side) {
                            stopping.push((l, cur));
                        }
                    } else {
                        let path = net.line_path(l);
                        let hits = |ps: &[super::net::PathEntry]| ps.iter().any(|&p| net.path_nodes(p).1 == n && net.arrive_side(p) == Some(side));
                        let back_hits = match net.back_run(l) {
                            Some((_, b)) => hits(&b),
                            None => !net.runs_once(l, net.line_stops(l), path) && path.iter().any(|&p| net.path_nodes(p).0 == n && net.leave_side(p) == Some(side)),
                        };
                        if hits(path) || back_hits {
                            has_through = true;
                        }
                    }
                }
                if has_through || (!require_through && stopping.len() == 1) {
                    for (l, cur) in stopping {
                        if cur != outer {
                            by_line.entry(l).or_default().push((n, side, outer));
                        }
                    }
                } else if stopping.len() >= 2 {
                    // T-4858 (T-2248 on real tracks): when both a faster and a slower line stop at a passing station
                    // (e.g. a major hub where express and local both call), move the slower stopping line(s) onto the
                    // outer passing platform while keeping the fastest stopping line on the straight inner track.
                    let rank = |l: u32| (net.line_stops(l).len(), !net.line_fast[l as usize]);
                    let fastest = stopping.iter().map(|&(l, _)| rank(l)).min().unwrap();
                    for (l, cur) in stopping {
                        if rank(l) > fastest && cur != outer {
                            by_line.entry(l).or_default().push((n, side, outer));
                        }
                    }
                }
            }
        }
        let mut ops = vec![];
        for (l, picks) in by_line {
            let Some(mut d) = net.line_data(l) else { continue };
            let mut moved_any = false;
            for &(n, side, place) in &picks {
                for r in 0..2 {
                    for i in 0..d.runs[r].len() {
                        if d.runs[r][i].node == n && d.runs[r][i].side == side && crate::track::runs::end_pin(&d.runs, r, i) == crate::track::runs::Pin::Auto {
                            d.runs[r][i].place = Some(place);
                            moved_any = true;
                        }
                    }
                }
            }
            if !moved_any {
                continue;
            }
            d.sync_stops(net);
            if !crate::track::net::CycleInput::on_track(net, l, &mut d, crate::track::net::View::of_built(net.line_constructed(l))) {
                continue;
            }
            ops.push(Op::Line { id: l, data: Some(d) });
        }
        ops
    }

    /// T-3972 (07-saves 9): every station saved with passing tracks (the `PASSING` bit) gets them as real track, free,
    /// before the service is worked out, and the bit goes; where they can't be laid (single track, where the bit did
    /// nothing, a station across pieces, no room) or a line that ran would not, only the bit goes. Every line keeps the
    /// rates it was loaded with. Returns stations that lost working passing tracks, in node order.
    /// T-6179: the whole save's passing tracks are one edit (`passing_batch`), so its follow-ups and the check of every
    /// line that ran are paid once, not per station (687 stations took 4 minutes one by one). Where that edit breaks a
    /// line, the stations on the broken lines are left out of a second one and laid one by one after it.
    pub fn lay_old_passing(&mut self) -> Vec<u32> {
        let stations: Vec<u32> = (0..self.net.node_count() as u32).filter(|&n| self.net.node_ok(n) && self.net.station_upgrades(n) & upgrades::PASSING != 0).collect();
        if stations.is_empty() {
            return stations;
        }
        // A station across pieces could use the old bit even though it can't take the upgrade now.
        let mut lost: Vec<_> = stations.iter().copied().filter(|&n| {
            // node_tracks defaults to two for an isolated station, where the bit drew nothing.
            (self.net.port_count(n) > 0 || self.net.home_of(n).is_some())
                && self.net.node_tracks(n) > 1 && passing_candidate(&self.net, n).is_ok()
        }).collect();
        crate::progress::step("passing tracks: clearing old bits");
        let bits_off = |w: &mut TrackWorld, ns: &[u32]| {
            let ops: Vec<Op> = ns
                .iter()
                .filter_map(|&n| {
                    let mut d = w.net.station_data(n)?;
                    d.upgrades &= !upgrades::PASSING;
                    Some(Op::Station { node: n, data: Some(d) })
                })
                .collect();
            w.apply_and_derive(Op::Batch(ops)).is_ok()
        };
        // (a station whose data no longer passes on its own keeps its bit, as before)
        if !bits_off(self, &stations) {
            for &n in &stations {
                bits_off(self, &[n]);
            }
        }
        let rates: Vec<(u32, _)> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l)).map(|l| (l, self.net.line_tph[l as usize])).collect();
        let ran: Vec<u32> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.check_line(l).is_ok()).collect();
        // one edit of every station's passing tracks: Ok with the stations it took, or (undone) Err with those and the
        // stations on the lines it broke, all of them where it was refused or none stands on one
        let batch = |w: &mut TrackWorld, ns: &[u32]| -> Result<Vec<u32>, (Vec<u32>, Vec<u32>)> {
            let (ops, took) = w.passing_batch(ns);
            if took.is_empty() {
                return Ok(vec![]);
            }
            crate::progress::step(&format!("passing tracks: one edit for {} stations", took.len()));
            let all: Vec<u32> = took.iter().map(|x| x.0).collect();
            let Ok((inv, _, _)) = w.apply_rerouted(Op::Batch(ops), true) else { return Err((all.clone(), all)) };
            let broken: Vec<u32> = ran.iter().copied().filter(|&l| w.net.check_line(l).is_err()).collect();
            if broken.is_empty() {
                return Ok(all);
            }
            let _ = w.apply_rerouted(inv, false);
            let on: Vec<u32> = took.iter().filter(|x| x.1.iter().any(|l| broken.contains(l))).map(|x| x.0).collect();
            Err((all.clone(), if on.is_empty() { all } else { on }))
        };
        let multi: Vec<u32> = stations.iter().copied().filter(|&n| self.net.node_tracks(n) > 1).collect();
        let (mut laid, suspects) = match batch(self, &multi) {
            Ok(took) => (took, vec![]),
            Err((took, suspects)) => {
                let rest: Vec<u32> = took.iter().copied().filter(|n| !suspects.contains(n)).collect();
                match batch(self, &rest) {
                    Ok(laid) => (laid, suspects),
                    Err(_) => (vec![], took),
                }
            }
        };
        for &n in &suspects {
            crate::progress::step("passing tracks one at a time");
            if self.lay_one_passing(n, &ran) {
                laid.push(n);
            }
        }
        for (l, r) in rates {
            if self.net.line_ok(l) {
                self.net.line_tph[l as usize] = r;
            }
        }
        // Joined stop nodes share one upgrade, so keep only the first affected node per station.
        let mut seen: std::collections::HashSet<_> = laid.into_iter().filter_map(|n| self.net.station_of(n)).collect();
        lost.retain(|&n| self.net.station_of(n).is_some_and(|s| seen.insert(s)));
        lost
    }

    /// T-6179: the ops laying passing tracks at each of `stations` in id order (`passing_ops`, free), each on the
    /// network the ones before it leave, and the stations taken with the rail lines on their pieces before the cut;
    /// a station refused is left out. The network is left as it was: each station's ops are applied to read the next
    /// one's (its cuts' new ids would otherwise be handed out again), then all undone, so one edit can lay them all and
    /// claim the same ids back.
    pub(crate) fn passing_batch(&mut self, stations: &[u32]) -> (Vec<Op>, Vec<(u32, Vec<u32>)>) {
        let (mut ops, mut took, mut invs) = (vec![], vec![], vec![]);
        for (k, &n) in stations.iter().enumerate() {
            crate::progress::step_of("passing tracks", crate::progress::Unit::Stations, k, stations.len());
            let lines = rail_lines_at(&self.net, n);
            let Ok((o, fresh)) = self.passing_ops(n, true) else { continue };
            match self.apply_and_derive(Op::Batch(o.clone())) {
                Ok((inv, _, _)) => {
                    invs.push(inv);
                    ops.push(Op::Batch(o));
                    took.push((n, lines));
                }
                Err(_) => {
                    fresh.0.iter().for_each(|&x| self.net.release_node(x));
                    fresh.1.iter().for_each(|&x| self.net.release_edge(x));
                }
            }
        }
        for inv in invs.into_iter().rev() {
            let _ = self.apply_and_derive(inv);
        }
        (ops, took)
    }

    /// Station `n`'s passing tracks as an edit of their own, kept where every line of `ran` still runs.
    fn lay_one_passing(&mut self, n: u32, ran: &[u32]) -> bool {
        let Ok((ops, fresh)) = self.passing_ops(n, true) else { return false };
        match self.apply_rerouted(Op::Batch(ops), true) {
            Ok(_) if ran.iter().all(|&l| self.net.check_line(l).is_ok()) => return true,
            Ok((inv, _, _)) => {
                let _ = self.apply_rerouted(inv, false);
            }
            Err(_) => {}
        }
        fresh.0.iter().for_each(|&x| self.net.release_node(x));
        fresh.1.iter().for_each(|&x| self.net.release_edge(x));
        false
    }
}

/// The rail lines on the pieces station `n` stands on: its anchor's piece, or a node station's pieces.
fn rail_lines_at(net: &Network, n: u32) -> Vec<u32> {
    let pieces: Vec<u32> = match net.anchor_of(n) {
        Some((e, _)) => vec![e],
        None => net.ports_at(n).ends().iter().map(|&c| c >> 1).collect(),
    };
    let mut lines: Vec<u32> = pieces.iter().filter(|&&e| net.edge_ok(e)).flat_map(|&e| net.lines_on_edge(e).iter().copied()).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)).collect();
    lines.sort_unstable();
    lines.dedup();
    lines
}

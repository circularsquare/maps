//! Passing tracks use the station's Add a track once for all requested sides so opposite ways stay paired.
//! The button adds a platform per new track and sends stopping lines out when the tracks enter service.
//! Old saves need their original cuts and allocation order to preserve routes.

use super::addtrack::{best_windows, station_joint, station_run, LaidTracks, Windows};
use super::compile::{WAY_AB, WAY_BA};
use super::loops::snap_window;
use super::net::{Issue, Network, PlatformAt, StationData, Where, FACE_LEFT, FACE_RIGHT};
use super::params::TrainType;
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
    if net.platform_len(n) == 0 || d.berth.is_some() || d.road.is_some() || net.node_kind(n).spec().ring || super::loops::on_loop(net, n, false) || net.station_passing_state(n) > 0 {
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
            let wins: Windows = net.anchor_stretch(n, net.platform_reach(n) + r, &|j| station_joint(passing_sides, net, j, &net.ports_at(j)))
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
        self.station_add_quote(n, passing_sides, false)
    }

    /// Whether passing tracks are refused at station `n` only because a junction leaves them no room to join the line.
    pub(crate) fn passing_no_room(&self, n: u32) -> bool {
        passing_allowed(self, n).is_ok()
            && self.station_add_quote(n, passing_sides, false).is_nan()
            && !self.station_add_quote(n, passing_sides, true).is_nan()
    }
}

impl TrackWorld {
    pub(crate) fn passing_ops(&mut self, n: u32, free: bool) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        passing_allowed(&self.net, n)?;
        let wins = if free { legacy_windows(&self.net, n)? } else { self.net.station_segment(n, passing_sides, false)? };
        let wins = wins.into_iter().map(|(e, spans)| (e, false, spans)).collect();
        self.station_add_ops(n, |t, rh, _| passing_sides(t, rh), wins, false, free, |net, laid, built_planned, ops| {
            Self::passing_platforms(net, n, laid, ops)?;
            if !built_planned {
                ops.push(Op::Outer { stations: vec![n] });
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

    /// At each of `stations` with usable passing tracks, an `Auto` stop goes on the outer passing platform if its line is
    /// the only one there that way or a faster line shares the way, unless that faster line already runs on the passing
    /// track. Faster: a line passing without stopping, then fewest stops, then Fast trains, with every line that ends there
    /// (`ends_at`) after the others; equals stay where they are.
    /// Reads the lines' stored `runs`, so it runs once those are settled (`apply_rerouted_inner`, and the load step
    /// `move_off_through_tracks`).
    pub(crate) fn outer_plat_ops(&self, stations: &[u32]) -> Vec<Op> {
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
        let at: Vec<(u32, Vec<u32>)> = stations.iter().filter(|&&n| net.node_ok(n) && net.is_station(n) && net.by_track(n))
            .map(|&n| (n, rail_lines_at(net, n))).collect();
        let through = net.through_places(&at);
        for &(n, ref lines) in &at {
            for side in 0..2u8 {
                let Some(outer) = outer_for(n, side) else { continue };
                let stopping = lines.iter().filter_map(|&l| {
                    let stop = net.line_runs(l).iter().flatten().find(|s| s.node == n && s.side == side)?;
                    Some((true, l, stop.place))
                });
                let passing = through.get(&n).into_iter().flatten().filter(|x| x.1 == side).map(|x| (false, x.0, x.2));
                // each line this way: its rank (least is fastest; the first parts are whether it ends here and whether it
                // stops this way), id and platform
                let users: Vec<((bool, bool, usize, bool), u32, Option<u8>)> = stopping.chain(passing)
                    .map(|(stops, l, place)| ((net.ends_at(l, n), stops, net.line_stops(l).len(), net.line_type(l) != TrainType::HighSpeed), l, place)).collect();
                let Some(fastest) = users.iter().map(|u| u.0).min() else { continue };
                let faster_outside = users.iter().any(|u| u.0 == fastest && u.2 == Some(outer));
                for &(rank, l, place) in &users {
                    if rank.1 && place != Some(outer) && (users.len() == 1 || (rank > fastest && !faster_outside)) {
                        by_line.entry(l).or_default().push((n, side, outer));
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
                    for i in 0..d.circuit.runs()[r].len() {
                        if d.circuit.runs()[r][i].node == n && d.circuit.runs()[r][i].side == side && d.circuit.arriving(r, i).pin == crate::track::runs::Pin::Auto {
                            d.circuit.change_stop(r, i, |s| s.put(n, side, Some(place)));
                            moved_any = true;
                        }
                    }
                }
            }
            if !moved_any {
                continue;
            }
            d.sync_stops(net);
            if !crate::track::net::CycleInput::on_track(net, l, &mut d, crate::track::net::View::of_built(self.was_built(l))) {
                continue;
            }
            ops.push(Op::Line { id: l, data: Some(d) });
        }
        ops
    }

    /// T-3972 (07-saves 9): every station saved with passing tracks (the `PASSING` bit) gets them as real track, free,
    /// before the service is worked out, and the bit goes; where they can't be laid (single track, where the bit did
    /// nothing, a station across pieces, no room) or a line that ran would not, only the bit goes. Returns
    /// stations that lost working passing tracks, in node order.
    /// T-6179: the whole save's passing tracks are one edit (`passing_batch`), so its follow-ups and the check of every
    /// line that ran are paid once, not per station (687 stations took 4 minutes one by one). Where that edit breaks a
    /// line, the stations on the broken lines are left out of a second one and laid one by one after it.
    /// `no_route`: the lines this load has already found no route for, not searched for again in the one edit.
    pub fn lay_old_passing(&mut self, no_route: &[u32]) -> Vec<u32> {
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
            let Ok(inv) = w.apply_rerouted_except(Op::Batch(ops), no_route) else { return Err((all.clone(), all)) };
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
            match self.apply_plan(Op::Batch(o.clone()), true) {
                Ok(inv) => {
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
        self.take_back_plans(invs.into_iter().rev());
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

/// The pieces station `n` stands on: its anchor's piece, or a node station's pieces.
fn pieces_at(net: &Network, n: u32) -> Vec<u32> {
    match net.anchor_of(n) {
        Some((e, _)) => vec![e],
        None => net.ports_at(n).ends().iter().map(|&c| c >> 1).collect(),
    }
}

/// The rail lines whose way out runs on the pieces station `n` stands on.
pub(super) fn rail_lines_at(net: &Network, n: u32) -> Vec<u32> {
    let lines = pieces_at(net, n).into_iter().filter(|&e| net.edge_ok(e)).flat_map(|e| net.lines_on_edge(e).iter().copied());
    only_rail(net, lines.collect())
}

/// `rail_lines_at` for stations `at` together, and the lines there only on their way back.
pub(super) fn rail_lines_at_both_ways(net: &Network, at: &[u32]) -> Vec<u32> {
    let mut pieces: Vec<u32> = at.iter().flat_map(|&n| pieces_at(net, n)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    only_rail(net, net.lines_over(&pieces))
}

fn only_rail(net: &Network, mut lines: Vec<u32>) -> Vec<u32> {
    lines.retain(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l));
    lines.sort_unstable();
    lines.dedup();
    lines
}

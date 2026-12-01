//! T-3971: passing loops on single track as real track (notes/T-4758.md "Real passing loops"; T-3444 design 05-sim
//! section 4 and 01-model's table). A station on two-way single track with a platform each way stands on two tracks:
//! its platform and `RUN_OUT_M` past each end are a piece of double track, the single track joining both its tracks at
//! each end, so it is an ordinary station by the station rules (one platform each way, so no picks). The station tool
//! and the platform switch lay the loop in their edit (`TrackApi::with_loops`); a load lays it, free, for a station
//! saved with its loop only drawn (`TrackWorld::lay_old_loops`). A station whose loop cannot be laid (a cut on a ramp)
//! keeps the drawn loop: one platform track both ways, the single-track section cut there (capacity.rs).

use super::net::{EdgeData, Network};
use super::twin::Twin;
use super::params::TrackKind;
use super::tracks::{Join, TrackRec, Tracks};
use super::world::{Op, TrackWorld};

/// How far a loop's double track runs past its platform's ends, m, as a junction keeps room past a platform
/// (`BRANCH_CLEAR`); also what a station keeps double where its track is rebuilt single (rebuild.rs).
pub const RUN_OUT_M: f64 = 20.0;
/// The platform a loop is allowed room for when it is told from other double track, m: the longest there is, so a
/// station's platform made shorter on its loop leaves it a loop (its price and upkeep stay as they were).
const LOOP_PLATFORM_M: f64 = crate::track::params::PLATFORM_MAX as f64;
/// T-4518: a cut keeps this far from a piece's ends, m: `split_plan` keeps 5 m from either end and snaps 2 m.
pub const CUT_ROOM_M: f64 = 7.0;
/// T-4518: a stretch left this short between two kept ones, m, goes with them.
pub const MIN_WINDOW_M: f64 = 10.0;

/// Piece `e` is a crossover's single: an end of it is linked onto a track across (T-3974).
pub(crate) fn crossover(net: &Network, e: u32) -> bool {
    net.edge_recs[e as usize].recs().iter().any(|r| r.join.iter().any(|j| j.is_link()))
}

/// Station `n` stands on two-way single track with a platform each way: its loop is only drawn.
pub fn wants_loop(net: &Network, n: u32) -> bool {
    if !net.node_ok(n) || net.platform_len(n) == 0 || net.one_track(n) {
        return false;
    }
    let Some(d) = net.station_data(n) else { return false };
    if d.berth.is_some() || d.road.is_some() || net.axis_platform_ids(n).iter().any(|p| p.is_none()) {
        return false;
    }
    let single = |e: u32| net.edge_ok(e) && net.edge_recs[e as usize].n() == 1;
    let two_way = |e: u32| single(e) && !crossover(net, e) && net.edge_kind[e as usize] != TrackKind::Busway && !matches!(net.edge_way(e), 1 | 2);
    match net.anchor_of(n) {
        Some((e, _)) => two_way(e),
        None => {
            let ends = net.node_ports[n as usize].ends();
            ends.iter().all(|&c| single(c >> 1)) && ends.iter().any(|&c| two_way(c >> 1))
        }
    }
}

/// Station `n` stands on a passing loop: its platforms are on a short piece of double track (no longer than the
/// longest windows of the stations on it, `station_windows` for `LOOP_PLATFORM_M`) with single track beyond both
/// ends, or beyond one end and a track end at the other (a piece with no single track at either end is plain double
/// track, however short). It is priced as a one-track station, its second track as the track it is (Anita 2026-11-30: a loop's extra track is a little cost),
/// and pays a one-track station's upkeep. A station switched to one platform track on a loop is still on it.
/// `built`: counting only the tracks laid, as `station_price_built` prices a station beside a track still in the
/// blueprint (a neighbour or a station still in the blueprint is not there, a track planned on a neighbour neither).
pub fn on_loop(net: &Network, n: u32, built: bool) -> bool {
    if !net.node_ok(n) || net.platform_len(n) == 0 {
        return false;
    }
    let (pieces, cap): (Vec<u32>, f64) = match net.anchor_of(n) {
        Some((e, _)) => {
            // (built: the constructed stations alone, one still in the blueprint adds no room)
            let on: Vec<u32> = net.anchors_on(e).filter(|&m| !built || m == n || net.station_built(m)).collect();
            let room = on.iter().map(|_| LOOP_PLATFORM_M + 2.0 * RUN_OUT_M).sum::<f64>();
            (vec![e], room + 2.0 * CUT_ROOM_M + MIN_WINDOW_M * (on.len() as f64 - 1.0))
        }
        None => (net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).filter(|&c| !built || net.edge_built[c as usize]).collect(), LOOP_PLATFORM_M + RUN_OUT_M + CUT_ROOM_M),
    };
    let tracks = |e: u32| if built { net.built_tracks(e) as usize } else { net.edge_recs[e as usize].n() as usize };
    // what lies beyond a far end: pieces that are not double, with no station on them; some single track at one end at
    // least. `built`: the constructed network alone, a piece or a station in the blueprint is not there to be read
    let double = |e: u32| if built { net.built_tracks(e) >= 2 } else { net.edge_recs[e as usize].n() >= 2 };
    let there = |c: u32| net.edge_ok(c) && (!built || net.edge_built[c as usize]);
    let single_beyond = |e: u32| {
        let mut meets = false;
        for which in 0..2u32 {
            let k = net.end_node(e, which);
            if k == n {
                continue;
            }
            let others: Vec<u32> = net.node_ports[k as usize].ends().iter().map(|&c| c >> 1).filter(|&c| c != e && there(c)).collect();
            if (net.platform_len(k) != 0 && (!built || net.station_built(k))) || others.iter().any(|&c| double(c)) {
                return false;
            }
            meets |= !others.is_empty();
        }
        meets
    };
    !pieces.is_empty() && pieces.iter().all(|&e| net.edge_ok(e) && tracks(e) == 2 && !crossover(net, e) && net.edge_len[e as usize] <= cap && single_beyond(e))
}

/// The stretches of piece `e`, from end a, m, that the stations `wants` names keep or get double: from a station at
/// an end its platform's reach and `RUN_OUT_M`, around an anchor on it its platform and `RUN_OUT_M` each side. Run
/// together where less than `MIN_WINDOW_M` is left between, and out to an end where less than `CUT_ROOM_M` is.
pub fn station_windows(net: &Network, e: u32, wants: &dyn Fn(u32) -> bool) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut keep: Vec<(f64, f64)> = vec![];
    for which in 0..2u32 {
        let n = net.end_node(e, which);
        if net.platform_len(n) > 0 && wants(n) {
            let r = net.platform_reach(n) + RUN_OUT_M;
            let (mut a, mut b) = if which == 0 { (0.0, r) } else { (len - r, len) };
            if let Ok(pushes) = net.station_spread(n) {
                for p in pushes.iter().filter(|p| p.piece == e) {
                    a = a.min(p.s[0] - p.l[0] - RUN_OUT_M);
                    b = b.max(p.s[1] + p.l[1] + RUN_OUT_M);
                }
            }
            keep.push((a.max(0.0), b.min(len)));
        }
    }
    for (m, mid) in net.anchors_by_record(e) {
        if wants(m) {
            let r = net.platform_len(m) as f64 / 2.0 + RUN_OUT_M;
            let (mut a, mut b) = (mid - r, mid + r);
            if let Ok(pushes) = net.station_spread(m) {
                for p in pushes.iter().filter(|p| p.piece == e) {
                    a = a.min(p.s[0] - p.l[0] - RUN_OUT_M);
                    b = b.max(p.s[1] + p.l[1] + RUN_OUT_M);
                }
            }
            keep.push((a.max(0.0), b.min(len)));
        }
    }
    keep.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = vec![];
    for (a, b) in keep {
        let (a, b) = (if a < CUT_ROOM_M { 0.0 } else { a }, if b > len - CUT_ROOM_M { len } else { b });
        match out.last_mut() {
            Some(k) if a < k.1 + MIN_WINDOW_M => k.1 = k.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The stations whose loops piece `e` is to take: an anchor on it, a station at either end (`wants_loop`).
fn loop_stations(net: &Network, e: u32) -> Vec<u32> {
    let ends = (0..2u32).map(|w| net.end_node(e, w));
    ends.chain(net.anchors_on(e)).filter(|&n| net.platform_len(n) > 0 && wants_loop(net, n)).collect()
}

/// One single-track piece's loops: the stretches made double (`station_windows`).
pub struct LoopPlan {
    pub edge: u32,
    wins: Vec<(f64, f64)>,
}

impl LoopPlan {
    /// T-3972: piece `edge` cut at the ends of `wins` (`TrackWorld::loop_splits`), for passing tracks.
    pub(crate) fn new(edge: u32, wins: Vec<(f64, f64)>) -> LoopPlan {
        LoopPlan { edge, wins }
    }
}

/// The loops stations `stations` (each `wants_loop`) call for, one plan per piece: an anchor's piece, a node's
/// two-way single pieces. Worked out before any is laid, so a node station's pieces each keep their stretch from it.
pub fn loop_plans(net: &Network, stations: &[u32]) -> Vec<LoopPlan> {
    let mut pieces: Vec<u32> = vec![];
    for &n in stations {
        match net.anchor_of(n) {
            Some((e, _)) => pieces.push(e),
            None => pieces.extend(net.node_ports[n as usize].ends().iter().map(|&c| c >> 1)),
        }
    }
    pieces.sort_unstable();
    pieces.dedup();
    let wants = |n: u32| wants_loop(net, n);
    pieces
        .into_iter()
        .filter(|&e| net.edge_ok(e) && net.edge_recs[e as usize].n() == 1 && !crossover(net, e) && !matches!(net.edge_way(e), 1 | 2))
        .map(|e| LoopPlan { edge: e, wins: station_windows(net, e, &wants) })
        .filter(|p| !p.wins.is_empty())
        .collect()
}

/// Piece `single`'s tracks as a loop's double: the old track keeps its key and joins (a join to one track of a double
/// joins by way on two, as Add a track has it); `hold` (constructed track, the station tool's loop) puts the new one in
/// the blueprint beside it, the old one running both ways until Construct (T-4520).
fn loop_tracks(single: &Tracks, hold: bool) -> Tracks {
    let r = single.recs()[0];
    let join = r.join.map(|j| if j.side().is_some() { Join::Auto } else { j });
    let key = if r.key == 0 { 1 } else { 0 };
    // (the old track keeps its end ids and its purpose; the new one has no end ids, so its ends meet the ends across by
    // Auto's rule, as an Add a track's new track does)
    let new = TrackRec { key, way: 0, partner: Some(r.key), join, end: [0; 2], planned: hold, held: false, only: 0, set: false, off: None };
    let old = TrackRec { way: 0, partner: Some(key), join, planned: false, held: hold, off: None, ..r };
    Tracks::from_recs(vec![new, old])
}

impl TrackWorld {
    /// The splits laying plan `p`'s loops, from the piece's far end so each split's chainage is still its own, the
    /// parts they leave that are made double (ids after the splits), and the node and edge ids handed out for them.
    pub(crate) fn loop_splits(&mut self, p: &LoopPlan) -> (Vec<Op>, Vec<u32>, (Vec<u32>, Vec<u32>)) {
        let e = p.edge;
        let len = self.net.edge_len[e as usize];
        let mut cuts: Vec<f64> = p.wins.iter().flat_map(|&(a, b)| [a, b]).filter(|&s| s > 0.0 && s < len).collect();
        cuts.dedup();
        let mut bounds = vec![0.0];
        bounds.extend(&cuts);
        bounds.push(len);
        let inside: Vec<bool> = bounds.windows(2).map(|b| (b[0] + b[1]) / 2.0).map(|m| p.wins.iter().any(|&(a, b)| m > a && m < b)).collect();
        let (mut ops, mut fresh) = (vec![], (vec![], vec![]));
        let mut ids = vec![e; bounds.len() - 1];
        for (i, &s) in cuts.iter().enumerate().rev() {
            let (node, new_edge) = (self.net.alloc_node(), self.net.alloc_edge());
            fresh.0.push(node);
            fresh.1.push(new_edge);
            ops.push(Op::Split { edge: e, s, node, new_edge });
            ids[i + 1] = new_edge;
        }
        let parts = ids.into_iter().zip(inside).filter(|x| x.1).map(|x| x.0).collect();
        (ops, parts, fresh)
    }

    /// The ops making each of `parts` (single track, as the splits left it) a loop's double (`loop_tracks`); `free` says
    /// of a part whether both tracks are as built as the piece (a save's loop, its stations built).
    pub(crate) fn loop_edges(&self, parts: &[u32], free: &dyn Fn(&Network, u32) -> bool) -> Vec<Op> {
        parts
            .iter()
            .filter_map(|&p| {
                let d = self.net.edge_data(p)?;
                let tracks = loop_tracks(&d.tracks, d.built && !free(&self.net, p));
                Some(Op::Edge { id: p, data: Some(EdgeData { tracks, ..d }) })
            })
            .collect()
    }

    /// T-3971 (07-saves 9): every station saved on two-way single track with a platform each way, its passing loop only
    /// drawn, gets the loop as real track, free, before the service is worked out: per piece its splits, then its parts
    /// made double, each with an edit's follow-ups (`apply_rerouted`: the anchors onto both tracks, the lines onto the
    /// track running their way, their returns routed again). A piece whose loop leaves a line that ran unable to is put
    /// back as it was. Every line keeps the rates it was loaded with. How many pieces took loops.
    pub fn lay_old_loops(&mut self) -> usize {
        let stations: Vec<u32> = (0..self.net.node_count() as u32).filter(|&n| wants_loop(&self.net, n)).collect();
        if stations.is_empty() {
            return 0;
        }
        let plans = loop_plans(&self.net, &stations);
        // (an edit's follow-ups can make lines of their own, twins: the rates are kept of the lines there are)
        let rates: Vec<(u32, _)> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.line_twin_of(l) == Twin::None).map(|l| (l, self.net.line_tph[l as usize])).collect();
        let mut laid = 0;
        for p in &plans {
            let ran: Vec<u32> = self.net.lines_on_edge(p.edge).iter().copied().filter(|&l| self.net.line_ok(l) && self.net.check_line(l).is_ok()).collect();
            let (splits, parts, fresh) = self.loop_splits(p);
            let inv = if splits.is_empty() {
                None
            } else {
                match self.apply_rerouted(Op::Batch(splits), true) {
                    Ok((inv, _, _)) => Some(inv),
                    Err(_) => {
                        fresh.0.iter().for_each(|&n| self.net.release_node(n));
                        fresh.1.iter().for_each(|&e| self.net.release_edge(e));
                        continue;
                    }
                }
            };
            // a station not built yet on built track gets its second track in the blueprint, paid with the station
            let edges = self.loop_edges(&parts, &|net, part| loop_stations(net, part).iter().all(|&n| net.station_built(n)));
            let inv2 = self.apply_rerouted(Op::Batch(edges), true).ok().map(|x| x.0);
            if inv2.is_some() && ran.iter().all(|&l| self.net.check_line(l).is_ok()) {
                laid += 1;
                continue;
            }
            for inv in [inv2, inv].into_iter().flatten() {
                let _ = self.apply_rerouted(inv, false);
            }
            fresh.0.iter().for_each(|&n| self.net.release_node(n));
            fresh.1.iter().for_each(|&e| self.net.release_edge(e));
        }
        for (l, r) in rates {
            if self.net.line_ok(l) && self.net.line_twin_of(l) == Twin::None {
                self.net.line_tph[l as usize] = r;
            }
        }
        laid
    }
}

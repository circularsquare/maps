//! T-3971: passing loops on single track as real track (notes/T-4758.md "Real passing loops"; T-3444 design 05-sim
//! section 4 and 01-model's table). A station on two-way single track with a platform each way stands on two tracks:
//! its platform and `loop_run_out` past each end are a piece of double track, the single track joining both its tracks at
//! each end, so it is an ordinary station by the station rules (one platform each way, so no picks). The station tool
//! and the platform switch lay the loop in their edit (`TrackApi::with_loops`); a load lays it, free, for a station
//! saved with its loop only drawn (`TrackWorld::lay_old_loops`). A station whose loop cannot be laid (a cut on a ramp)
//! keeps the drawn loop: one platform track both ways, the single-track section cut there (capacity.rs).

use super::lateral::LineOff;
use super::net::conns::EndAt;
use super::net::{EdgeData, EndsState, Network, PlatformAt};
use super::params::TrackKind;
use super::tracks::{TrackRec, Tracks};
use super::world::{Op, TrackWorld};

/// Margin past a station's spread push for `passing.rs#legacy_windows` and `addtrack.rs#station_stretch`, and Add a
/// track's partial-stretch floor, m. Passing loops use `loop_run_out`.
pub const RUN_OUT_M: f64 = 20.0;

/// Shortest whole-metre run-out past each platform end in which a passing loop's new track moves one track pitch
/// (`TRACK_PITCH_M`) at `kind`'s least radius, so the tracks stay 4 m apart along the whole platform (tram 21 m,
/// rail 25 m, high speed 35 m).
pub fn loop_run_out(kind: TrackKind) -> f64 {
    super::lateral::min_ramp_len(super::params::TRACK_PITCH_M, kind.spec().min_radius).ceil()
}

/// A turnout onto single track already lets the train turn back.
pub(crate) fn run_out(net: &Network, e: u32, kind: TrackKind, here: u8, beyond: u8) -> f64 {
    let base = loop_run_out(kind);
    if here != beyond && here >= 2 && beyond >= 2 {
        base.max(super::throat::turn_run_out(net, e, kind, here))
    } else {
        base
    }
}

/// The platform a loop is allowed room for when it is told from other double track, m: the longest there is, so a
/// station's platform made shorter on its loop leaves it a loop (its price and upkeep stay as they were).
const LOOP_PLATFORM_M: f64 = crate::track::params::PLATFORM_MAX as f64;
/// T-4518: a cut keeps this far from a piece's ends, m: `split_plan` keeps 5 m from either end and snaps 2 m.
pub const CUT_ROOM_M: f64 = 7.0;
/// T-4518: a stretch left this short between two kept ones, m, goes with them.
pub const MIN_WINDOW_M: f64 = 10.0;

/// Maximum length of a passing loop holding `stations` stations with `run` m run-out each end (`on_loop`).
fn loop_cap(stations: usize, run: f64) -> f64 {
    let k = stations.max(1) as f64;
    k * (LOOP_PLATFORM_M + 2.0 * run) + 2.0 * CUT_ROOM_M + MIN_WINDOW_M * (k - 1.0)
}

/// Whether double track `pieces` is short enough to be the passing loop of the stations `on` takes there, `run` m past each.
fn fits_loop(net: &Network, pieces: &[u32], run: f64, on: impl Fn(u32) -> bool) -> bool {
    let long: f64 = pieces.iter().map(|&p| net.edge_len[p as usize]).sum();
    if long <= loop_cap(1, run) {
        return true;
    }
    let mut stations: Vec<u32> = pieces.iter().flat_map(|&p| net.platforms_on(p, 0.0).into_iter().map(|x| x.node)).filter(|&m| on(m)).collect();
    stations.sort_unstable();
    stations.dedup();
    long <= loop_cap(stations.len(), run)
}

/// The `loop_run` through `e` and whether it is double track of a length that allows a passing loop. `passing_loop_end`
/// holds on no other run, whatever lies beyond this one's ends.
pub(crate) fn loop_room(net: &Network, e: u32, built: bool) -> (Vec<u32>, bool) {
    if net.line_slots(e, built).len() != 2 {
        return (vec![e], false);
    }
    let pieces = loop_run(net, e, built);
    let run = pieces.iter().map(|&p| loop_run_out(net.edge_kind[p as usize])).fold(0.0, f64::max);
    let fits = fits_loop(net, &pieces, run, |_| true);
    (pieces, fits)
}

/// Piece `e` is a crossover's single (`is_crossover_single`).
pub(crate) fn crossover(net: &Network, e: u32) -> bool {
    net.is_crossover_single(e)
}

/// Station `n` is on track with a platform each way.
fn both_platforms(net: &Network, n: u32) -> bool {
    net.node_ok(n)
        && net.platform_len(n) != 0
        && !net.one_track(n)
        && net.station_data(n).is_some_and(|d| d.berth.is_none() && d.road.is_none())
        && net.node_platforms(n).count() >= 2
}

fn single(net: &Network, e: u32) -> bool {
    net.edge_ok(e) && net.edge_recs[e as usize].n() == 1
}

fn two_way_single(net: &Network, e: u32) -> bool {
    single(net, e) && !crossover(net, e) && net.edge_kind[e as usize] != TrackKind::Busway && !matches!(net.edge_way(e), 1 | 2)
}

/// Station `n` stands on two-way single track with a platform each way: its loop is only drawn.
pub fn wants_loop(net: &Network, n: u32) -> bool {
    if !both_platforms(net, n) {
        return false;
    }
    let (single, two_way) = (|e: u32| single(net, e), |e: u32| two_way_single(net, e));
    let ports_two_way = || {
        let ends = net.node_ports[n as usize].ends();
        ends.iter().all(|&c| single(c >> 1)) && ends.iter().any(|&c| two_way(c >> 1))
    };
    match net.home_of(n) {
        Some((e, super::net::Where::Mid(_))) => two_way(e),
        Some((e, super::net::Where::End(_))) => two_way(e) || ports_two_way(),
        None => ports_two_way(),
    }
}

/// `wants_loop` for a load. In a save a 0.4 build wrote, also a station where double track becomes two-way single:
/// its single side takes the loop, so the double does not close to a point between the platforms. Never on later saves,
/// whose placed track must not move, and only where station and track are built alike with none planned, so a double
/// still in the blueprint gives nobody free built track.
fn wants_old_loop(net: &Network, n: u32) -> bool {
    if wants_loop(net, n) {
        return true;
    }
    if !net.legacy_04 || !both_platforms(net, n) {
        return false;
    }
    let p = net.ports_at(n);
    if p.n != 2 || p.side[0] == p.side[1] {
        return false;
    }
    let [a, b] = [p.end[0] >> 1, p.end[1] >> 1];
    let double = |e: u32| net.edge_ok(e) && net.edge_recs[e as usize].n() == 2;
    let alike = |e: u32| net.edge_built[e as usize] == net.station_built(n) && !net.edge_recs[e as usize].any_planned();
    ((two_way_single(net, a) && double(b)) || (double(a) && two_way_single(net, b))) && alike(a) && alike(b)
}

/// Station `n` stands on a passing loop: its platforms are on a short piece of double track (no longer than the
/// longest windows of the stations on it, `station_windows` for `LOOP_PLATFORM_M`) with single track beyond both
/// ends, or beyond one end and a track end at the other (a piece with no single track at either end is plain double
/// track, however short). It is priced as a one-track station, its second track as the track it is (Anita 2026-11-30: a loop's extra track is a little cost),
/// and pays a one-track station's upkeep. A station switched to one platform track on a loop is still on it.
/// `built`: counting only the tracks laid, as `station_price_built` prices a station beside a track still in the
/// blueprint (a neighbour or a station still in the blueprint is not there, a track planned on a neighbour neither).
pub fn on_loop(net: &Network, n: u32, built: bool) -> bool {
    on_loop_with(net, n, built, false)
}

/// Like `on_loop(net, n, false)`, ignoring crossovers cutting the loop so lengthening judges the loop the same
/// before and after clearing them.
pub(crate) fn on_loop_ignoring_xos(net: &Network, n: u32) -> bool {
    on_loop_with(net, n, false, true)
}

fn on_loop_with(net: &Network, n: u32, built: bool, skip_xos: bool) -> bool {
    if !net.node_ok(n) || net.platform_len(n) == 0 {
        return false;
    }
    let tracks = |e: u32| net.line_slots(e, built).len();
    // what lies beyond a far end: pieces that are not double, with no station on them; some single track at one end at
    // least. `built`: the constructed network alone, a piece or a station in the blueprint is not there to be read
    let there = |c: u32| net.edge_ok(c) && (!built || net.edge_built[c as usize]) && (!skip_xos || !crossover(net, c));
    let single_beyond = |pieces: &[u32]| {
        let mut meets = false;
        for &e in pieces {
            for which in 0..2u32 {
                let k = net.end_node(e, which);
                if k == n {
                    continue;
                }
                let others: Vec<u32> = net.node_ports[k as usize].ends().iter().map(|&c| c >> 1).filter(|&c| !pieces.contains(&c) && there(c)).collect();
                if (net.platform_len(k) != 0 && (!built || net.station_built(k))) || others.iter().any(|&c| tracks(c) >= 2) {
                    return false;
                }
                meets |= !others.is_empty();
            }
        }
        meets
    };
    match net.anchor_of(n) {
        Some((e, _)) => {
            if !net.edge_ok(e) || tracks(e) != 2 || crossover(net, e) {
                return false;
            }
            let pieces = loop_run_with(net, e, built, skip_xos);
            if !pieces.iter().all(|&p| net.edge_ok(p) && tracks(p) == 2 && !crossover(net, p)) || !single_beyond(&pieces) {
                return false;
            }
            // (built: the constructed stations alone, one still in the blueprint adds no room)
            fits_loop(net, &pieces, loop_run_out(net.edge_kind[e as usize]), |m| !built || m == n || net.station_built(m))
        }
        None => {
            let pieces: Vec<u32> = net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).filter(|&c| there(c)).collect();
            !pieces.is_empty()
                && pieces.iter().all(|&e| {
                    net.edge_ok(e)
                        && net.edge_len[e as usize] <= LOOP_PLATFORM_M + loop_run_out(net.edge_kind[e as usize]) + CUT_ROOM_M
                        && tracks(e) == 2
                        && !crossover(net, e)
                })
                && single_beyond(&pieces)
        }
    }
}

/// The nodes whose station reads one of nodes `vs`: the stations at the ends of the pieces at it or among `pieces`, the
/// anchors on any 2-track `loop_run` touching it (for `on_loop` across split loops of any length), and
/// the anchors whose platforms can reach them (`anchors_near`).
pub(crate) fn beside_nodes(n: &Network, vs: &[u32], pieces: &[u32], out: &mut Vec<u32>) {
    let ports = vs.iter().filter(|&&v| n.node_ok(v)).flat_map(|&v| n.node_ports[v as usize].ends().iter().map(|&c| c >> 1));
    let mut ys: Vec<u32> = pieces.iter().copied().chain(ports).filter(|&y| n.edge_ok(y)).collect();
    ys.sort_unstable();
    ys.dedup();
    for &y in &ys {
        out.extend([n.edge_a[y as usize], n.edge_b[y as usize]]);
        for built in [false, true] {
            if n.line_slots(y, built).len() == 2 {
                for p in loop_run(n, y, built) {
                    out.extend(n.stops_cut_on(p));
                }
            }
        }
    }
    out.extend(n.anchors_near(&ys));
}

/// A single can meet the loop several pieces away from the station on a split loop.
pub(crate) fn passing_loop_end(net: &Network, piece: u32) -> bool {
    // Blueprint tracks beside a built loop must not take away its turn.
    [false, true].into_iter().any(|built| {
        if net.line_slots(piece, built).len() != 2 {
            return false;
        }
        let pieces = loop_run(net, piece, built);
        pieces.iter().any(|&e| {
            (0..2).any(|w| {
                let n = net.end_node(e, w);
                if on_loop(net, n, built) {
                    return true;
                }
                // A through station can have a loop laid only on its single-track approach.
                // The double beyond the station counts for pricing, not for this turn.
                let ports = &net.ports_at(n);
                // The station's own piece can be either side: its home is the lower id where both are double.
                if ports.n != 2 || ports.side[0] == ports.side[1] || net.node_platforms(n).count() < 2 {
                    return false;
                }
                let len = pieces.iter().map(|&p| net.edge_len[p as usize]).sum::<f64>();
                snap_window(len, (0.0, net.platform_reach(n) + loop_run_out(net.edge_kind[e as usize]))).1 == len
            }) || net.stops_cut_on(e).any(|m| on_loop(net, m, built))
        })
    })
}

/// Every piece in `e`'s contiguous run of `loop_joint`s (degree-2 plain joints of matching track count and ways, with
/// no station on the joint; built tracks only when `built`). Symmetric for every piece in the run, so all stations on
/// a split loop see the same pieces and `kept.rs` invalidates every anchor on the run.
pub(crate) fn loop_run(net: &Network, e: u32, built: bool) -> Vec<u32> {
    loop_run_with(net, e, built, false)
}

fn loop_run_with(net: &Network, e: u32, built: bool, skip_xos: bool) -> Vec<u32> {
    if !net.edge_ok(e) {
        return vec![];
    }
    let mut pieces = vec![e];
    for start_w in 0..2u32 {
        let (mut cur, mut w) = (e, start_w);
        loop {
            let j = net.end_node(cur, w);
            let Some([ca, cb]) = loop_joint_ports(net, j, built, skip_xos) else {
                break;
            };
            let other_c = if (ca >> 1) == cur { cb } else { ca };
            let (next, nw) = (other_c >> 1, other_c & 1);
            // Every crossed node has degree 2, so any cycle revisits `e` first and has already walked the whole ring.
            if next == e {
                return pieces;
            }
            pieces.push(next);
            (cur, w) = (next, 1 - nw);
        }
    }
    pieces
}

/// The pieces station `n`'s platform runs on onto across a loop's joint (`Network::anchor_stretch`, `loop_joint`), or
/// a node station's pieces at the node, for `loop_plans`.
fn station_pieces(net: &Network, n: u32) -> Vec<u32> {
    match net.anchor_of(n) {
        Some(_) => net.anchor_stretch(n, f64::INFINITY, &|j| loop_joint(net, j, false)).into_iter().map(|x| x.0).collect(),
        None => net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).collect(),
    }
}

/// T-5722: a loop runs on across node `j`: a plain joint of two pieces with as many tracks (built tracks only when
/// `built`), running the same ways, with no station on `j`.
fn loop_joint(net: &Network, j: u32, built: bool) -> bool {
    loop_joint_ports(net, j, built, false).is_some()
}

fn loop_joint_ports(net: &Network, j: u32, built: bool, skip_xos: bool) -> Option<[u32; 2]> {
    if !net.node_ok(j) || (net.platform_len(j) > 0 && (!built || net.station_built(j))) {
        return None;
    }
    let p = net.ports_at(j);
    let mut ends = p.ends().iter().copied().filter(|&c| !skip_xos || !crossover(net, c >> 1));
    let (ca, cb) = (ends.next()?, ends.next()?);
    if ends.next().is_some() {
        return None;
    }
    let [a, b] = [ca >> 1, cb >> 1];
    if a == b || !net.edge_ok(a) || !net.edge_ok(b) {
        return None;
    }
    let count = net.line_slots(a, built).len();
    (count > 0 && count == net.line_slots(b, built).len() && net.edge_way(a) == net.edge_way(b)).then_some([ca, cb])
}

/// The anchors `wants` names whose platform with `run` each side reaches piece `e` (`Network::anchor_stretch`),
/// each with that stretch of `e`, by their records (an edit's batch has not derived its cuts yet).
fn anchors_reaching(net: &Network, e: u32, run: f64, wants: &dyn Fn(u32) -> bool) -> Vec<(u32, (f64, f64))> {
    let near = net.pieces_near(&[e]);
    let mut on: Vec<u32> = net
        .platforms
        .iter()
        .flatten()
        .filter(|p| matches!(p.at(), Some(PlatformAt::On { piece, .. }) if near.contains(&piece)) && net.node_ports.get(p.node as usize).is_some() && net.port_count(p.node) == 0)
        .map(|p| p.node)
        .filter(|&m| wants(m))
        .collect();
    on.sort_unstable();
    on.dedup();
    on.into_iter()
        .filter_map(|m| net.anchor_stretch(m, net.platform_len(m) as f64 / 2.0 + run, &|j| loop_joint(net, j, false)).into_iter().find(|x| x.0 == e).map(|x| (m, x.1)))
        .collect()
}

/// The stretches of piece `e`, from end a, m, that the stations `wants` names keep or get double: from a station at
/// an end its platform's reach and `run`, around an anchor its platform and `run` each side, followed across
/// the joints its platform runs on over (`anchors_reaching`), extending `push_margin` past any spread push on `e`. Run
/// together where less than `MIN_WINDOW_M` is left between, and out to an end where less than `CUT_ROOM_M` is. Each
/// stops at a blueprint node (`stop_at_blueprint`).
pub fn station_windows(net: &Network, e: u32, run: f64, push_margin: f64, wants: &dyn Fn(u32) -> bool) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let mut keep: Vec<(f64, f64)> = vec![];
    for which in 0..2u32 {
        let n = net.end_node(e, which);
        if net.platform_len(n) > 0 && wants(n) {
            let r = net.platform_reach(n) + run;
            let (mut a, mut b) = if which == 0 { (0.0, r) } else { (len - r, len) };
            if let Ok(pushes) = net.station_spread(n) {
                for p in pushes.iter().filter(|p| p.piece == e) {
                    a = a.min(p.s[0] - p.l[0] - push_margin);
                    b = b.max(p.s[1] + p.l[1] + push_margin);
                }
            }
            let from = if which == 0 { 0.0 } else { len };
            keep.push(stop_at_blueprint(net, e, from, (a.max(0.0), b.min(len))));
        }
    }
    for (m, (mut a, mut b)) in anchors_reaching(net, e, run, wants) {
        if let Ok(pushes) = net.station_spread(m) {
            for p in pushes.iter().filter(|p| p.piece == e) {
                a = a.min(p.s[0] - p.l[0] - push_margin);
                b = b.max(p.s[1] + p.l[1] + push_margin);
            }
        }
        // from its middle, or from the end its platform runs on over
        let from = match net.anchor_of(m) {
            Some((home, mid)) if home == e => mid,
            _ if net.platform_walk(m).iter().flatten().flat_map(|s| &s.hops).any(|h| h.piece == e && h.end == 1) => len,
            _ => 0.0,
        };
        keep.push(stop_at_blueprint(net, e, from, (a.max(0.0), b.min(len))));
    }
    merge_windows(net, e, keep)
}

/// Stretch `(a, b)` of piece `e`, laid out both ways from `from` on it, stopped at the first blueprint node each way as
/// at a junction, and run out to one less than `CUT_ROOM_M` past its end.
pub(crate) fn stop_at_blueprint(net: &Network, e: u32, from: f64, (a, b): (f64, f64)) -> (f64, f64) {
    let back = net.next_blueprint_node(e, from, false).filter(|n| a < n.1 + CUT_ROOM_M);
    let on = net.next_blueprint_node(e, from, true).filter(|n| b > n.1 - CUT_ROOM_M);
    (back.map_or(a, |n| n.1), on.map_or(b, |n| n.1))
}

/// The stretches `keep` of piece `e` in order, run together and out to its ends (`station_windows`), but never over ground
/// none of them holds past a blueprint node.
pub(crate) fn merge_windows(net: &Network, e: u32, mut keep: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    let len = net.edge_len[e as usize];
    let node_in = |a: f64, b: f64| net.edge_recs[e as usize].blueprint_nodes().iter().any(|n| (a..=b).contains(&n.chainage()));
    keep.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = vec![];
    for w in keep {
        let to = snap_window(len, w);
        let (a, b) = (if node_in(to.0, w.0) { w.0 } else { to.0 }, if node_in(w.1, to.1) { w.1 } else { to.1 });
        match out.last_mut() {
            Some(k) if a <= k.1 || a < k.1 + MIN_WINDOW_M && !node_in(k.1, a) => k.1 = k.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Stretch `(a, b)` of a piece `len` m long run out to an end less than `CUT_ROOM_M` away.
pub(crate) fn snap_window(len: f64, (a, b): (f64, f64)) -> (f64, f64) {
    (if a < CUT_ROOM_M { 0.0 } else { a }, if b > len - CUT_ROOM_M { len } else { b })
}

/// The stations whose loops piece `e` is to take: an anchor whose platform reaches it, a station at either end
/// (`wants_old_loop`).
fn loop_stations(net: &Network, e: u32) -> Vec<u32> {
    let wants = |n: u32| net.platform_len(n) > 0 && wants_old_loop(net, n);
    let ends = (0..2u32).map(|w| net.end_node(e, w)).filter(|&n| wants(n));
    ends.chain(anchors_reaching(net, e, loop_run_out(net.edge_kind[e as usize]), &wants).into_iter().map(|x| x.0)).collect()
}

/// One single-track piece's loops: the stretches made double (`station_windows`).
pub struct LoopPlan {
    pub edge: u32,
    wins: Vec<(f64, f64)>,
    side: bool,
}

/// The loops stations `stations` (each `wants`: `wants_loop`, or a load's `wants_old_loop`) call for, one plan per piece:
/// an anchor's piece, a node's two-way single pieces. Worked out before any is laid, so a node station's pieces each
/// keep their stretch from it.
pub fn loop_plans(net: &Network, stations: &[u32], wants: fn(&Network, u32) -> bool) -> Vec<LoopPlan> {
    let mut pieces = std::collections::BTreeMap::new();
    for &n in stations {
        let mut on = station_pieces(net, n);
        on.retain(|&e| net.edge_ok(e) && net.edge_recs[e as usize].n() == 1 && !crossover(net, e) && !matches!(net.edge_way(e), 1 | 2));
        // A loop crossing a joint must keep the same side, including where stations share a piece.
        let side = on.iter().find_map(|e| pieces.get(e).copied()).unwrap_or_else(|| net.station_sides(n).near);
        for e in on {
            pieces.insert(e, side);
        }
    }
    pieces
        .into_iter()
        .map(|(e, side)| {
            let run = loop_run_out(net.edge_kind[e as usize]);
            LoopPlan { edge: e, side, wins: station_windows(net, e, run, run, &|n| wants(net, n)) }
        })
        .filter(|p| !p.wins.is_empty())
        .collect()
}

/// `plans` (by piece, as `loop_plans` returns them) in groups to be laid each in one edit: the pieces of one of
/// `stations` go together, so no half of a station is laid against single track on its other side.
fn loop_groups(net: &Network, plans: Vec<LoopPlan>, stations: &[u32]) -> Vec<Vec<LoopPlan>> {
    let mut first: Vec<usize> = (0..plans.len()).collect();
    let find = |first: &[usize], mut i: usize| {
        while first[i] != i {
            i = first[i];
        }
        i
    };
    for &n in stations {
        let on: Vec<usize> = station_pieces(net, n).iter().filter_map(|e| plans.binary_search_by_key(e, |p| p.edge).ok()).collect();
        for w in on.windows(2) {
            let (a, b) = (find(&first, w[0]), find(&first, w[1]));
            first[a.max(b)] = a.min(b);
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<LoopPlan>> = Default::default();
    for (i, p) in plans.into_iter().enumerate() {
        groups.entry(find(&first, i)).or_default().push(p);
    }
    groups.into_values().collect()
}

/// Piece `p`'s tracks (`single`) as a loop's double (R3, `laid_beside`): the old track keeps its key, joins (a join to
/// one track of a double joins by way on two, as Add a track has it) and place; the new track is laid beside it on the
/// side that lines the loop up with a double it meets across a plain joint (a single kept off the centre line), so
/// that joint can be joined (`join_across` needs the same base offsets) and a platform runs on across it, on the left
/// where neither side or both do. `hold` (constructed track, the station tool's loop) puts the new one in the
/// blueprint beside it, the old one running both ways until Construct (T-4520).
fn loop_tracks(net: &Network, p: u32, single: &Tracks, hold: bool, side: bool) -> Tracks {
    let r = single.recs()[0];
    let join = r.join;
    let key = if r.key == 0 { 1 } else { 0 };
    // T-6551: widening 1 -> 2 clears the old single's end ids (as `rebuild`'s `1 -> 2+` does) so `store_joins_ops`
    // replaces any 1-to-2 fan with clean 1-to-1 joins at the loop's ends.
    let new = TrackRec { key, way: 0, partner: Some(r.key), join, end: [0; 2], planned: hold, held: false, set: false, off: None };
    let old = TrackRec { way: 0, partner: Some(key), join, end: [0; 2], planned: false, held: hold, ..r };
    let lines_up = |t: &Tracks| {
        [0u32, 1].into_iter().any(|end| {
            let n = net.end_node(p, end);
            net.plain_joint_other(n, p).is_some_and(|(o, which)| net.rails_run_on(n, p << 1 | end, t, o << 1 | which))
        })
    };
    let [left, right] = [vec![new, old], vec![old, new]].map(|recs| single.laid_beside(recs));
    let mut tracks = if !lines_up(&left) && lines_up(&right) { right } else { left };
    for (slot, t) in tracks.recs_mut().iter_mut().enumerate() {
        t.way = super::compile::default_way(2, slot, side);
    }
    tracks
}

/// T-4932: the ops giving every track end at `nodes` (a loop's end nodes, `ports.n >= 2`) an explicit track end id and
/// saving the node's pairs (`Op::Conns`), so loop ends never depend on `Auto` joins across rebuilds or reloads.
/// For a newly doubled piece in `doubled` whose old track already held an end id at the node, the new track copies the
/// old track's explicit pairs to ends that already held ids (preserving any junction restriction) and falls back to
/// `Auto`'s rule otherwise.
pub(crate) fn loop_link_ops(net: &Network, nodes: &[u32], doubled: &[u32]) -> Vec<Op> {
    let mut nodes: Vec<u32> = nodes.iter().copied().filter(|&n| net.node_ok(n) && net.port_count(n) >= 2).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let mut next = net.next_end;
    let mut edges: std::collections::BTreeMap<u32, EdgeData> = std::collections::BTreeMap::new();
    let mut conns_ops: Vec<Op> = vec![];
    let pair = |a: u32, b: u32| (a.min(b), a.max(b));
    for n in nodes {
        let ends = net.node_ends(n);
        if ends.iter().all(|x| x.at.id != 0) {
            continue;
        }
        let p = &net.ports_at(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let auto = net.connector(n, p, &at, false);
        let mut ids: Vec<u32> = at.iter().map(|x| x.id).collect();
        let mut fresh = vec![false; ids.len()];
        for (i, id) in ids.iter_mut().enumerate() {
            if *id == 0 {
                (*id, fresh[i]) = (next, true);
                next += 1;
            }
        }
        let old_partner: Vec<u32> = ends
            .iter()
            .enumerate()
            .map(|(i, x)| {
                if fresh[i] && doubled.contains(&x.edge) && net.edge_recs[x.edge as usize].n() == 2 {
                    net.edge_recs[x.edge as usize].recs()[1 - x.slot].end[x.w]
                } else {
                    0
                }
            })
            .collect();
        let existing = net.conns_at(n);
        // Re-pair track-to-track via `auto` whenever a newly doubled piece meets another 2-track piece across `n`,
        // dropping any old single-to-double cross-rank pair (e.g. an adjacent passing loop doubled later).
        let re_pair = |a: u32, b: u32| {
            a != b
                && (doubled.contains(&a) || doubled.contains(&b))
                && net.edge_recs[a as usize].n() == 2
                && net.edge_recs[b as usize].n() == 2
        };
        let mut conns: Vec<(u32, u32)> = existing
            .iter()
            .copied()
            .filter(|&(u, v)| {
                let ea = ends.iter().find(|x| x.at.id == u).map(|x| x.edge);
                let eb = ends.iter().find(|x| x.at.id == v).map(|x| x.edge);
                !matches!((ea, eb), (Some(a), Some(b)) if re_pair(a, b))
            })
            .collect();
        for a in 0..ids.len() {
            for b in a + 1..ids.len() {
                let re_paired = re_pair(ends[a].edge, ends[b].edge);
                if !(fresh[a] || fresh[b] || re_paired) {
                    continue;
                }
                if p.side[at[a].port as usize] == p.side[at[b].port as usize] || at[a].loose || at[b].loose {
                    continue;
                }
                let orig = |i: usize| if fresh[i] { old_partner[i] } else { ids[i] };
                let (oa, ob) = (orig(a), orig(b));
                let was_connected = oa == 0 || ob == 0 || existing.binary_search(&pair(oa, ob)).is_ok();
                if (was_connected || re_paired) && auto(a, b) {
                    conns.push(pair(ids[a], ids[b]));
                }
            }
        }
        conns.sort_unstable();
        conns.dedup();
        for (i, x) in ends.iter().enumerate().filter(|(i, _)| fresh[*i]) {
            let d = edges.entry(x.edge).or_insert_with(|| net.edge_data(x.edge).unwrap());
            d.tracks.recs_mut()[x.slot].end[x.w] = ids[i];
        }
        conns_ops.push(Op::Conns { node: n, conns });
    }
    edges.into_iter().map(|(id, data)| Op::Edge { id, data: Some(data) }).chain(conns_ops).collect()
}

/// T-4977: piece `single`'s tracks doubled to match `target` (a loop piece's two tracks, already oriented along
/// `single`, from a line `aside` of its own), so the doubled stretch joins the loop slot-for-slot in `unjoin_near` (matching `planned`, `held`, `way`,
/// `only`, `set`); the old track stays where it lies and the new one is laid beside it (R3, `laid_beside`).
pub(crate) fn extend_tracks(single: &Tracks, target: &Tracks, aside: LineOff) -> Tracks {
    let r = single.recs()[0];
    let join = r.join;
    // T-6551: widening 1 -> 2 clears both end ids so `store_joins` replaces any 1-to-2 fan at either end.
    let end = [0; 2];
    let key = if r.key == 0 { 1 } else { 0 };
    let t = target.recs();
    // the old track carries on as the loop track nearest its rail, a tie as `loop_tracks` laid it (new one planned)
    let gap = |s: usize| ((target.slot_off_m(s) + aside).gap(single.slot_off_m(0)).abs() * 100.0).round();
    let old_slot = if gap(0) != gap(1) { usize::from(gap(1) < gap(0)) } else if t[1].planned && !t[0].planned { 0 } else { 1 };
    let (to, tn) = (t[old_slot], t[1 - old_slot]);
    let old = TrackRec { way: to.way, partner: Some(key), join, end, planned: to.planned, held: to.held, set: to.set, ..r };
    let new = TrackRec { key, way: tn.way, partner: Some(r.key), join, end: [0; 2], planned: tn.planned, held: tn.held, set: tn.set, off: None };
    let mut recs = vec![new, old];
    recs.rotate_left(1 - old_slot);
    single.laid_beside(recs)
}

impl TrackWorld {
    /// Split from the piece's far end so each split's chainage is still its own. Return the splits, the
    /// parts they leave that are made double (ids after the splits), and the node and edge ids handed out for them.
    pub(crate) fn loop_splits(&mut self, e: u32, wins: &[(f64, f64)]) -> (Vec<Op>, Vec<u32>, (Vec<u32>, Vec<u32>)) {
        let len = self.net.edge_len[e as usize];
        let mut cuts: Vec<f64> = wins.iter().flat_map(|&(a, b)| [a, b]).filter(|&s| s > 0.0 && s < len).collect();
        cuts.dedup();
        let mut bounds = vec![0.0];
        bounds.extend(&cuts);
        bounds.push(len);
        let inside: Vec<bool> = bounds.windows(2).map(|b| (b[0] + b[1]) / 2.0).map(|m| wins.iter().any(|&(a, b)| m > a && m < b)).collect();
        let (mut ops, mut fresh) = (vec![], (vec![], vec![]));
        let mut ids = vec![e; bounds.len() - 1];
        for (i, &s) in cuts.iter().enumerate().rev() {
            let node = self.net.pick_split_node(e, s, &mut fresh.0);
            let new_edge = self.net.alloc_edge();
            fresh.1.push(new_edge);
            ops.push(Op::Split { edge: e, s, node, new_edge });
            ids[i + 1] = new_edge;
        }
        let parts = ids.into_iter().zip(inside).filter(|x| x.1).map(|x| x.0).collect();
        (ops, parts, fresh)
    }

    /// The ops making each of `parts` (single track, as the splits left it) a loop's double (`loop_tracks`); `free` says
    /// of a part whether both tracks are as built as the piece (a save's loop, its stations built).
    pub(crate) fn loop_edges(&self, parts: &[u32], sides: &[bool], free: &dyn Fn(&Network, u32) -> bool) -> Vec<Op> {
        parts
            .iter()
            .zip(sides)
            .filter_map(|(&p, &side)| {
                let d = self.net.edge_data(p)?;
                let tracks = loop_tracks(&self.net, p, &d.tracks, d.built && !free(&self.net, p), side);
                Some(Op::Edge { id: p, data: Some(EdgeData { tracks, ..d }) })
            })
            .chain([Op::Laid(crate::track::ends::LaidEnds::of(parts))])
            .collect()
    }

    /// The ops laying `plans`' loops in one edit: the splits, then every part made double (`loop_edges`, `free` as there)
    /// with its ends' track end ids and node pairs (`loop_link_ops`, T-4932). Empty edges where they cannot be laid.
    /// Also the node and edge ids the splits take, for the caller to give back where the edit is not made.
    pub(crate) fn loop_edit(&mut self, plans: &[LoopPlan], free: &dyn Fn(&Network, u32) -> bool) -> (Vec<Op>, Vec<Op>, (Vec<u32>, Vec<u32>)) {
        let (mut splits, mut parts, mut fresh) = (vec![], vec![], (vec![], vec![]));
        let mut sides = vec![];
        for p in plans {
            let (s, q, f) = self.loop_splits(p.edge, &p.wins);
            sides.extend(q.iter().map(|_| p.side));
            splits.extend(s);
            parts.extend(q);
            fresh.0.extend(f.0);
            fresh.1.extend(f.1);
        }
        if parts.is_empty() {
            return (splits, vec![], fresh);
        }
        let Ok(inv) = self.apply_plan(Op::Batch(splits.clone()), false) else { return (splits, vec![], fresh) };
        let mut edges = self.loop_edges(&parts, &sides, free);
        let doubled = self.apply_plan(Op::Batch(edges.clone()), false).ok();
        if doubled.is_some() {
            let nodes: Vec<u32> = parts.iter().flat_map(|&p| [self.net.edge_a[p as usize], self.net.edge_b[p as usize]]).collect();
            let links = loop_link_ops(&self.net, &nodes, &parts);
            for op in links {
                let slot = match &op {
                    Op::Edge { id, .. } => edges.iter_mut().find(|o| matches!(o, Op::Edge { id: i, .. } if i == id)),
                    _ => None,
                };
                match slot {
                    Some(slot) => *slot = op,
                    None => edges.push(op),
                }
            }
        }
        self.take_back_plans(doubled.into_iter().chain([inv]));
        (splits, edges, fresh)
    }

    /// T-3971 (07-saves 9): every station saved on two-way single track with a platform each way, its passing loop only
    /// drawn (`wants_old_loop`), gets the loop as real track, free, before the service is worked out: all the pieces of a
    /// station in one edit (`loop_groups`, `loop_edit`). In a save a 0.4 build wrote the new tracks bend past the
    /// platforms as new track does (`EndsState::PushFree`), not by the ramps that save drew. How many pieces took loops.
    pub fn lay_old_loops(&mut self) -> usize {
        let stations: Vec<u32> = (0..self.net.node_count() as u32).filter(|&n| wants_old_loop(&self.net, n)).collect();
        if stations.is_empty() {
            return 0;
        }
        let plans = loop_plans(&self.net, &stations, wants_old_loop);
        let ends = self.net.ends_state;
        if self.net.legacy_04 {
            self.net.ends_state = EndsState::PushFree;
        }
        let mut laid = 0;
        for group in loop_groups(&self.net, plans, &stations) {
            // (a few seconds: not a counted step, which would show a converting stretch of its own)
            crate::progress::step("old passing loops");
            if self.lay_old_group(&group) {
                laid += group.len();
            }
        }
        self.net.ends_state = ends;
        laid
    }

    /// One of `lay_old_loops`' groups laid with an edit's follow-ups (`apply_rerouted`: the anchors onto both tracks, the
    /// lines onto the track running their way, their returns routed again). Put back as it was, and false, where it is
    /// refused or leaves a line that ran unable to.
    fn lay_old_group(&mut self, group: &[LoopPlan]) -> bool {
        // (every piece at the stations, not only those widened: a line on the double side can turn at one)
        let mut at: Vec<u32> = group.iter().flat_map(|p| loop_stations(&self.net, p.edge)).flat_map(|n| station_pieces(&self.net, n)).collect();
        at.sort_unstable();
        at.dedup();
        let mut ran: Vec<u32> = at.iter().flat_map(|&e| self.net.lines_on_edge(e).iter().copied()).collect();
        ran.sort_unstable();
        ran.dedup();
        ran.retain(|&l| self.net.line_ok(l) && self.net.check_line(l).is_ok());
        // a station not built yet on built track gets its second track in the blueprint, paid with the station
        let (splits, edges, fresh) = self.loop_edit(group, &|net, part| loop_stations(net, part).iter().all(|&n| net.station_built(n)));
        let mut undo = vec![];
        let mut ok = !edges.is_empty();
        for ops in [splits, edges] {
            if ok && !ops.is_empty() {
                match self.apply_rerouted(Op::Batch(ops), true) {
                    Ok((inv, _, _)) => undo.push(inv),
                    Err(_) => ok = false,
                }
            }
        }
        if ok && ran.iter().all(|&l| self.net.check_line(l).is_ok()) {
            return true;
        }
        for inv in undo.into_iter().rev() {
            let _ = self.apply_rerouted(inv, false);
        }
        fresh.0.iter().for_each(|&n| self.net.release_node(n));
        fresh.1.iter().for_each(|&e| self.net.release_edge(e));
        false
    }
}

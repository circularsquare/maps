//! Passing tracks use the station's Add a track once for all requested sides so opposite ways stay paired.
//! The button adds a platform per new track and sends stopping lines out when the tracks enter service.
//! Old saves need their original cuts and allocation order to preserve routes.

use super::addtrack::{best_windows, station_joint, station_run, LaidTracks, Sides, Windows};
use super::compile::{WAY_AB, WAY_BA};
use super::loops::snap_window;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use super::net::{line_runs_once, path_edge, stops_loop_kind, CycleInput, LineData, LoopKind, PathEntry, RouteCost, Touch, View, Issue, Network, PlatformAt, StationData, Where, FACE_LEFT, FACE_RIGHT};
use super::params::TrainType;
use super::runs::RunStop;
use super::tracks::Tracks;
use super::upgrades;
use super::world::{Op, TrackWorld};

impl Sides {
    /// For each way run on a piece whose tracks run `ways` (per slot, from its left looking a to b), whether its passing
    /// track goes on the left: the edge nearer the way's outermost track, a tie to the way's running side; with both ways, a
    /// to b picks and b to a takes the other side.
    pub(super) fn passing_sides(self, tracks: &Tracks) -> Vec<(u8, bool)> {
        let ways = tracks.run_ways(self.game);
        let n = ways.len();
        let pick = |w: u8| {
            let on: Vec<usize> = (0..n).filter(|&s| ways[s] & w != 0).collect();
            let (first, last) = (*on.first()?, *on.last()?);
            let (l, r) = (first, n - 1 - last);
            // a to b keeps right where trains keep right
            Some(if l != r { l < r } else { (w == WAY_AB) != self.near })
        };
        match (pick(WAY_AB), pick(WAY_BA)) {
            (Some(ab), Some(_)) => vec![(WAY_AB, ab), (WAY_BA, !ab)],
            (Some(ab), None) => vec![(WAY_AB, ab)],
            (None, Some(ba)) => vec![(WAY_BA, ba)],
            (None, None) => vec![],
        }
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

fn legacy_windows(net: &Network, n: u32, sides: Sides) -> Result<Windows, Issue> {
    let wins = if net.anchor_of(n).is_some() {
        best_windows(n, net.station_reach(n, sides)?, |r, clear| {
            let wins: Windows = net.anchor_stretch(n, net.platform_reach(n) + r, &|j| station_joint(sides, net, j, &net.ports_at(j)))
                .into_iter().map(|(e, w)| (e, vec![snap_window(net.edge_len[e as usize], w)])).collect();
            let blocked = wins.iter().any(|&(e, ref spans)| spans.iter().any(|&(a, b)| net.crowded(n, e, a, b, clear, 0.0)));
            (!blocked).then_some(wins)
        })?
    } else {
        // The old bit used each piece's own turnback run and never extended a node station past it.
        net.station_joint_pieces(n, sides)?.map(|e| {
            let span = super::loops::station_windows(net, e, station_run(sides, net, e), super::loops::RUN_OUT_M, &|m| m == n)[0];
            if net.crowded(n, e, span.0, span.1, 0.0, 0.0) { Err(Issue::PassingHere { node: n }) } else { Ok((e, vec![span])) }
        }).collect::<Result<_, _>>()?
    };
    Ok(net.trim_fans(wins))
}

impl Network {
    pub fn passing_quote(&self, n: u32) -> f64 {
        if passing_allowed(self, n).is_err() { return f64::NAN; }
        self.station_add_quote(n, self.station_sides(n), false)
    }

    /// Whether passing tracks are refused at station `n` only because a junction leaves them no room to join the line.
    pub(crate) fn passing_no_room(&self, n: u32) -> bool {
        passing_allowed(self, n).is_ok() && {
            let sides = self.station_sides(n);
            self.station_add_quote(n, sides, false).is_nan() && !self.station_add_quote(n, sides, true).is_nan()
        }
    }
}

type Picks = BTreeMap<u32, Vec<(u32, u8, u8)>>;

/// How often a line stops, per km of its way out, and whether it isn't of the High speed type.
type Pace = (f64, bool);

/// Line `l`'s pace on `path` with these stops and this type, its pieces as long as in `lens`.
fn pace(net: &Network, l: u32, stops: &[u32], path: &[PathEntry], train: TrainType, lens: &[f64]) -> Pace {
    (stops.len() as f64 * 1000.0 / net.line_run_over(l, 0, path, lens), train != TrainType::HighSpeed)
}

/// How a line uses a station: the side it comes in by, its platform, whether it ends there, and for a call its platform
/// list and whether it can move (`None`: runs through).
type Use = (u8, Option<u8>, bool, Option<(u16, bool)>);

/// What the sort goes by, as before an edit: the changed lines' paces, and at `stations`, where the lines still there use
/// them as they did, the lines that left. Only a new fastest line, or room made for it, asks for a sort there.
#[derive(Default)]
pub(crate) struct Before {
    stations: HashSet<u32>,
    paces: HashMap<u32, Pace>,
    left: HashMap<u32, Vec<(Use, Pace)>>,
}

fn uses_of(net: &Network, d: &LineData, here: &HashSet<u32>) -> HashMap<u32, Vec<Use>> {
    let mut out: HashMap<u32, Vec<_>> = HashMap::new();
    let can_move = movable_stops(net, &d.circuit);
    let ends: Vec<u32> = if stops_loop_kind(&d.stops, d.balloon()) == LoopKind::Circle { vec![] } else {
        d.circuit.runs().iter().flat_map(|r| r.first().into_iter().chain(r.last())).map(|s| s.node).collect()
    };
    for s in d.circuit.runs().iter().flatten().filter(|s| here.contains(&s.node)) {
        out.entry(s.node).or_default().push((s.side, s.place, ends.contains(&s.node), Some((s.lit, can_move(s)))));
    }
    let back = d.back.as_ref().map(|b| &b.path[..]);
    for (n, side, place) in net.passes(&d.path, back, d.circuit.runs(), line_runs_once(d), here) {
        out.entry(n).or_default().push((side, place, ends.contains(&n), None));
    }
    out.values_mut().for_each(|v| v.sort_unstable());
    out
}

fn movable_stops(net: &Network, circuit: &super::net::Circuit) -> impl Fn(&RunStop) -> bool {
    // A waypoint fixes the adjacent stop to its track even when the stop is automatic.
    let mut fixed = HashSet::new();
    for (r, hop, via) in circuit.all_vias() {
        for s in circuit.runs()[r].iter().skip(hop).take(2) {
            if let Some((e, slot, _)) = s.place.and_then(|p| net.place_track(s.node, s.side, p)) {
                if e == via.piece && net.edge_recs[e as usize].recs()[slot].key == via.key {
                    fixed.insert((s.node, s.side));
                }
            }
        }
    }
    move |s| s.pin == super::runs::Pin::Auto && s.lit == 0 && !fixed.contains(&(s.node, s.side))
}

/// A crossover can replace several pieces without taking the train a different way.
pub(crate) fn same_way(net: &Network, l: u32, old: &LineData, new: &LineData) -> bool {
    fn paths(d: &LineData) -> [&[PathEntry]; 2] {
        [&d.path, d.back.as_ref().map_or(&[], |b| &b.path)]
    }
    let (before, after) = (paths(old), paths(new));
    fn stations<'a>(net: &'a Network, path: &'a [PathEntry]) -> impl Iterator<Item = super::net::StationId> + 'a {
        path.first().map(|&p| net.path_nodes(p).0).into_iter()
            .chain(path.iter().map(|&p| net.path_nodes(p).1))
            .filter_map(|n| net.station_of(n))
    }
    before != after && (0..2).all(|r| {
        let (a, b) = (before[r], after[r]);
        a == b || stations(net, a).eq(stations(net, b)) && (net.line_run_m(l, r, a) - net.line_run_m(l, r, b)).abs() <= 100.0
    })
}

/// The real seconds past which a trip of line `l`, stored as `d`, is too far to be the `same_way`: twice its own. `same_way`
/// bounds lengths and not times, so the factor is a margin for more turns and slower approaches.
fn move_limit(net: &Network, l: u32, d: &LineData) -> f64 {
    let paths = [d.path.clone(), d.back.as_ref().map_or(vec![], |b| b.path.clone())];
    CycleInput::of(net, l, d, View::of_built(true))
        .and_then(|inp| net.cycle_rank(&inp.runs(), &paths))
        .map_or(f64::INFINITY, |cost| 2.0 * cost.search_limit())
}

/// Put line `l` on its cheapest trip of at most `limit` seconds as `d` names its stops. Whether there is one: a trip that
/// waits on something unbuilt may hide a slower one past the limit that goes before it, so it isn't taken.
fn route_within(net: &Network, l: u32, d: &mut LineData, limit: f64) -> bool {
    CycleInput::route_under(net, l, d, View::of_built(true), limit).0
        .filter(|cy| !RouteCost::may_hide(cy.past, limit))
        .is_some_and(|cy| CycleInput::put_on(net, d, cy.runs))
}

impl TrackWorld {
    pub(crate) fn passing_ops(&mut self, n: u32, free: bool) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        passing_allowed(&self.net, n)?;
        let sides = self.net.station_sides(n);
        let wins = if free { legacy_windows(&self.net, n, sides)? } else { self.net.station_segment(n, sides, false)? };
        let wins = wins.into_iter().map(|(e, spans)| (e, false, spans)).collect();
        self.station_add_ops(n, |t, _| sides.passing_sides(t), wins, None, free, |net, laid, _, ops| {
            Self::passing_platforms(net, n, laid, ops)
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

    /// Line `l`'s pace, if it is a rail line that runs.
    fn pace(&self, l: u32) -> Option<Pace> {
        let net = &self.net;
        let runs = net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l) && !net.line_broken.get(l as usize).copied().unwrap_or(false) && self.was_built(l);
        runs.then(|| pace(net, l, net.line_stops(l), net.line_path(l), net.line_type(l), &net.edge_len))
    }

    /// The stations with passing tracks that an edit unsorted: those it changed and those a line now uses in another way.
    /// Those that lines only left, or pass at another pace, go in `Before`. As before the edit: `was`, the lines it set;
    /// `ran`, whether a line ran; `lens`, the length of each piece. `pool`: other lines it may have changed.
    pub(crate) fn passing_stations_touched(&self, t: &Touch, inv: &Op, was: &HashMap<u32, Option<&LineData>>, pool: &[u32], ran: impl Fn(u32) -> bool, lens: &[f64]) -> (Vec<u32>, Before) {
        let mut before = Before::default();
        // The load step sorts once, after old Terminal platform lists have been filled.
        if self.load_lines.is_some() { return (vec![], before); }
        let net = &self.net;
        let mut pieces: HashSet<_> = t.built_edges.iter().copied().collect();
        let mut stations = vec![];
        let routed: HashSet<_> = t.route_lines.iter().chain(&t.backs).copied().collect();
        let removed = was.keys().copied().filter(|&l| !net.line_ok(l));
        let lines: HashSet<_> = routed.iter().chain(pool).copied().chain(removed).collect();
        fn platforms(d: &StationData) -> impl Iterator<Item = (u8, u16)> + '_ {
            d.at.iter().filter_map(|&PlatformAt::On { key, face, .. }| {
                (!super::net::face_blueprint(face)).then_some((key, super::net::with_face_plan(face, 0)))
            })
        }
        let mut todo = vec![inv];
        while let Some(op) = todo.pop() {
            match op {
                Op::Batch(v) => todo.extend(v),
                Op::Station { node, data } if t.built_nodes.binary_search(node).is_ok() => {
                    let Some(now) = net.station_data(*node).filter(|s| s.built) else { continue };
                    // Pieces drawn apart can have other track keys or run the other way, so a join renames platforms.
                    let same = data.clone().is_some_and(|mut old| {
                        for join in &t.joins {
                            old.at.all_mut().for_each(|p| { join.platform(p); });
                        }
                        old.built && old.one == now.one && platforms(&old).eq(platforms(&now))
                    });
                    if !same {
                        stations.push(*node);
                    }
                }
                Op::Node { id, .. } | Op::Conns { node: id, .. } if t.built_nodes.binary_search(id).is_ok() && net.node_ok(*id) => {
                    stations.push(*id);
                    pieces.extend(net.ports_at(*id).ends().iter().map(|c| c >> 1));
                }
                _ => {}
            }
        }
        let on = |pieces: HashSet<u32>| pieces.into_iter().filter(|&e| net.edge_ok(e))
            .flat_map(|e| net.stops_cut_on(e).into_iter().chain([net.edge_a[e as usize], net.edge_b[e as usize]]));
        let sorted = |n: &u32| net.node_ok(*n) && net.is_station(*n) && net.station_built(*n) && net.station_passing_state(*n) == 2;
        for l in lines {
            let current = net.line_data(l);
            // (a line that only stopped or started running has the same data)
            let old = was.get(&l).copied().flatten().or(current.as_ref()).filter(|_| ran(l));
            let (then, now) = (old.map(|d| pace(net, l, &d.stops, &d.path, d.pick, lens)), self.pace(l));
            before.paces.extend(then.map(|p| (l, p)));
            let new = now.and(current.as_ref());
            let same_run = old.is_some() && new.is_some() && !routed.contains(&l);
            if then == now && (same_run || now.is_none()) { continue; }
            let ways = [old, new].into_iter().flatten().flat_map(|d| d.path.iter().chain(d.back.iter().flat_map(|b| &b.path)));
            let here: HashSet<u32> = on(ways.copied().map(path_edge).collect()).filter(sorted).collect();
            if !same_run {
                let uses = |d: Option<&LineData>| d.map_or_else(HashMap::new, |d| uses_of(net, d, &here));
                let (mut used, uses) = (uses(old), uses(new));
                for &n in &here {
                    match (used.remove(&n), uses.get(&n), then) {
                        (Some(gone), None, Some(pace)) => {
                            before.left.entry(n).or_default().extend(gone.into_iter().map(|u| (u, pace)));
                            before.stations.insert(n);
                        }
                        (a, b, _) if a.as_ref() != b => stations.push(n),
                        _ => {}
                    }
                }
            }
            if new.is_some() && then != now { before.stations.extend(here); }
        }
        stations.extend(on(pieces));
        stations.sort_unstable();
        stations.dedup();
        stations.retain(sorted);
        for n in &stations { before.stations.remove(n); }
        (stations, before)
    }

    /// The moves that sort the lines at `stations`, and at those of `before` where the edit made another line the fastest
    /// or a line that left may have made room for it.
    pub(crate) fn outer_plat_ops(&self, stations: &[u32], before: &Before) -> Vec<Op> {
        let net = &self.net;
        let stations: Vec<u32> = stations.iter().chain(&before.stations).copied().filter(|&n| net.by_track(n)).collect::<BTreeSet<_>>().into_iter().collect();
        let platforms = |n: u32, side: u8| -> Option<(u8, Vec<u8>)> {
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
            let places: Vec<_> = net.piece_tracks(e)
                .filter(|&t| net.track(t).way & bit != 0 && net.passes_beside_track(e, t, dir, false))
                .filter_map(|t| {
                    let place = net.arrive_place(n, side, t)?;
                    let slot = recs.slot_of(net.track(t).key)? as i32;
                    let left = if dir == 0 { slot } else { cnt - 1 - slot };
                    let rank = if net.right_hand { cnt - 1 - left } else { left };
                    // outermost edge of the piece first (matching `sides`), tie-breaking to the running side
                    Some(((slot.min(cnt - 1 - slot), rank), place))
                })
                .collect();
            let outer = places.iter().min_by_key(|x| x.0)?.1;
            let slot = net.place_slot(n, outer);
            let mut inside: Vec<_> = places.into_iter().map(|x| x.1).filter(|&p| p != outer).collect();
            inside.sort_by_key(|&p| net.place_slot(n, p).abs_diff(slot));
            Some((outer, inside))
        };
        let mut paces = HashMap::new();
        let mut at = rail_lines_at(net, &stations);
        for (_, lines) in &mut at {
            lines.retain(|&l| paces.entry(l).or_insert_with(|| self.pace(l)).is_some());
        }
        let through = net.through_places(&at);
        let mut outward = Picks::new();
        let mut ways = vec![];
        for (n, lines) in at {
            for side in 0..2 {
                let Some((outer, inside)) = platforms(n, side) else { continue };
                // An entry per call: a line turning here partway stops twice from the same side.
                let stopping = lines.iter().flat_map(|&l| {
                    let calls = net.line_runs(l).iter().flatten().filter(move |s| s.node == n && s.side == side);
                    calls.map(move |s| (l, Some(s), s.place))
                });
                let passing = through.get(&n).into_iter().flatten().filter(|x| x.1 == side).map(|x| (x.0, None, x.2));
                let users: Vec<_> = stopping.chain(passing).collect();
                let class = |l, stops| (net.ends_at(l, n), stops);
                let Some(best) = users.iter().map(|&(l, s, _)| class(l, s.is_some())).min() else { continue };
                if best.0 { continue; }
                // Which lines are the fastest, among them and the ones that left (`gone`).
                let fastest = |pace: &dyn Fn(u32) -> Pace, gone: &[((bool, bool), Pace)]| {
                    let all: Vec<_> = users.iter().map(|&(l, s, _)| (class(l, s.is_some()), pace(l))).chain(gone.iter().copied()).collect();
                    let best = all.iter().map(|x| x.0).min().unwrap();
                    let fewest = all.iter().filter(|x| x.0 == best).map(|x| x.1.0).fold(f64::INFINITY, f64::min);
                    let rank = |(class, pace): ((bool, bool), Pace)| (class, pace.0 > 1.1 * fewest, pace.1);
                    let first = all.iter().copied().map(rank).min().unwrap();
                    lines.iter().map(|&l| (l, [false, true].map(|stops| rank((class(l, stops), pace(l))) == first))).collect::<HashMap<_, _>>()
                };
                let now = |l: u32| paces[&l].unwrap();
                let is_fast = fastest(&now, &[]);
                let alone = users.iter().all(|u| u.0 == users[0].0);
                let (fast, slow): (Vec<_>, Vec<_>) = users.iter().copied().partition(|&(l, s, _)| !alone && is_fast[&l][s.is_some() as usize]);
                if slow.is_empty() { continue; }
                let waits = fast.iter().any(|u| u.2 == Some(outer));
                if before.stations.contains(&n) {
                    let left = before.left.get(&n).map_or(&[][..], |v| v);
                    let gone: Vec<_> = left.iter().filter(|(u, _)| u.0 == side).map(|(u, pace)| ((u.2, u.3.is_some()), *pace)).collect();
                    let then = |l: u32| before.paces.get(&l).copied().unwrap_or_else(|| now(l));
                    if (left.is_empty() || !waits) && is_fast == fastest(&then, &gone) { continue; }
                }
                let free = fast.iter().all(|&(l, s, place)| {
                    place != Some(outer) || !inside.is_empty() && s.is_some_and(movable_stops(net, net.circuit(l)))
                });
                if free {
                    for (l, ..) in slow.into_iter().filter(|u| u.1.is_some() && u.2 != Some(outer)) {
                        outward.entry(l).or_default().push((n, side, outer));
                    }
                }
                let fast: Vec<u32> = fast.into_iter().filter(|u| u.1.is_some()).map(|u| u.0).collect();
                // Either way's stops count: a Terminal's list can take a platform of the other way.
                let slow: Vec<u32> = lines.iter().copied().filter(|&l| !is_fast[&l][1]).collect();
                ways.push((n, side, outer, inside, waits, fast, slow));
            }
        }
        // A line may need the inner track here and the outer one at the next station.
        let mut moved = BTreeMap::new();
        self.move_stops(&outward, &mut moved);
        fn calls<'a>(net: &'a Network, moved: &'a BTreeMap<u32, LineData>, l: u32, n: u32) -> impl Iterator<Item = &'a RunStop> {
            moved.get(&l).map_or(net.line_runs(l), |d| d.circuit.runs()).iter().flatten().filter(move |s| s.node == n)
        }
        // Whether a slower line can leave the inner tracks shows only once it has been tried. The fastest takes the nearest
        // one free of them, else the outer one.
        let mut apart = Picks::new();
        for (n, side, outer, inside, _, fast, slow) in &ways {
            let uses = |s: &RunStop, p: u8| s.place == Some(p) || s.lights(p);
            let taken = |p: u8| slow.iter().any(|&l| calls(net, &moved, l, *n).any(|s| uses(s, p) && !uses(s, *outer)));
            let to = inside.iter().copied().find(|&p| !taken(p)).unwrap_or(*outer);
            for &l in fast {
                if calls(net, &moved, l, *n).any(|s| s.side == *side && s.place.is_some_and(|p| p != to && (p == *outer || taken(p)))) {
                    apart.entry(l).or_default().push((*n, *side, to));
                }
            }
        }
        self.move_stops(&apart, &mut moved);
        // Slower lines that made room for a fastest line that then stayed out go back in.
        let unused: HashSet<(u32, u8)> = ways.iter().filter(|(n, side, outer, _, waits, fast, _)| {
            *waits && fast.iter().all(|&l| calls(net, &moved, l, *n).all(|s| s.side != *side || s.place == Some(*outer)))
        }).map(|w| (w.0, w.1)).collect();
        outward.retain(|l, picks| {
            let all = picks.len();
            picks.retain(|t| !unused.contains(&(t.0, t.1)));
            picks.len() < all && moved.remove(l).is_some()
        });
        for (l, picks) in &mut outward {
            picks.extend(apart.remove(l).unwrap_or_default());
        }
        self.move_stops(&outward, &mut moved);
        moved.into_iter().map(|(id, d)| Op::Line { id, data: Some(d) }).collect()
    }

    fn move_stops(&self, picks: &Picks, moved: &mut BTreeMap<u32, LineData>) {
        let net = &self.net;
        for (&l, targets) in picks {
            let Some(before) = net.line_data(l) else { continue };
            let old = moved.get(&l).unwrap_or(&before);
            let can_move = movable_stops(net, &old.circuit);
            let mut aimed = old.clone();
            let mut stops = vec![];
            aimed.circuit.each_stop(|s| {
                let target = targets.iter().find(|t| (t.0, t.1) == (s.node, s.side))
                    .filter(|_| can_move(s))
                    .map(|t| t.2);
                stops.push((*s, target));
                if let Some(p) = target { s.put(s.node, s.side, Some(p)); }
            });
            if stops.iter().all(|(_, target)| target.is_none()) { continue; }
            let limit = move_limit(net, l, &before);
            // Auto preferences alone can lose to a faster route. Only relax them if the whole set fails.
            for hold in [true, false] {
                let mut d = aimed.clone();
                if hold {
                    d.circuit.each_stop(|s| if s.place.is_some() {
                        // A pinned Terminal list still lets the search choose either platform.
                        s.lit = 0;
                        s.hold();
                    });
                }
                d.sync_stops(net);
                if !route_within(net, l, &mut d, limit) || !same_way(net, l, &before, &d) { continue; }
                let mut original = stops.iter();
                let (mut valid, mut landed) = (true, false);
                d.circuit.each_stop(|s| {
                    let Some(&(was, target)) = original.next() else { valid = false; return };
                    (s.pin, s.lit) = (was.pin, was.lit);
                    let matches = (s.node, s.side, s.place) == (was.node, was.side, target.or(was.place));
                    valid &= matches || !hold && target.is_some();
                    landed |= matches && target.is_some();
                });
                if valid && landed && original.next().is_none() {
                    moved.insert(l, d);
                    break;
                }
            }
        }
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
            let _ = w.apply_and_derive_raw(inv, true);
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
            let at = rail_lines_at(&self.net, &[n]);
            let Ok((o, fresh)) = self.passing_ops(n, true) else { continue };
            match self.apply_plan(Op::Batch(o.clone()), true) {
                Ok(inv) => {
                    invs.push(inv);
                    ops.push(Op::Batch(o));
                    took.extend(at);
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
        match self.apply_rerouted(Op::Batch(ops)) {
            Ok(_) if ran.iter().all(|&l| self.net.check_line(l).is_ok()) => return true,
            Ok((inv, _, _)) => {
                let _ = self.apply_and_derive_raw(inv, true);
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

/// Each of `stations`, in order, with the rail lines that run on the pieces it stands on, on their way out or back.
/// The index of lines on a piece leaves out returns, and finding those reads every line's: ask for all stations at once.
pub(super) fn rail_lines_at(net: &Network, stations: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut at = vec![];
    let mut on: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for &n in stations {
        let mut lines = vec![];
        for e in pieces_at(net, n).into_iter().filter(|&e| net.edge_ok(e)) {
            on.entry(e).or_default().push(at.len());
            lines.extend_from_slice(net.lines_on_edge(e));
        }
        at.push((n, lines));
    }
    let pieces: Vec<u32> = on.keys().copied().collect();
    for l in net.back_over(&pieces) {
        for &p in net.line_back[l as usize].iter().flat_map(|back| &back.path) {
            for &i in on.get(&path_edge(p)).into_iter().flatten() { at[i].1.push(l); }
        }
    }
    for (_, lines) in &mut at {
        lines.retain(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l));
        lines.sort_unstable();
        lines.dedup();
    }
    at
}

#[cfg(test)]
pub(super) fn passing_platform_over_a_slower_approach() {
    use crate::track::wasm::test_util::{api_rich, at_node, ends, scenes, set_ways_here};
    for (bow, near, in_reach) in [(160.0, true, true), (500.0, false, true), (40000.0, false, false)] {
        let mut a = api_rich();
        a.set_quad_by_direction(true);
        let chain = scenes::chain_with_tracks(a, [2, 4, 4, 2], None);
        let mut a = chain.a;
        let [west, east] = chain.stations;
        let [_, x, m, _, _] = chain.nodes;
        // Only the bowed single feeds the outer eastbound platform.
        set_ways_here(&mut a, &[(chain.xm, 3, WAY_BA)]);
        let approach = ends(at_node(&a, x), at_node(&a, m));
        a.set_route_join(&[2000.0, -2.0, 4000.0, -6.0]);
        assert_eq!(a.add_route(&approach, &[3000.0, -bow, 0.0, 0.0], 1, false), 0, "{}", a.issue_text());
        let single = scenes::piece_near(&a, 3000.0, -bow);
        assert_eq!(a.add_station_as(3, chain.my, 5000.0, 0.0, 120, "B".into(),
            scenes::TEMPLATE_ISLAND, 4, 5000.0, 0.0), 0, "{}", a.issue_text());
        let b = scenes::station_named(&a, "B");
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[west, b, east], 4, 2, 0, 0, 0, "Local".into()), 0, "{}", a.issue_text());
        assert_eq!(a.construct_all(), 0, "{}", a.issue_text());
        let mut initial = a.w.net.line_data(l).unwrap();
        for (run, slot) in [(0, 2), (1, 1)] {
            initial.circuit.change_stop(run, 1, |s| {
                let inner = a.w.net.side_places(b, s.side).into_iter().find(|&p| a.w.net.place_slot(b, p) == slot).unwrap();
                s.put(b, s.side, Some(inner));
                s.hold();
            });
        }
        assert!(CycleInput::on_track(&a.w.net, l, &mut initial, View::of_built(true)));
        initial.circuit.each_stop(|s| if s.node == b { s.pin = super::runs::Pin::Auto });
        a.w.net.set_line(l, Some(initial)).unwrap();
        let net = &a.w.net;
        let old = net.line_data(l).unwrap();
        let stop = old.circuit.runs()[0][1];
        assert_eq!(net.place_slot(b, stop.place.unwrap()), 2);
        let outer = net.side_places(b, stop.side).into_iter().find(|&p| net.place_slot(b, p) == 3).unwrap();
        let mut picked = old.clone();
        picked.circuit.change_stop(0, 1, |s| {
            s.put(b, stop.side, Some(outer));
            s.hold();
        });
        // A trip over the limit is not looked for.
        let search = |limit: f64| {
            let mut d = picked.clone();
            Network::take_search_counts();
            let found = route_within(net, l, &mut d, limit);
            (found.then_some(d), Network::take_search_counts().0)
        };
        let (under, all) = (search(move_limit(net, l, &old)), search(f64::INFINITY));
        assert!(CycleInput::on_track(net, l, &mut picked, View::of_built(true)));
        assert_eq!(all.0.as_ref(), Some(&picked));
        assert_eq!(under.0.as_ref(), all.0.as_ref().filter(|_| in_reach));
        assert!(in_reach || under.1 < all.1, "{} states under the limit, {} without", under.1, all.1);
        assert!(picked.path.iter().any(|&p| path_edge(p) == single));
        let seconds = |d: &LineData| d.path.iter().map(|&p| net.entry_time(p)).sum::<f64>();
        assert!(seconds(&picked) > seconds(&old));
        let extra = net.line_run_m(l, 0, &picked.path) - net.line_run_m(l, 0, &old.path);
        assert!(extra > 0.0 && (extra <= 100.0) == near, "{extra}");
        let mut moved = BTreeMap::new();
        a.w.move_stops(&Picks::from([(l, vec![(b, stop.side, outer)])]), &mut moved);
        assert_eq!(moved.contains_key(&l), near);
        if near {
            assert_eq!(moved[&l].circuit.runs()[0][1].place, Some(outer));
            // The return cannot use the eastbound outer track. The retry can still move the outward stop in.
            let back = old.circuit.runs()[1][1];
            assert!(!net.side_places(b, back.side).contains(&outer));
            a.w.net.set_line(l, moved.remove(&l)).unwrap();
            let aims = vec![(b, stop.side, stop.place.unwrap()), (b, back.side, outer)];
            a.w.move_stops(&Picks::from([(l, aims)]), &mut moved);
            assert_eq!(moved[&l].circuit, old.circuit);
        }
    }
}

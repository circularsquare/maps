//! One-way single track (T-3094): the flag on an edge, and the lines it sends another way.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{path_edge, PathEntry, PlatformAt, PlatformsAt, StationData};
use crate::track::platgoal::StopsAt;

#[wasm_bindgen]
impl TrackApi {
    /// An edge's one-way flag as the player set it: 0 not set, 1 a to b only, 2 b to a only, 3 both
    /// ways (T-3137).
    pub fn edge_oneway(&self, edge: u32) -> u8 {
        let n = &self.w.net;
        if n.edge_ok(edge) { n.oneway_of(edge) } else { 0 }
    }

    /// T-3137: the way an edge runs, set or taken by itself (`Network::edge_way`): 0 both ways, 1 a
    /// to b, 2 b to a.
    pub fn edge_way(&self, edge: u32) -> u8 {
        let n = &self.w.net;
        if n.edge_ok(edge) { n.edge_way(edge) } else { 0 }
    }

    /// T-3137 C4: the way an edge's run takes by itself, whatever the player stored: 0 both ways, 1 a
    /// to b, 2 b to a.
    pub fn edge_infer(&self, edge: u32) -> u8 {
        let n = &self.w.net;
        if n.edge_ok(edge) { n.edge_infer[edge as usize] } else { 0 }
    }

    /// The edges that run one way (`edge_way`), as pairs: edge, way.
    pub fn oneway_edges(&self) -> Vec<u32> {
        let n = &self.w.net;
        (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e) && n.edge_way(e) != 0).flat_map(|e| [e, n.edge_way(e) as u32]).collect()
    }

    /// T-3137 / T-5172: single track's joins that count (`Network::join_away`, or `Join::Link` meeting 2+ tracks),
    /// as pairs: edge, its end a's code plus 4 x its end b's (1 left, 2 right, 3 linked).
    pub fn join_edges(&self) -> Vec<u32> {
        let n = &self.w.net;
        let counted = |e: u32, which: u32| {
            let c = e << 1 | which;
            if n.side_join_applies(c) {
                n.end_join(c).code() as u32
            } else if n.end_join(c) == Join::Link && n.join_applies(c) {
                3
            } else {
                0
            }
        };
        (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e) && n.edge_tracks[e as usize] == 1).map(|e| (e, counted(e, 0) | counted(e, 1) << 2)).filter(|x| x.1 != 0).flat_map(|(e, j)| [e, j]).collect()
    }

    /// Set single track to run one way (`dir` 1 a to b, 2 b to a), both ways (3), or the way its run
    /// takes by itself (0). Free and one undoable edit: the lines that ran the other way through it
    /// take another way through the same stops in the same edit, and it is refused (`OneWayNoWay`)
    /// when one has none.
    pub fn set_edge_oneway(&mut self, edge: u32, dir: u8) -> u32 {
        self.set_edges_oneway(&[edge], &[dir])
    }

    /// `set_edge_oneway` for several pieces at once (`dirs[k]` for `edges[k]`), still one undoable edit.
    pub fn set_edges_oneway(&mut self, edges: &[u32], dirs: &[u8]) -> u32 {
        let set: Vec<(u32, u8, u8)> = edges.iter().zip(dirs).map(|(&e, &d)| (e, 0, d)).collect();
        let plan = self.oneway_plan(&set, false);
        self.run_way_plan(plan)
    }

    /// T-4038: track `slots[k]` (from the left looking a to b) of piece `edges[k]` set to run `ways[k]` (1 a to b, 2 b
    /// to a, 3 both, 0 its default: single track's automatic way, a bundle's by the running side), the way spread
    /// along that track to the nearest branch points as single track's is (`spread_ways`). One undoable edit; lines
    /// are moved or the edit refused as `set_edges_oneway`'s are; a station where pieces of two track counts meet that
    /// would have two tracks running one way moves onto the piece with more tracks (T-4877). Free, as any way (T-4520): the per-track price (`cost::tracks_share`) puts a
    /// same-way pair above an A B pair, which is set when track is laid, never charged for a way set on built track.
    pub fn set_tracks_way(&mut self, edges: &[u32], slots: &[u8], ways: &[u8]) -> u32 {
        let set = zip3(edges, slots, ways);
        let plan = self.oneway_plan(&set, true);
        self.run_way_plan(plan)
    }

    /// T-4038: `oneway_effects_many` for `set_tracks_way`.
    pub fn track_way_effects(&mut self, edges: &[u32], slots: &[u8], ways: &[u8]) -> Vec<f64> {
        let set = zip3(edges, slots, ways);
        let plan = self.oneway_plan(&set, true);
        self.release_way_plan(&plan);
        effect_rows(plan)
    }

    /// T-4038: `oneway_reach` for `set_tracks_way`: the pieces the tracks `slots[k]` of `edges[k]` spread to.
    pub fn track_way_reach(&self, edges: &[u32], slots: &[u8]) -> Vec<u32> {
        let set: Vec<(u32, u8, u8)> = edges.iter().zip(slots).map(|(&e, &s)| (e, s, 0)).collect();
        let mut v: Vec<u32> = spread_ways(&self.w.net, &set, true).map(|v| v.into_iter().map(|x| x.0).collect()).unwrap_or_default();
        v.dedup();
        v
    }

    /// T-3956: remove one track of double track piece `edge`, the one running `dir` (0 a to b, 1 b to a; of two, the
    /// first from the left): `delete_tracks` for one piece.
    pub fn delete_track(&mut self, edge: u32, dir: u8) -> u32 {
        let want = if dir == 0 { WAY_AB } else { WAY_BA };
        let slot = if self.w.net.edge_ok(edge) { self.w.net.slot_ways(edge).iter().position(|&w| w == want) } else { None };
        self.delete_tracks(&[edge], &[slot.map_or(u8::MAX, |s| s as u8)])
    }

    /// T-3957: the track in slot `slots[k]` of each double track piece `edges[k]` removed, in one undoable edit: each
    /// piece is single track after, running its other track's way. The lines on a removed track take another way
    /// through their stops, and it is refused (`OneWayNoWay`) when one has none. Constructed track gives nothing back,
    /// as any removal. T-4038: by slot, since two tracks of a piece may run one way.
    pub fn delete_tracks(&mut self, edges: &[u32], slots: &[u8]) -> u32 {
        self.delete_track_parts(edges, slots, &[])
    }

    /// T-5123, T-5164: `delete_tracks` with parts of pieces picked between stations (`parts[k]` the part of `edges[k]`,
    /// `u32::MAX` or none the whole piece), using the unified per-track removal planner (`plan_removal`).
    pub fn delete_track_parts(&mut self, edges: &[u32], slots: &[u8], parts: &[u32]) -> u32 {
        self.delete_station_track(edges, slots, parts, u32::MAX)
    }

    /// T-5123, T-5164: the track `delete_track_parts` would remove, for the delete tool's ghost: flat (piece, from, to)
    /// triples in metres along each piece; empty when refused (`issue_kinds` says why).
    pub fn track_removal_spans(&mut self, edges: &[u32], slots: &[u8], parts: &[u32]) -> Vec<f64> {
        self.station_track_removal_spans(edges, slots, parts, u32::MAX)
    }

    /// T-5430: `delete_track_parts` clicked at station `at` (whose platform stretch the pointer is on; `u32::MAX` none):
    /// the tracks go through that station too (`through_station`).
    pub fn delete_station_track(&mut self, edges: &[u32], slots: &[u8], parts: &[u32], at: u32) -> u32 {
        match self.track_plan(edges, slots, parts, at) {
            Ok((pre, plan)) => {
                let r = self.run(Op::Batch([pre, plan.ops].concat()));
                if r != 0 {
                    self.release(&plan.fresh.0, &plan.fresh.1);
                }
                r
            }
            Err(i) => self.refuse(i),
        }
    }

    /// T-5430: the track `delete_station_track` would remove, as `track_removal_spans`.
    pub fn station_track_removal_spans(&mut self, edges: &[u32], slots: &[u8], parts: &[u32], at: u32) -> Vec<f64> {
        self.issues.clear();
        match self.track_plan(edges, slots, parts, at) {
            Ok((_, plan)) => {
                self.release(&plan.fresh.0, &plan.fresh.1);
                plan.spans
            }
            Err(i) => {
                self.refuse(i);
                vec![]
            }
        }
    }

    /// T-5430: what `delete_station_track` would do to lines, as `track_removal_lines`: that on the tracks it goes
    /// through `at` on (`through_station`), with its platform edit sketched, and a line its platform edit alone breaks.
    pub fn station_track_removal_lines(&mut self, edges: &[u32], slots: &[u8], parts: &[u32], at: u32) -> Vec<f64> {
        let Ok(mut targets) = self.track_remove_targets(edges, slots, parts) else { return vec![] };
        let pre = self.through_station(&mut targets, at);
        let (mut es, mut ss, mut ps) = (vec![], vec![], vec![]);
        for t in &targets {
            for &s in &t.slots {
                for p in t.parts.clone().unwrap_or_else(|| vec![super::rebuild::WHOLE]) {
                    es.push(t.edge);
                    ss.push(s);
                    ps.push(p);
                }
            }
        }
        if pre.is_empty() {
            return self.track_removal_lines(&es, &ss, &ps);
        }
        let was: Vec<bool> = self.w.net.line_broken.clone();
        let Ok(inv) = self.w.sketch(Op::Batch(pre), false) else { return vec![] };
        let mut out = self.track_removal_lines(&es, &ss, &ps);
        let net = &self.w.net;
        for l in (0..net.line_count() as u32).filter(|&l| net.line_ok(l) && net.line_broken[l as usize] && !was.get(l as usize).copied().unwrap_or(false)) {
            match out.chunks_mut(4).find(|c| c[0] == l as f64) {
                Some(c) => c[2] = 1.0,
                None => out.extend([l as f64, 0.0, 1.0, 0.0]),
            }
        }
        self.w.unsketch(inv);
        out
    }
}

impl TrackApi {
    /// The ops run before the plan (`through_station`'s), and the plan made with them sketched.
    fn track_plan(&mut self, edges: &[u32], slots: &[u8], parts: &[u32], at: u32) -> Result<(Vec<Op>, super::links::RemovalPlan), Issue> {
        let mut targets = self.track_remove_targets(edges, slots, parts)?;
        let pre = self.through_station(&mut targets, at);
        if pre.is_empty() {
            return Ok((pre, self.plan_removal(&targets, &[], false, false)?));
        }
        let inv = self.w.sketch(Op::Batch(pre.clone()), false).map_err(|mut v| v.swap_remove(0))?;
        let plan = self.plan_removal(&targets, &[], false, false);
        self.w.unsketch(inv);
        Ok((pre, plan?))
    }

    /// T-5430: a track removed at station `at` goes through it, as any track without a platform there does
    /// (`plan_removal`): its platform there goes with it while the station keeps another (the last stays, so the click
    /// is the station's, T-5232); a removal stopping at an anchor station runs on past it on that track; and at a
    /// by-track node station between two pieces the same track on the other piece goes too, since the station has as
    /// many tracks on both (`validate.rs`). Returns the station edit dropping those platforms, if any.
    fn through_station(&self, targets: &mut Vec<super::links::RemoveTarget>, at: u32) -> Vec<Op> {
        let net = &self.w.net;
        let Some(old) = net.station_data(at).filter(|d| d.berth.is_none() && d.road.is_none()) else { return vec![] };
        let anchor = net.anchor_of(at).map(|x| x.0);
        let key = |e: u32, s: u8| net.edge_recs[e as usize].recs()[s as usize].key;
        // where track `s` of piece `e` is at the station, as its platforms name tracks (None: it does not reach it)
        let place = |e: u32, s: u8| -> Option<PlatformAt> {
            if anchor == Some(e) {
                return old.at.iter().copied().find(|q| matches!(q, PlatformAt::On { piece, key: k, .. } if *piece == e && *k == key(e, s)));
            }
            net.piece_tracks(e).find(|&x| net.track(x).key == key(e, s)).and_then(|x| net.axis_slot(at, x)).map(PlatformAt::Slot)
        };
        let mut left = old.at.clone();
        for t in targets.iter() {
            for q in t.slots.iter().filter_map(|&s| place(t.edge, s)) {
                left.retain(|x| *x != q);
            }
        }
        let drop = left.len() < old.at.len() && !left.is_empty();
        if !drop {
            left = old.at.clone();
        }
        // a track keeping its platform keeps its stretch here (`plan_removal`), so nothing runs through for it
        let mut peers: Vec<(u32, u8)> = vec![];
        for t in targets.iter_mut() {
            let e = t.edge;
            if !t.slots.iter().all(|&s| place(e, s).map_or(true, |q| !left.contains(&q))) {
                continue;
            }
            if anchor == Some(e) {
                let i = net.anchors_by_record(e).iter().position(|x| x.0 == at).unwrap_or(0) as u32;
                if let Some(ks) = t.parts.as_mut().filter(|ks| ks.iter().any(|&k| k == i || k == i + 1)) {
                    ks.extend([i, i + 1]);
                    ks.sort_unstable();
                    ks.dedup();
                }
                continue;
            }
            let p = &net.node_ports[at as usize];
            if !net.by_track(at) || p.n != 2 || (p.end[0] >> 1 != e && p.end[1] >> 1 != e) {
                continue;
            }
            let o = if p.end[0] >> 1 == e { p.end[1] >> 1 } else { p.end[0] >> 1 };
            if o == e || net.edge_recs[o as usize].n() < 2 {
                continue;
            }
            for &s in &t.slots {
                let Some(PlatformAt::Slot(axis)) = place(e, s) else { continue };
                let theirs = net.piece_tracks(o).find(|&x| net.axis_slot(at, x) == Some(axis));
                if let Some(so) = theirs.and_then(|x| net.edge_recs[o as usize].slot_of(net.track(x).key)) {
                    peers.push((o, so));
                }
            }
        }
        for (o, s) in peers {
            match targets.iter_mut().find(|t| t.edge == o) {
                Some(t) if !t.slots.contains(&s) => {
                    t.slots.push(s);
                    t.slots.sort_unstable();
                }
                Some(_) => {}
                None => targets.push(super::links::RemoveTarget { edge: o, slots: vec![s], parts: None }),
            }
        }
        if !drop {
            return vec![];
        }
        vec![Op::Station { node: at, data: Some(StationData { at: left, one: 0, ..old }) }]
    }
}

#[wasm_bindgen]
impl TrackApi {

    /// What `set_edge_oneway` would do to lines, as pairs: line, 1 if it can take another way and 0 if it
    /// has none. Empty when no line runs against it, or the edit is refused for another reason.
    pub fn oneway_effects(&mut self, edge: u32, dir: u8) -> Vec<f64> {
        self.oneway_effects_many(&[edge], &[dir])
    }

    /// T-3957: the pieces `set_edges_oneway` on `edges` sets, each spread to the nearest branch points (for the
    /// notice of how far it went). Empty when it is refused.
    pub fn oneway_reach(&self, edges: &[u32]) -> Vec<u32> {
        let set: Vec<(u32, u8, u8)> = edges.iter().map(|&e| (e, 0, 0)).collect();
        spread_ways(&self.w.net, &set, false).map(|v| v.into_iter().map(|x| x.0).collect()).unwrap_or_default()
    }

    /// T-3957: the track in slot `slot` of piece `edge` (from the left looking a to b) traced out to the nearest
    /// branch points both ways (`Network::track_trace`), as triples: piece, slot, 1 if walked a to b as `edge` is.
    pub fn trace_track(&self, edge: u32, slot: u8) -> Vec<u32> {
        self.w.net.track_trace(edge, slot).into_iter().flat_map(|(p, s, f)| [p, s as u32, f as u32]).collect()
    }

    /// `oneway_effects` for `set_edges_oneway`: each line once, however many of the pieces it uses.
    pub fn oneway_effects_many(&mut self, edges: &[u32], dirs: &[u8]) -> Vec<f64> {
        let set: Vec<(u32, u8, u8)> = edges.iter().zip(dirs).map(|(&e, &d)| (e, 0, d)).collect();
        let plan = self.oneway_plan(&set, false);
        self.release_way_plan(&plan);
        effect_rows(plan)
    }
}

/// T-4765, T-4770: each node station of `nodes` whose platforms name their tracks by slot laid by its node's axis
/// instead, as a station on single track is (both its platforms on the one track, a passing place), for an edit that
/// takes a piece there from two tracks to one: the slots it named are not all there after. Into `ops`' own op for the
/// station where it has one.
pub(super) fn axis_relay_ops(net: &crate::track::net::Network, mut nodes: Vec<u32>, ops: &mut Vec<Op>) {
    nodes.sort_unstable();
    nodes.dedup();
    for m in nodes.into_iter().filter(|&m| net.by_track(m) && net.anchor_of(m).is_none()) {
        let mine = ops.iter_mut().find_map(|o| match o {
            Op::Station { node, data: Some(s) } if *node == m => Some(s),
            _ => None,
        });
        match mine {
            Some(s) => s.at = PlatformsAt::default(),
            None => {
                if let Some(sd) = net.station_data(m) {
                    ops.push(Op::Station { node: m, data: Some(StationData { at: PlatformsAt::default(), ..sd }) });
                }
            }
        }
    }
}

fn zip3(edges: &[u32], slots: &[u8], ways: &[u8]) -> Vec<(u32, u8, u8)> {
    edges.iter().zip(slots).zip(ways).map(|((&e, &s), &w)| (e, s, w)).collect()
}

/// A way change's edit, the lines it moves with each one's new path (None: it has none), and (T-4772) per line whose
/// trains it moves to another platform or station for a stop, the line and that stop (`way_lines`).
pub(super) type WayPlan = (Op, Vec<(u32, Option<Vec<PathEntry>>)>, Vec<(u32, u32)>);

/// A way plan's lines as `oneway_effects` gives them, three numbers each: line, kind (0 it has no way, 1 it takes
/// another, 2 it stops at another platform or station for the stop that follows), stop (0 for kinds 0 and 1).
pub(super) fn effect_rows(plan: Result<WayPlan, Issue>) -> Vec<f64> {
    match plan {
        Ok((_, rows, moves)) => rows.iter().flat_map(|r| [r.0 as f64, r.1.is_some() as u8 as f64, 0.0]).chain(moves.iter().flat_map(|m| [m.0 as f64, 2.0, m.1 as f64])).collect(),
        Err(_) => vec![],
    }
}

impl TrackApi {
    /// T-4949, T-4914: the pairs a way change needs at the junctions it reaches.
    /// - Bundles (T-4949): each track of `ops`' pieces whose way changes is paired at each of its ends with every end
    ///   across that `Auto` connects there (ways aside, as `convert_node` pairs).
    /// - Singles (T-4914): where One way moves a single track's join to the other track of a 2+ track piece across a
    ///   converted node, move that end's pair to the partner/matching-way track on that piece too.
    pub(super) fn way_conns(&self, ops: &[Op]) -> Vec<Op> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let mut changed: Vec<(u32, u32)> = vec![];
        let mut moved_singles: Vec<(u32, u32, usize, u32, bool, bool)> = vec![];
        for op in ops {
            let Op::Edge { id, data: Some(d) } = op else { continue };
            if !net.edge_ok(*id) || d.tracks.n() != net.edge_recs[*id as usize].n() {
                continue;
            }
            if d.tracks.n() == 1 {
                let rec = d.tracks.recs()[0];
                if matches!(rec.way, 1 | 2) {
                    for w in 0..2usize {
                        if rec.end[w] != 0 && rec.join[w] != Join::Loose && net.join_applies(*id << 1 | w as u32) {
                            let node = net.end_node(*id, w as u32);
                            let away = (rec.way == 1) == (w == 0);
                            moved_singles.push((node, *id, w, rec.end[w], away, rec.join[w] == Join::Link));
                        }
                    }
                }
                continue;
            }
            let recs = net.edge_recs[*id as usize].recs();
            let (was, now) = (net.edge_recs[*id as usize].ways(rh), d.tracks.ways(rh));
            for slot in (0..recs.len()).filter(|&s| was[s] != now[s] && recs[s].key == d.tracks.recs()[s].key) {
                for w in 0..2usize {
                    if recs[slot].end[w] != 0 {
                        changed.push((net.end_node(*id, w as u32), recs[slot].end[w]));
                    }
                }
            }
        }
        changed.sort_unstable();
        changed.dedup();
        let mut nodes: Vec<u32> = changed.iter().map(|x| x.0).chain(moved_singles.iter().map(|x| x.0)).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let ways_of = |e: u32| -> Vec<u8> {
            ops.iter()
                .rev()
                .find_map(|o| match o {
                    Op::Edge { id, data: Some(d) } if *id == e && d.tracks.n() >= 2 => Some(d.tracks.ways(rh)),
                    _ => None,
                })
                .unwrap_or_else(|| net.slot_ways(e))
        };
        let mut out = vec![];
        for node in nodes {
            let orig = net.conns_at(node);
            let mut conns = orig.to_vec();
            let ends = net.node_ends(node);
            let at: Vec<_> = ends.iter().map(|x| x.at).collect();
            let p = &net.node_ports[node as usize];
            let mine: Vec<u32> = changed.iter().filter(|x| x.0 == node).map(|x| x.1).collect();
            if !mine.is_empty() {
                let auto = net.connector(node, p, &at, false);
                for a in (0..at.len()).filter(|&a| mine.contains(&at[a].id)) {
                    for b in (0..at.len()).filter(|&b| at[b].id != 0 && auto(a, b)) {
                        conns.push((at[a].id.min(at[b].id), at[a].id.max(at[b].id)));
                    }
                }
            }
            for &(_, edge, w, end_id, away, is_link) in moved_singles.iter().filter(|x| x.0 == node) {
                if is_link && net.is_crossover_single(edge) {
                    continue;
                }
                let Some(mine_port) = p.find(edge, w as u32) else { continue };
                let my_side = p.side[mine_port];
                let mut pieces: Vec<u32> = ends
                    .iter()
                    .filter(|x| {
                        p.side[x.at.port as usize] != my_side
                            && net.edge_tracks[x.edge as usize] >= 2
                            && (!is_link || !x.at.linked)
                            && x.at.id != 0
                            && conns.contains(&(end_id.min(x.at.id), end_id.max(x.at.id)))
                    })
                    .map(|x| x.edge)
                    .collect();
                pieces.sort_unstable();
                pieces.dedup();
                for pe in pieces {
                    let ways = ways_of(pe);
                    let fits = |x: &crate::track::net::conns::NodeEnd| {
                        if x.at.loose || x.at.id == 0 {
                            return false;
                        }
                        let need = if away {
                            if x.w == 0 { WAY_BA } else { WAY_AB }
                        } else if x.w == 0 {
                            WAY_AB
                        } else {
                            WAY_BA
                        };
                        ways.get(x.slot).is_some_and(|&sw| sw & need != 0)
                    };
                    let mates: Vec<_> = ends
                        .iter()
                        .filter(|x| x.edge == pe && p.side[x.at.port as usize] != my_side && x.at.id != 0 && conns.contains(&(end_id.min(x.at.id), end_id.max(x.at.id))))
                        .copied()
                        .collect();
                    if mates.iter().any(&fits) {
                        continue;
                    }
                    let recs = net.edge_recs[pe as usize].recs();
                    for m in mates {
                        let partner = recs
                            .get(m.slot)
                            .and_then(|r| r.partner)
                            .and_then(|pk| recs.iter().position(|r| r.key == pk))
                            .and_then(|ps| ends.iter().find(|x| x.edge == pe && x.w == m.w && x.slot == ps))
                            .filter(|x| fits(x));
                        let target = partner.or_else(|| {
                            ends.iter()
                                .filter(|x| x.edge == pe && x.w == m.w && fits(x))
                                .min_by(|a, b| (a.at.pos - m.at.pos).abs().total_cmp(&(b.at.pos - m.at.pos).abs()))
                        });
                        if let Some(t) = target {
                            let old_pair = (end_id.min(m.at.id), end_id.max(m.at.id));
                            conns.retain(|&c| c != old_pair);
                            conns.push((end_id.min(t.at.id), end_id.max(t.at.id)));
                        }
                    }
                }
            }
            conns.sort_unstable();
            conns.dedup();
            if conns != orig {
                out.push(Op::Conns { node, conns });
            }
        }
        out
    }

    /// T-4877: a way plan (`oneway_plan`) made an edit of one undoable batch: the nodes it made new (a station's joint,
    /// `with_clear`) are released where it does not go through.
    pub(super) fn run_way_plan(&mut self, plan: Result<WayPlan, Issue>) -> u32 {
        let fresh = plan.as_ref().map_or(vec![], |p| self.fresh_nodes(std::slice::from_ref(&p.0)));
        let r = match plan.and_then(|p| self.plan_ops(p)) {
            Ok((ops, _)) => self.run_free(Op::Batch(ops), false),
            Err(i) => self.refuse(i),
        };
        if r != 0 {
            self.release(&fresh, &[]);
        }
        r
    }

    /// T-4877: the nodes a way plan made new, released: it is only looked at (the effects), not made.
    pub(super) fn release_way_plan(&mut self, plan: &Result<WayPlan, Issue>) {
        if let Ok(p) = plan {
            let fresh = self.fresh_nodes(std::slice::from_ref(&p.0));
            self.release(&fresh, &[]);
        }
    }

    /// The edges' new data and the lines it changes, each with the path through its stops that does not
    /// run against it (None: it has no way). A line that goes both ways runs every track it uses
    /// both ways, so setting track one way changes any line over it: its forward path moves
    /// off an entry against the flag, and its return run takes its own way back
    /// (`Network::back_path_of`). A loop that runs one way only needs its path to avoid the flag.
    /// `set` is (piece, slot, way), single track only unless `tracks` (`spread_ways`); one op per piece.
    pub(super) fn oneway_plan(&mut self, set: &[(u32, u8, u8)], tracks: bool) -> Result<WayPlan, Issue> {
        let ((op, rows, moves), made) = self.with_clear(|a, remap| {
            // (a piece that joined another is picked by the one it joined, its slot and way turned where it ran against it)
            let set: Vec<(u32, u8, u8)> = set
                .iter()
                .map(|&(e, slot, way)| match super::draw::remapped(e, remap) {
                    (k, true) if a.w.net.edge_ok(k) => (k, (a.w.net.edge_tracks[k as usize].max(1) - 1).saturating_sub(slot), if way == 1 || way == 2 { 3 - way } else { way }),
                    (k, _) => (k, slot, way),
                })
                .collect();
            a.oneway_plan_on(&set, tracks)
        })?;
        // T-4877: a station that could not stay where pieces of two track counts meet moves first (`with_clear`)
        let op = if made.is_empty() { op } else { Op::Batch(made.into_iter().chain([op]).collect()) };
        Ok((op, rows, moves))
    }

    fn oneway_plan_on(&mut self, set: &[(u32, u8, u8)], tracks: bool) -> Result<WayPlan, Issue> {
        let net = &self.w.net;
        let mut pieces: Vec<(u32, EdgeData)> = vec![];
        for (edge, slot, way) in spread_ways(net, set, tracks)? {
            let k = match pieces.iter().position(|x| x.0 == edge) {
                Some(k) => k,
                None => {
                    pieces.push((edge, net.edge_data(edge).ok_or(Issue::NoSuchEdge { edge })?));
                    pieces.len() - 1
                }
            };
            let d = &mut pieces[k].1;
            if d.tracks.n() == 1 || !tracks {
                set_way(net, edge, d, way);
            } else {
                d.tracks.set_slot_way(slot as usize, way, net.right_hand);
            }
        }
        let mut edges: Vec<u32> = pieces.iter().map(|x| x.0).collect();
        let mut ops: Vec<Op> = pieces.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }).collect();
        // (on each piece's final tracks: two tracks swapped in one call pass through A A;
        //  T-4980: sketch them with way_conns so voted ways from connections are derived too)
        let (stations, voted_edges) = self.way_station_ops(&ops, &edges)?;
        edges.extend(voted_edges);
        edges.sort_unstable();
        edges.dedup();
        ops.extend(stations);
        self.way_lines(ops, edges, false, true)
    }

    /// T-4770 (T-4758 stage 1), T-4980: the station ops a change of the ways of `edge_ops` makes, reading derived ways
    /// (including 3+ ways voted from connections, `bundle_ways`) by sketching `edge_ops` + `way_conns` unchecked, then
    /// unsketching so `pinned_at` reads pre-edit platforms. A station at their ends whose platforms go by the node's axis
    /// takes them by slot on the tracks they serve today where a piece there gets ways of its own (by the axis a platform
    /// would follow its side onto the other track); moved (`Issue::StationClear`, T-4877) onto the piece with more tracks
    /// where it cannot (`pinned_at`) and a piece there runs two tracks one way. By-track stations stay on their tracks
    /// (their derived `station_one` follows the track's new way automatically). Also returns `der.ways` (all pieces whose
    /// derived ways changed).
    pub(super) fn way_station_ops(&mut self, edge_ops: &[Op], edited: &[u32]) -> Result<(Vec<Op>, Vec<u32>), Issue> {
        if edge_ops.is_empty() {
            return Ok((vec![], vec![]));
        }
        let mut sketch_ops = edge_ops.to_vec();
        sketch_ops.extend(self.way_conns(edge_ops));
        let (inv, der) = self.w.sketch_der(Op::Batch(sketch_ops)).map_err(|mut v| v.swap_remove(0))?;
        let der_ways = der.ways;
        let mut changed: Vec<u32> = edited.iter().chain(&der_ways).copied().filter(|&e| self.w.net.edge_ok(e) && self.w.net.edge_recs[e as usize].n() > 1).collect();
        changed.sort_unstable();
        changed.dedup();
        struct StationInfo {
            node: u32,
            own: bool,
            shares: bool,
            counts: Vec<usize>,
            clear_piece: u32,
        }
        let mut nodes: Vec<u32> = changed
            .iter()
            .flat_map(|&e| {
                let net = &self.w.net;
                [net.edge_a[e as usize], net.edge_b[e as usize]].into_iter().chain(net.anchors_by_record(e).into_iter().map(|a| a.0))
            })
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut infos = vec![];
        {
            let net = &self.w.net;
            for m in nodes.into_iter().filter(|&m| net.platform_len(m) > 0 && !net.by_track(m)) {
                let p = &net.node_ports[m as usize];
                let counts: Vec<usize> = p.ends().iter().map(|&c| net.edge_recs[(c >> 1) as usize].recs().len()).collect();
                let own = p.ends().iter().any(|&c| net.piece_own_ways(c >> 1));
                let shares = p.ends().iter().any(|&c| net.piece_shares_a_way(c >> 1));
                let clear_piece = (0..counts.len())
                    .max_by(|&a, &b| counts[a].cmp(&counts[b]).then(net.edge_len[(p.end[a] >> 1) as usize].total_cmp(&net.edge_len[(p.end[b] >> 1) as usize])))
                    .map_or(0, |k| p.end[k] >> 1);
                infos.push(StationInfo { node: m, own, shares, counts, clear_piece });
            }
        }
        self.w.unsketch(inv);
        let net = &self.w.net;
        let mut ops = vec![];
        for info in infos {
            let m = info.node;
            let Some(mut sd) = net.station_data(m) else { continue };
            let was = sd.at.clone();
            if info.own {
                match self.pinned_at(m, &info.counts, |s| s) {
                    Some(at) => sd.at = at,
                    // (the station moves onto the piece with more tracks, then the longer: `with_clear`)
                    None if info.shares => return Err(Issue::StationClear { node: m, piece: info.clear_piece }),
                    None => {}
                }
            }
            if sd.at != was {
                ops.push(Op::Station { node: m, data: Some(sd) });
            }
        }
        Ok((ops, der_ways))
    }

    /// T-4797, T-5041: the station ops for tracks taken out of pieces that keep two or more (`kept`: piece, the slots
    /// gone, `ops` holding the pieces as the edit leaves them). A stop node at their ends whose platforms name their
    /// tracks by slot (not an anchor, whose platforms name keys, and not one `axis_relay_ops` lays by the axis,
    /// `single`): the slots past a removed one move down, a platform on a removed one goes, and every surviving
    /// platform is kept; a station left with no platform takes one on the track nearest the removed one. Returns each
    /// such node with the slots that went, as it counts them (looking along its axis, `axis_slot`), for the line picks.
    pub(super) fn removed_slot_stations(&self, kept: &[(u32, Vec<u8>)], single: &[u32], ops: &mut Vec<Op>) -> Result<Vec<(u32, Vec<u8>)>, Issue> {
        let net = &self.w.net;
        let mut nodes: Vec<u32> = kept.iter().flat_map(|(e, _)| net.edge_data(*e).map(|d| [d.a, d.b])).flatten().collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut shifts = vec![];
        for m in nodes.into_iter().filter(|m| !single.contains(m) && net.platform_len(*m) > 0 && net.by_track(*m) && net.anchor_of(*m).is_none()) {
            let Some(sd) = net.station_data(m) else { continue };
            let p = &net.node_ports[m as usize];
            let Some(k) = (0..p.n as usize).find(|&k| kept.iter().any(|x| x.0 == p.end[k] >> 1)) else { continue };
            let (edge, gone) = kept.iter().find(|x| x.0 == p.end[k] >> 1).map(|x| (x.0, &x.1)).ok_or(Issue::Tracks { edge: p.end[k] >> 1 })?;
            let n = net.edge_recs[edge as usize].recs().len();
            let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
            let mut went: Vec<u8> = gone.iter().map(|&s| if as_is { s } else { (n - 1) as u8 - s }).collect();
            went.sort_unstable();
            let moved = |s: u8| s - went.iter().filter(|&&r| r < s).count() as u8;
            let after = n - went.len();
            let lost = |a: &PlatformAt| matches!(a, PlatformAt::Slot(s) if went.contains(s));
            let was = sd.at.clone();
            let mut at = was.clone();
            at.retain(|a| !lost(a));
            // (what is left is named as it was, the slots past a removed one move down)
            at.slots_moved(moved);
            if at.is_empty() {
                // no platform left: one on the track nearest the one that went
                at.push(PlatformAt::Slot(went[0].min(after as u8 - 1)));
            }
            if at != was {
                ops.push(Op::Station { node: m, data: Some(StationData { at, ..sd }) });
            }
            shifts.push((m, went));
        }
        Ok(shifts)
    }

    /// The edit `ops` (way changes on `edges`) and the lines it moves, each with its new path (None: it has none). The
    /// anchors on those pieces are planned on with their platforms where the edit puts them (`sketch_followed`; `planned`:
    /// laid over the tracks still in the blueprint too, for a plan as Construct will leave the track). T-4751, T-4772:
    /// `keep`, each line still running whose trains would stop at another station or platform for a stop is listed with
    /// it (`Network::stops_at`), so a way change never moves a line silently.
    pub(super) fn way_lines(&mut self, mut ops: Vec<Op>, mut edges: Vec<u32>, planned: bool, keep: bool) -> Result<WayPlan, Issue> {
        let conns = self.way_conns(&ops);
        ops.extend(conns);
        let station_nodes: Vec<u32> = ops
            .iter()
            .filter_map(|o| match o {
                Op::Station { node, .. } => Some(*node),
                _ => None,
            })
            .collect();
        let net = &self.w.net;
        let op = if ops.len() == 1 { ops.remove(0) } else { Op::Batch(ops) };
        let rail = |l: u32| net.line_ok(l) && !net.is_share(l) && net.line_bus.get(l as usize).map_or(true, |b| b.is_none()) && net.line_ferry.get(l as usize).map_or(true, |f| f.is_none());
        edges.sort_unstable();
        // Scope strictly to rail lines that traverse an edited edge (forward or kept return) or stop at a station
        // modified by this edit; never pull in unrelated lines across the network via `back_watch`.
        let mut hit: Vec<u32> = (0..net.line_count() as u32)
            .filter(|&l| {
                rail(l)
                    && (net.line_path(l).iter().any(|&p| edges.binary_search(&path_edge(p)).is_ok())
                        || (!station_nodes.is_empty() && net.line_stops(l).iter().any(|s| station_nodes.contains(s))))
            })
            .collect();
        hit.extend(net.back_over(&edges).into_iter().filter(|&l| rail(l)));
        hit.sort_unstable();
        hit.dedup();
        let lines: Vec<(u32, Vec<u32>, Vec<PathEntry>, bool, Vec<(u32, u8)>)> = hit.iter().map(|&l| (l, net.line_stops(l).to_vec(), net.line_path(l).to_vec(), net.line_runs_once(l), net.line_ones(l).to_vec())).collect();
        let was: Vec<Option<Vec<PathEntry>>> = lines.iter().map(|x| net.back_path(x.0)).collect();
        // T-4897: capture asymmetric exact lines' return stop lists and exact lines' stored stop points before sketching.
        let asym_back: Vec<Option<Vec<u32>>> = lines
            .iter()
            .map(|x| net.exact_asymmetric(x.0).then(|| net.line_back[x.0 as usize].as_ref().unwrap().stops.clone()))
            .collect();
        // T-5202, T-5244: snapshot exact lines' live stop points before sketching (shared with `reroute.rs`),
        // so stop points already stale before the edit are never blamed on it.
        let exact_was: Vec<Option<crate::track::world::ExactStopSnap>> = lines
            .iter()
            .map(|x| {
                net.line_exact[x.0 as usize]
                    .then(|| crate::track::world::ExactStopSnap::capture(net, x.0, net.line_plats(x.0).to_vec(), false, false))
                    .flatten()
            })
            .collect();
        // T-3647: a line already broken loses nothing here, so it never refuses the edit (it was refusing every
        // switch in the game, the one that would mend it included); it runs again if the edit gives it a way
        let broken: Vec<bool> = lines.iter().map(|x| net.line_broken.get(x.0 as usize).copied().unwrap_or(false)).collect();
        let plats: Vec<Option<StopsAt>> = lines.iter().map(|x| keep.then(|| net.stops_at(&x.1, &x.2, net.line_rules(x.0), net.line_picks(x.0), net.back_run(x.0))).flatten()).collect();
        let inv = self.w.sketch_followed(op.clone(), planned).map_err(|mut v| v.swap_remove(0))?;
        let net = &self.w.net;
        let mut rows = vec![];
        let mut moves = vec![];
        let mut exact_err: Option<Issue> = None;
        for (k, (l, stops, path, once, ones)) in lines.into_iter().enumerate() {
            // (T-3973: and on no track open only to other lines)
            let rules = net.line_rules(l).with_ones(&ones);
            let open = rules.line;
            let fwd_ok = path.iter().all(|&p| net.dir_ok(p) && net.open_to(p, open));
            let new = if fwd_ok { Some(path.clone()) } else { net.route_hops(&stops, rules).ok() };
            let back_after = |np: &[PathEntry]| -> Option<(Vec<u32>, Vec<PathEntry>)> {
                if let Some(bs) = &asym_back[k] {
                    if let Some(kb) = net.kept_back(l) {
                        return Some((kb.stops.clone(), kb.path.clone()));
                    }
                    let tram = net.stops_tram(&stops) || net.stops_tram(bs) || net.path_tram(np);
                    return net.route_hops_t(bs, rules.for_run(1), tram).ok().map(|bp| (bs.clone(), bp));
                }
                if *np == path {
                    // Keep an existing return run that is still valid on the edited track (e.g. relaxing one-way to
                    // two-way) instead of diffing against a freshly-computed partner return.
                    if let Some(kb) = net.kept_back(l) {
                        return Some((kb.stops.clone(), kb.path.clone()));
                    }
                    if net.line_runs.get(l as usize).is_some_and(|r| !r[1].is_empty()) {
                        return net.back_run(l);
                    }
                }
                net.back_run_with(&stops, np, rules, net.line_picks(l))
            };
            // (a loop the edit leaves no way back round runs one way, T-3835)
            let new = new.filter(|np| once || net.runs_once(l, &stops, np) || back_after(np).is_some());
            // T-3662: and it still passes every check a line does (a one-way station's place among its stops), or it
            // would go broken quietly: kept as it is, as the line is checked (its kept return too); rerouted, its
            // new path
            let new = new.filter(|np| {
                if asym_back[k].is_some() {
                    if *np == path && net.kept_back(l).is_some() {
                        net.check_line(l).is_ok()
                    } else {
                        back_after(np).is_some()
                    }
                } else if *np == path {
                    net.check_line(l).is_ok()
                } else {
                    net.check_route(l, &stops, np, once || net.runs_once(l, &stops, np)).is_ok()
                }
            });
            // T-4897, T-5244: an exact line's stored stop points refuse a track edit that would drop or move them.
            if !broken[k] {
                if let Some(snap) = &exact_was[k] {
                    let now_places = new.as_ref().map(|np| {
                        let picks = net.line_picks(l);
                        let fwd_stops = (!picks.is_empty()).then(|| net.way_stops(&stops, np, rules, picks).map(|(fwd, _)| fwd)).flatten();
                        let back = (!(once || net.runs_once(l, &stops, np))).then(|| back_after(np)).flatten();
                        let mut out = net.run_places(fwd_stops.as_deref().unwrap_or(&stops), np, rules, back.as_ref().and_then(|b| b.1.last().copied()));
                        if let Some((own, bp)) = back {
                            out.extend(net.run_places(&own, &bp, rules, np.last().copied()));
                        }
                        out
                    });
                    if let Some(issue) = snap.check(net, now_places.as_deref(), !keep, None) {
                        exact_err = Some(issue);
                        break;
                    }
                }
            }
            if new.is_none() && broken[k] {
                continue;
            }
            if let (Some(np), Some(was)) = (&new, &plats[k]) {
                let back = if once { None } else { back_after(np) };
                if let Some(s) = net.stops_at(&stops, np, rules, net.line_picks(l), back).and_then(|now| was.moved_at(&now)) {
                    moves.push((l, s));
                }
            }
            let moved = match &new {
                Some(np) => *np != path || (!once && was[k].is_some() && back_after(np).map(|b| b.1) != was[k]),
                None => true,
            };
            if moved {
                rows.push((l, new));
            }
        }
        self.w.unsketch(inv);
        if let Some(err) = exact_err {
            return Err(err);
        }
        Ok((op, rows, moves))
    }

    /// A way plan (`way_lines`) as the ops of one edit, refused with `OneWayNoWay` naming the first line it leaves
    /// with no way.
    pub(super) fn plan_ops(&mut self, (op, rows, _): WayPlan) -> Result<(Vec<Op>, usize), Issue> {
        let mut ops = vec![op];
        for (l, path) in &rows {
            let Some(path) = path else { return Err(Issue::OneWayNoWay { line: *l }) };
            // T-4771: the line as the edit sets it where it does (its platform picks renamed, `plats_renamed`)
            let set = crate::track::world::last_line_mut(&mut ops, *l).and_then(|d| d.clone());
            let mut ld = set.or_else(|| self.w.net.line_data(*l)).ok_or(Issue::NoSuchLine { line: *l })?;
            if ld.path != *path {
                ld.path = path.clone();
                ops.push(Op::Line { id: *l, data: Some(ld) });
            }
        }
        Ok((ops, rows.len()))
    }
}

/// T-3957 (her decision 10, the T-3662 fix): the ways `set` asks for (piece, `TrackRec::way`), each spread along
/// its track to the nearest branch points (`Network::track_trace`), so a one-way leg never ends up one way part of
/// the way: turned for each piece walked b to a. A piece asked for keeps its own; of two spreading onto a piece, the
/// first asked wins. `set` and the result are (piece, slot, way). Without `tracks`, refused (`Tracks`) for a way on
/// anything but single track, as before; with it (T-4038), any track of a piece but a crossover, a bundle's traced
/// by its slot (`track_trace` carries slot i on as slot i).
pub(super) fn spread_ways(net: &crate::track::net::Network, set: &[(u32, u8, u8)], tracks: bool) -> Result<Vec<(u32, u8, u8)>, Issue> {
    let mut out: Vec<(u32, u8, u8)> = vec![];
    let mut have = std::collections::HashSet::new();
    for &(edge, slot, dir) in set {
        let d = net.edge_data(edge).filter(|_| net.edge_ok(edge)).ok_or(Issue::NoSuchEdge { edge })?;
        let bad = if tracks { slot >= d.tracks.n() } else { dir != 0 && (d.tracks.n() != 1) };
        if dir > 3 || bad {
            return Err(Issue::Tracks { edge });
        }
        if have.insert((edge, slot)) {
            out.push((edge, slot, dir));
        }
    }
    for &(edge, slot, dir) in set {
        if !tracks && net.edge_tracks[edge as usize] != 1 {
            continue;
        }
        for (p, s, fwd) in net.track_trace(edge, slot) {
            if have.insert((p, s)) {
                out.push((p, s, if fwd || dir == 0 || dir == 3 { dir } else { 3 - dir }));
            }
        }
    }
    Ok(out)
}

/// Single track `edge`'s data `d` set to run `dir` (`TrackRec::way`); the ends joined to a double's track move to
/// the track that carries the set way (T-3137 C4).
pub(super) fn set_way(net: &crate::track::net::Network, edge: u32, d: &mut EdgeData, dir: u8) {
    d.tracks.set_way(dir);
    if dir == 1 || dir == 2 {
        for end in 0..2u32 {
            // T-4031: a loose end stays loose; T-4067: a linked one linked
            if net.join_applies(edge << 1 | end) && !d.tracks.single_join(end as usize).apart() {
                let away = (dir == 1) == (end == 0);
                d.tracks.set_join(end as usize, net.join_for_end(edge << 1 | end, away));
            }
        }
    }
}


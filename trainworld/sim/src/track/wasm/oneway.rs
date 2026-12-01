//! One-way single track (T-3094): the flag on an edge, and the lines it sends another way.

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::net::{one_for_travel, path_edge, PathEntry, PlatformAt, PlatformsAt};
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

    /// T-3137: single track's joins that count (`Network::join_away`), as pairs: edge, its end a's
    /// join plus 4 x its end b's (`TrackRec::join`, `Join::code`: 1 the left track looking out along the piece,
    /// 2 the right).
    pub fn join_edges(&self) -> Vec<u32> {
        let n = &self.w.net;
        let counted = |e: u32, which: u32| if n.join_away(e << 1 | which).is_some() { n.end_join(e << 1 | which).code() as u32 } else { 0 };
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

    /// T-5123: `delete_tracks` with parts of pieces picked between stations (`parts[k]` the part of `edges[k]`,
    /// `u32::MAX` or none the whole piece): each part is cut out clear of its stations (`windows`) and only that
    /// stretch loses the track in `slots[k]`, leaving stations and other segments intact.
    pub fn delete_track_parts(&mut self, edges: &[u32], slots: &[u8], parts: &[u32]) -> u32 {
        match self.track_delete_parts_plan(edges, slots, parts) {
            Ok((ops, _, (nn, ne))) => {
                let r = self.run(Op::Batch(ops));
                if r != 0 {
                    self.release(&nn, &ne);
                }
                r
            }
            Err(i) => self.refuse(i),
        }
    }

    /// T-5123: the track `delete_track_parts` would remove, for the delete tool's ghost: flat (piece, from, to)
    /// triples in metres along each piece; empty when refused (`issue_kinds` says why).
    pub fn track_removal_spans(&mut self, edges: &[u32], slots: &[u8], parts: &[u32]) -> Vec<f64> {
        self.issues.clear();
        match self.track_delete_parts_plan(edges, slots, parts) {
            Ok((_, spans, (nn, ne))) => {
                self.release(&nn, &ne);
                spans
            }
            Err(i) => {
                self.refuse(i);
                vec![]
            }
        }
    }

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
    fn way_conns(&self, ops: &[Op]) -> Vec<Op> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let mut changed: Vec<(u32, u32)> = vec![];
        let mut moved_singles: Vec<(u32, u32, usize, u32, bool)> = vec![];
        for op in ops {
            let Op::Edge { id, data: Some(d) } = op else { continue };
            if !net.edge_ok(*id) || d.tracks.n() != net.edge_recs[*id as usize].n() {
                continue;
            }
            if d.tracks.n() == 1 {
                let rec = d.tracks.recs()[0];
                if matches!(rec.way, 1 | 2) {
                    for w in 0..2usize {
                        if rec.end[w] != 0 && !rec.join[w].apart() && net.join_applies(*id << 1 | w as u32) {
                            let node = net.end_node(*id, w as u32);
                            let away = (rec.way == 1) == (w == 0);
                            moved_singles.push((node, *id, w, rec.end[w], away));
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
            for &(_, edge, w, end_id, away) in moved_singles.iter().filter(|x| x.0 == node) {
                let Some(mine_port) = p.find(edge, w as u32) else { continue };
                let my_side = p.side[mine_port];
                let mut pieces: Vec<u32> = ends
                    .iter()
                    .filter(|x| {
                        p.side[x.at.port as usize] != my_side
                            && net.edge_tracks[x.edge as usize] >= 2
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
    /// where it cannot (`pinned_at`) and a piece there runs two tracks one way. A one-track station keeps its platform on
    /// its track (choice 3), named for the way that track runs where it now runs only the other (as `flip_one` names it),
    /// so `anchor_followed` leaves it there. Also returns `der.ways` (all pieces whose derived ways changed).
    fn way_station_ops(&mut self, edge_ops: &[Op], edited: &[u32]) -> Result<(Vec<Op>, Vec<u32>), Issue> {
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
        let mut run_ways: std::collections::HashMap<u32, Vec<u8>> = Default::default();
        {
            let net = &self.w.net;
            for m in nodes.into_iter().filter(|&m| net.platform_len(m) > 0) {
                let Some(sd) = net.station_data(m) else { continue };
                let p = &net.node_ports[m as usize];
                let counts: Vec<usize> = p.ends().iter().map(|&c| net.edge_recs[(c >> 1) as usize].recs().len()).collect();
                let (own, shares, clear_piece) = if !net.by_track(m) {
                    let own = p.ends().iter().any(|&c| net.piece_own_ways(c >> 1));
                    let shares = p.ends().iter().any(|&c| net.piece_shares_a_way(c >> 1));
                    let clear_piece = (0..counts.len())
                        .max_by(|&a, &b| counts[a].cmp(&counts[b]).then(net.edge_len[(p.end[a] >> 1) as usize].total_cmp(&net.edge_len[(p.end[b] >> 1) as usize])))
                        .map_or(0, |k| p.end[k] >> 1);
                    (own, shares, clear_piece)
                } else {
                    (false, false, 0)
                };
                for &c in p.ends() {
                    let e = c >> 1;
                    run_ways.entry(e).or_insert_with(|| net.run_ways_of(e, &net.edge_recs[e as usize]));
                }
                for a in sd.at.axis.iter().flatten() {
                    if let PlatformAt::On { piece, .. } = *a {
                        if net.edge_ok(piece) {
                            run_ways.entry(piece).or_insert_with(|| net.run_ways_of(piece, &net.edge_recs[piece as usize]));
                        }
                    }
                }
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
            let p = &net.node_ports[m as usize];
            if info.own {
                match self.pinned_at(m, &info.counts, |s| s) {
                    Some(at) => sd.at = at,
                    // (the station moves onto the piece with more tracks, then the longer: `with_clear`)
                    None if info.shares => return Err(Issue::StationClear { node: m, piece: info.clear_piece }),
                    None => {}
                }
            }
            let k = (sd.one as usize).wrapping_sub(1);
            if let Some(&Some(a)) = sd.at.axis.get(k) {
                // the ways (bit 1 the one its name says, 2 the other) trains run on the platform's track
                let runs = match a {
                    PlatformAt::On { piece, key, mid, .. } => {
                        let t = &net.edge_recs[piece as usize];
                        match t.slot_of(key).filter(|_| t.n() > 1 && net.edge_ok(piece)) {
                            Some(s) => {
                                let along = one_for_travel(crate::track::geom::pos_at(net.edge_pieces(piece), mid.clamp(0.0, net.edge_len[piece as usize])).2);
                                let w = run_ways.get(&piece).and_then(|v| v.get(s as usize)).copied().unwrap_or(0);
                                [k, 1 - k].iter().enumerate().fold(0u8, |acc, (b, &j)| acc | (((w & Network::platform_way(along, j)) != 0) as u8) << b)
                            }
                            None => 0,
                        }
                    }
                    PlatformAt::Slot(s) if p.n == 2 => {
                        // the side its name says trains arrive by (`one_side`)
                        let named = if (sd.one == 1) == net.axis_along_heading(m) { 0 } else { 1 };
                        (0..2).fold(0u8, |acc, j| {
                            let (c, e) = (p.end[j], p.end[j] >> 1);
                            let n = net.edge_recs[e as usize].recs().len();
                            let as_is = (p.side[j] == 1) == (c & 1 == 0);
                            let slot = if as_is { s as usize } else { n.wrapping_sub(1 + s as usize) };
                            let inn = if c & 1 == 0 { WAY_BA } else { WAY_AB };
                            let arrives = n > 1 && run_ways.get(&e).and_then(|v| v.get(slot)).is_some_and(|&w| w & inn != 0);
                            acc | (arrives as u8) << (p.side[j] != named) as u8
                        })
                    }
                    _ => 0,
                };
                if runs == 2 {
                    sd.one = 3 - sd.one;
                    sd.at.axis.swap(0, 1);
                }
            }
            if sd.at != was {
                ops.push(Op::Station { node: m, data: Some(sd) });
            }
        }
        Ok((ops, der_ways))
    }

    /// T-3956, T-4797: the tracks in slots `set` (piece, slot) taken out of their pieces, each piece keeping at least one
    /// track. Left with one, a piece is single track running the other track's way, set as the player's
    /// (`TrackRec::way`), its ends joined to that track's side where they meet double track, and keeping its slot's
    /// offset (`TrackRec::off`, T-5006); left with more, its tracks keep their keys, ways and joins (`Tracks::without`).
    /// Lines on a removed track take another way through their stops, as a way change sends them (`way_lines`). T-4765: a
    /// station at an end of a piece left single whose platforms name their tracks by slot goes by its node's axis, as a
    /// station on single track does (both its platforms on the one track, a passing place). T-4797: where pieces keep
    /// two tracks or more, the slots past a removed one move down one (`removed_slot_stations`); a removed track's
    /// platform goes, an extra platform taking the place of a removed one of the node's two where one serves its way. Also
    /// the stations whose slots moved, with the slots (as the node counts them) that went, for the line picks.
    pub(super) fn track_delete_plan(&mut self, set: &[(u32, u8)]) -> Result<(WayPlan, Vec<(u32, Vec<u8>)>), Issue> {
        let net = &self.w.net;
        let mut pieces: Vec<(u32, Vec<u8>)> = vec![];
        for &(edge, slot) in set {
            net.edge_data(edge).filter(|_| net.edge_ok(edge)).ok_or(Issue::NoSuchEdge { edge })?;
            match pieces.iter_mut().find(|x| x.0 == edge) {
                Some(x) if x.1.contains(&slot) => return Err(Issue::Tracks { edge }),
                Some(x) => x.1.push(slot),
                None => pieces.push((edge, vec![slot])),
            }
        }
        let (mut ops, mut edges, mut ends, mut kept) = (vec![], vec![], vec![], vec![]);
        for (edge, gone) in &pieces {
            let mut d = net.edge_data(*edge).ok_or(Issue::NoSuchEdge { edge: *edge })?;
            let n = d.tracks.n() as usize;
            if n < 2 || gone.iter().any(|&s| s as usize >= n) || gone.len() >= n {
                return Err(Issue::Tracks { edge: *edge });
            }
            if n - gone.len() == 1 {
                // the kept track keeps its record (its key) and its way, which may be its own (T-4038)
                let other = (0..n).find(|&s| !gone.contains(&(s as u8))).unwrap_or(0);
                let key = d.tracks.recs()[other].key;
                let way = match net.slot_ways(*edge)[other] {
                    WAY_AB => 1,
                    WAY_BA => 2,
                    _ => 3,
                };
                d.tracks = d.tracks.keep_one(key, way).ok_or(Issue::Tracks { edge: *edge })?;
                set_way(net, *edge, &mut d, way);
                ends.extend([d.a, d.b]);
            } else {
                d.tracks = d.tracks.without(gone, net.right_hand);
                kept.push((*edge, gone.clone()));
            }
            ops.push(Op::Edge { id: *edge, data: Some(d) });
            edges.push(*edge);
        }
        axis_relay_ops(net, ends.clone(), &mut ops);
        let shifts = self.removed_slot_stations(&kept, &ends, &mut ops)?;
        Ok((self.way_lines(ops, edges, false, false)?, shifts))
    }

    fn plan_track_delete(&mut self, set: &[(u32, u8)]) -> Result<Vec<Op>, Issue> {
        let (p, shifts) = self.track_delete_plan(set)?;
        let (mut ops, _) = self.plan_ops(p)?;
        // T-4797: a line's platform pick at a station whose slots moved follows its platform; one on a removed track's
        // is dropped (side 2, which `tidy_plats` takes out)
        if !shifts.is_empty() {
            crate::track::world::plats_renamed(&self.w.net, &mut ops, |m, side, place| match shifts.iter().find(|x| x.0 == m) {
                Some((_, went)) if went.contains(&place) => (2, place),
                Some((_, went)) => (side, place - went.iter().filter(|&&r| r < place).count() as u8),
                None => (side, place),
            });
        }
        Ok(ops)
    }

    /// T-5123: plan `delete_track_parts` and its removed spans `(piece, s0, s1)`: without parts, `plan_track_delete`
    /// directly; with parts between anchor stations, `windows` cuts each part clear of its stations and removes the
    /// named slot(s) from the cut stretch only. Returns the ops, the spans along the original pieces, and any fresh
    /// node/edge ids allocated by the cuts.
    fn track_delete_parts_plan(&mut self, edges: &[u32], slots: &[u8], parts: &[u32]) -> Result<(Vec<Op>, Vec<f64>, (Vec<u32>, Vec<u32>)), Issue> {
        let partial = edges.iter().enumerate().any(|(k, &e)| {
            let p = parts.get(k).copied().unwrap_or(super::rebuild::WHOLE);
            p != super::rebuild::WHOLE && self.w.net.edge_ok(e) && !self.w.net.anchors_by_record(e).is_empty()
        });
        if !partial {
            let set: Vec<(u32, u8)> = edges.iter().copied().zip(slots.iter().copied()).collect();
            if set.is_empty() {
                return Err(Issue::NoSuchEdge { edge: u32::MAX });
            }
            let ops = self.plan_track_delete(&set)?;
            let mut seen: Vec<u32> = vec![];
            let mut spans = vec![];
            for &e in edges {
                if !seen.contains(&e) && self.w.net.edge_ok(e) {
                    seen.push(e);
                    spans.extend([e as f64, 0.0, self.w.net.edge_len[e as usize]]);
                }
            }
            return Ok((ops, spans, (vec![], vec![])));
        }
        let win = self.windows(edges, parts, &[], None, Some(1));
        if !win.empty.is_empty() {
            self.release(&win.fresh.0, &win.fresh.1);
            return Err(Issue::StationTrack { edge: win.empty[0] });
        }
        let cut_map: Vec<(u32, u32, f64, f64)> = win
            .picked
            .iter()
            .map(|&cut_id| match self.cuts.0.chunks_exact(6).find(|c| c[0] as u32 == cut_id) {
                Some(c) => (cut_id, c[1] as u32, c[2], c[3]),
                None => (cut_id, cut_id, 0.0, self.w.net.edge_len[cut_id as usize]),
            })
            .collect();
        let mut cut_set: Vec<(u32, u8)> = vec![];
        for &(cut_id, orig, _, _) in &cut_map {
            for (&e, &s) in edges.iter().zip(slots) {
                if e == orig {
                    cut_set.push((cut_id, s));
                }
            }
        }
        if cut_set.is_empty() {
            self.release(&win.fresh.0, &win.fresh.1);
            return Err(Issue::NoSuchEdge { edge: edges.first().copied().unwrap_or(u32::MAX) });
        }
        let inv = if win.splits.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(win.splits.clone()), false) {
                Ok(inv) => Some(inv),
                Err(mut v) => {
                    self.release(&win.fresh.0, &win.fresh.1);
                    return Err(v.swap_remove(0));
                }
            }
        };
        let res = self.plan_track_delete(&cut_set);
        if let Some(inv) = inv {
            self.w.unsketch(inv);
        }
        match res {
            Ok(ops) => {
                let all_ops = if win.splits.is_empty() { ops } else { [win.splits, ops].concat() };
                let spans: Vec<f64> = cut_map.iter().flat_map(|&(_, orig, s0, s1)| [orig as f64, s0, s1]).collect();
                Ok((all_ops, spans, win.fresh))
            }
            Err(i) => {
                self.release(&win.fresh.0, &win.fresh.1);
                Err(i)
            }
        }
    }

    /// T-4797: the station ops for tracks taken out of pieces that keep two or more (`kept`: piece, the slots gone, `ops`
    /// holding the pieces as the edit leaves them). A stop node at their ends whose platforms name their tracks by slot
    /// (not an anchor, whose platforms name keys, and not one `axis_relay_ops` lays by the axis, `single`): the slots past
    /// a removed one move down, a platform on a removed one goes. Of the node's two, one that goes is replaced by an extra
    /// serving its way (else the other stays alone, a one-track station); a station left with no platform takes one on the
    /// track nearest the removed one. Returns each such node with the slots that went, as it counts them (looking along its
    /// axis, `axis_slot`), for the line picks.
    pub(super) fn removed_slot_stations(&self, kept: &[(u32, Vec<u8>)], single: &[u32], ops: &mut Vec<Op>) -> Result<Vec<(u32, Vec<u8>)>, Issue> {
        let net = &self.w.net;
        let rh = net.right_hand;
        let mut nodes: Vec<u32> = kept.iter().flat_map(|(e, _)| net.edge_data(*e).map(|d| [d.a, d.b])).flatten().collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut shifts = vec![];
        for m in nodes.into_iter().filter(|m| !single.contains(m) && net.platform_len(*m) > 0 && net.by_track(*m) && net.anchor_of(*m).is_none()) {
            let Some(mut sd) = net.station_data(m) else { continue };
            let p = &net.node_ports[m as usize];
            let Some(k) = (0..p.n as usize).find(|&k| kept.iter().any(|x| x.0 == p.end[k] >> 1)) else { continue };
            let (edge, gone) = kept.iter().find(|x| x.0 == p.end[k] >> 1).map(|x| (x.0, &x.1)).ok_or(Issue::Tracks { edge: p.end[k] >> 1 })?;
            let n = net.edge_recs[edge as usize].recs().len();
            let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
            let mut went: Vec<u8> = gone.iter().map(|&s| if as_is { s } else { (n - 1) as u8 - s }).collect();
            went.sort_unstable();
            let moved = |s: u8| s - went.iter().filter(|&&r| r < s).count() as u8;
            let after = n - went.len();
            // the ways track `s` (a slot as it was) runs as the edit leaves it, as bits of `one_for_travel` along the node's axis
            // (0) and against it (1): what a platform of the node serves
            let tracks = ops.iter().find_map(|o| match o {
                Op::Edge { id, data: Some(d) } if *id == edge => Some(d.tracks.clone()),
                _ => None,
            });
            let serves = |a: &PlatformAt, plat: usize| -> bool {
                let (PlatformAt::Slot(s), Some(t)) = (a, &tracks) else { return false };
                let now = moved(*s) as usize;
                let at = if as_is { now } else { after - 1 - now };
                let w = t.ways(rh).get(at).copied().unwrap_or(0);
                // trains toward the node on this piece, or away from it; those from side 0 travel along the axis
                let (toward, away) = if p.end[k] & 1 == 0 { (WAY_BA, WAY_AB) } else { (WAY_AB, WAY_BA) };
                let along = if p.side[k] == 0 { toward } else { away };
                let against = if p.side[k] == 0 { away } else { toward };
                w & if plat == 0 { along } else { against } != 0
            };
            let lost = |a: &PlatformAt| matches!(a, PlatformAt::Slot(s) if went.contains(s));
            let was = sd.at.clone();
            let mut at = was.clone();
            let holes: Vec<usize> = (0..2).filter(|&j| at.axis[j].as_ref().is_some_and(&lost)).collect();
            at.extra.retain(|a| !lost(a));
            for &j in &holes {
                at.axis[j] = None;
                if let Some(i) = at.extra.iter().position(|a| serves(a, j)) {
                    at.axis[j] = Some(at.extra.remove(i));
                }
            }
            // (what is left is named as it was, the slots past a removed one move down)
            at.slots_moved(moved);
            if at.axis.iter().all(|a| a.is_none()) {
                // no platform left: one on the track nearest the one that went
                let j = holes.first().copied().unwrap_or(0);
                at.axis[j] = Some(PlatformAt::Slot(went[0].min(after as u8 - 1)));
                sd.one = j as u8 + 1;
                at.extra.clear();
            } else if let Some(j) = at.axis.iter().position(|a| a.is_none()) {
                // a one-track station on the other (a node's extras are only where it has both)
                sd.one = 2 - j as u8;
                at.extra.clear();
            }
            if at != was || sd.one != net.station_one(m) {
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
        let net = &self.w.net;
        let op = if ops.len() == 1 { ops.remove(0) } else { Op::Batch(ops) };
        let rail = |l: u32| net.line_ok(l) && net.line_bus.get(l as usize).map_or(true, |b| b.is_none()) && net.line_ferry.get(l as usize).map_or(true, |f| f.is_none());
        // lines whose return run goes round other one-way track may now go round this
        let mut hit: Vec<u32> = (0..net.line_count() as u32).filter(|&l| rail(l) && net.line_path(l).iter().any(|&p| edges.contains(&path_edge(p)))).collect();
        edges.sort_unstable();
        hit.extend(net.back_watch(&edges));
        hit.sort_unstable();
        hit.dedup();
        let lines: Vec<(u32, Vec<u32>, Vec<PathEntry>, bool, Vec<(u32, u8)>)> = hit.iter().map(|&l| (l, net.line_stops(l).to_vec(), net.line_path(l).to_vec(), net.line_runs_once(l), net.line_ones(l).to_vec())).collect();
        let was: Vec<Option<Vec<PathEntry>>> = lines.iter().map(|x| net.back_path(x.0)).collect();
        // T-3647: a line already broken loses nothing here, so it never refuses the edit (it was refusing every
        // switch in the game, the one that would mend it included); it runs again if the edit gives it a way
        let broken: Vec<bool> = lines.iter().map(|x| net.line_broken.get(x.0 as usize).copied().unwrap_or(false)).collect();
        let plats: Vec<Option<StopsAt>> = lines.iter().map(|x| keep.then(|| net.stops_at(&x.1, &x.2, net.line_rules(x.0), net.line_picks(x.0), net.back_run(x.0))).flatten()).collect();
        let inv = self.w.sketch_followed(op.clone(), planned).map_err(|mut v| v.swap_remove(0))?;
        let net = &self.w.net;
        let mut rows = vec![];
        let mut moves = vec![];
        for (k, (l, stops, path, once, ones)) in lines.into_iter().enumerate() {
            // (T-3973: and on no track open only to other lines)
            let open = net.line_rules(l).line;
            let fwd_ok = path.iter().all(|&p| net.dir_ok(p) && net.open_to(p, open));
            let new = if fwd_ok { Some(path.clone()) } else { net.route_hops(&stops, net.line_rules(l).with_ones(&ones)).ok() };
            // (a loop the edit leaves no way back round runs one way, T-3835)
            let new = new.filter(|np| once || net.runs_once(l, &stops, np) || net.back_path_of(&stops, np, net.line_rules(l).with_ones(&ones)).is_some());
            // T-3662: and it still passes every check a line does (a one-way station's place among its stops), or it
            // would go broken quietly: kept as it is, as the line is checked (its kept return too); rerouted, its
            // new path
            let new = new.filter(|np| if *np == path { net.check_line(l).is_ok() } else { net.check_route(l, &stops, np, once || net.runs_once(l, &stops, np)).is_ok() });
            if new.is_none() && broken[k] {
                continue;
            }
            if let (Some(np), Some(was)) = (&new, &plats[k]) {
                let rules = net.line_rules(l).with_ones(&ones);
                let back = if once { None } else { net.back_run_with(&stops, np, rules, net.line_picks(l)) };
                if let Some(s) = net.stops_at(&stops, np, rules, net.line_picks(l), back).and_then(|now| was.moved_at(&now)) {
                    moves.push((l, s));
                }
            }
            let moved = match &new {
                Some(np) => *np != path || (!once && net.back_path_of(&stops, np, net.line_rules(l).with_ones(&ones)) != was[k]),
                None => true,
            };
            if moved {
                rows.push((l, new));
            }
        }
        self.w.unsketch(inv);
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
fn set_way(net: &crate::track::net::Network, edge: u32, d: &mut EdgeData, dir: u8) {
    d.tracks.set_way(dir);
    if dir == 1 || dir == 2 {
        for end in 0..2u32 {
            // T-4031: a loose end stays loose; T-4067: a linked one linked
            if net.join_applies(edge << 1 | end) && !d.tracks.single_join(end as usize).apart() {
                let away = (dir == 1) == (end == 0);
                d.tracks.set_join(end as usize, crate::track::ways::join_for(away, net.right_hand));
            }
        }
    }
}


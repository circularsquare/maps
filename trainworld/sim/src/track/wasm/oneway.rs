//! One-way single track (T-3094): the flag on an edge, and the lines it sends another way.

use super::*;
use crate::track::net::path_edge;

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
        let set: Vec<(u32, u8)> = edges.iter().copied().zip(dirs.iter().copied()).collect();
        match self.oneway_ops(&set) {
            Ok((ops, _)) => self.run(Op::Batch(ops)),
            Err(i) => self.refuse(i),
        }
    }

    /// T-3956: remove one track of double track piece `edge`, the one running `dir` (0 a to b, 1 b to a): the piece
    /// is single track after, running the other track's way. One undoable edit; the lines on the removed track take
    /// another way through their stops, and it is refused (`OneWayNoWay`) when one has none. Constructed track gives
    /// nothing back, as any removal.
    pub fn delete_track(&mut self, edge: u32, dir: u8) -> u32 {
        self.delete_tracks(&[edge], &[dir])
    }

    /// T-3957: `delete_track` for a traced track, one track of each piece `edges[k]` (the one running `dirs[k]`), in
    /// one undoable edit.
    pub fn delete_tracks(&mut self, edges: &[u32], dirs: &[u8]) -> u32 {
        let set: Vec<(u32, u8)> = edges.iter().copied().zip(dirs.iter().copied()).collect();
        match self.track_delete_plan(&set).and_then(|p| self.plan_ops(p)) {
            Ok((ops, _)) => self.run(Op::Batch(ops)),
            Err(i) => self.refuse(i),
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
        let set: Vec<(u32, u8)> = edges.iter().map(|&e| (e, 0)).collect();
        spread_ways(&self.w.net, &set).map(|v| v.into_iter().map(|x| x.0).collect()).unwrap_or_default()
    }

    /// T-3957: the track in slot `slot` of piece `edge` (from the left looking a to b) traced out to the nearest
    /// branch points both ways (`Network::track_trace`), as triples: piece, slot, 1 if walked a to b as `edge` is.
    pub fn trace_track(&self, edge: u32, slot: u8) -> Vec<u32> {
        self.w.net.track_trace(edge, slot).into_iter().flat_map(|(p, s, f)| [p, s as u32, f as u32]).collect()
    }

    /// `oneway_effects` for `set_edges_oneway`: each line once, however many of the pieces it uses.
    pub fn oneway_effects_many(&mut self, edges: &[u32], dirs: &[u8]) -> Vec<f64> {
        let set: Vec<(u32, u8)> = edges.iter().copied().zip(dirs.iter().copied()).collect();
        match self.oneway_plan(&set) {
            Ok((_, rows)) => rows.iter().flat_map(|r| [r.0 as f64, r.1.is_some() as u8 as f64]).collect(),
            Err(_) => vec![],
        }
    }
}

impl TrackApi {
    /// The edge's new data and the lines it changes, each with the path through its stops that does not
    /// run against it (None: it has no way). A line that goes both ways runs every track it uses
    /// both ways, so setting track one way changes any line over it: its forward path moves
    /// off an entry against the flag, and its return run takes its own way back
    /// (`Network::back_path_of`). A loop that runs one way only needs its path to avoid the flag.
    #[allow(clippy::type_complexity)]
    fn oneway_plan(&mut self, set: &[(u32, u8)]) -> Result<(Op, Vec<(u32, Option<Vec<u32>>)>), Issue> {
        let net = &self.w.net;
        let mut ops = vec![];
        let mut edges = vec![];
        for (edge, dir) in spread_ways(net, set)? {
            let mut d = net.edge_data(edge).ok_or(Issue::NoSuchEdge { edge })?;
            set_way(net, edge, &mut d, dir);
            ops.push(Op::Edge { id: edge, data: Some(d) });
            edges.push(edge);
        }
        self.way_lines(ops, edges)
    }

    /// T-3956: piece `edge`'s track running `dir` (0 a to b, 1 b to a) taken out of its double: the piece becomes
    /// single track running the other track's way, set as the player's (`TrackRec::way`), its ends joined to that
    /// track's side where they meet double track. Lines on the removed track take another way through their stops, as
    /// a way change sends them (`way_lines`). The kept track is drawn on the piece's centre line between its ends.
    pub(super) fn track_delete_plan(&mut self, set: &[(u32, u8)]) -> Result<(Op, Vec<(u32, Option<Vec<u32>>)>), Issue> {
        let net = &self.w.net;
        let (mut ops, mut edges) = (vec![], vec![]);
        for &(edge, dir) in set {
            let mut d = net.edge_data(edge).filter(|_| net.edge_ok(edge)).ok_or(Issue::NoSuchEdge { edge })?;
            if d.tracks.n() != 2 || d.crossover || dir > 1 || edges.contains(&edge) {
                return Err(Issue::Tracks { edge });
            }
            // the kept track keeps its record (its key); slot 0 is the left track looking a to b
            let kept = d.tracks.recs()[crate::track::compile::span_slot(2, net.right_hand, 1 - dir).unwrap_or(0) as usize].key;
            let way = if dir == 0 { 2 } else { 1 };
            d.tracks = d.tracks.keep_one(kept, way).ok_or(Issue::Tracks { edge })?;
            set_way(net, edge, &mut d, way);
            ops.push(Op::Edge { id: edge, data: Some(d) });
            edges.push(edge);
        }
        self.way_lines(ops, edges)
    }

    /// The edit `ops` (way changes on `edges`) and the lines it moves, each with its new path (None: it has none).
    #[allow(clippy::type_complexity)]
    fn way_lines(&mut self, mut ops: Vec<Op>, mut edges: Vec<u32>) -> Result<(Op, Vec<(u32, Option<Vec<u32>>)>), Issue> {
        let net = &self.w.net;
        let op = if ops.len() == 1 { ops.remove(0) } else { Op::Batch(ops) };
        let rail = |l: u32| net.line_ok(l) && net.line_bus.get(l as usize).map_or(true, |b| b.is_none()) && net.line_ferry.get(l as usize).map_or(true, |f| f.is_none());
        // lines whose return run goes round other one-way track may now go round this
        let mut hit: Vec<u32> = (0..net.line_count() as u32).filter(|&l| rail(l) && net.line_path(l).iter().any(|&p| edges.contains(&path_edge(p)))).collect();
        edges.sort_unstable();
        hit.extend(net.back_watch(&edges));
        hit.sort_unstable();
        hit.dedup();
        let lines: Vec<(u32, Vec<u32>, Vec<u32>, bool, Vec<(u32, u8)>)> = hit.iter().map(|&l| (l, net.line_stops(l).to_vec(), net.line_path(l).to_vec(), net.line_runs_once(l), net.line_ones(l).to_vec())).collect();
        let was: Vec<Option<Vec<u32>>> = lines.iter().map(|x| net.back_path(x.0)).collect();
        // T-3647: a line already broken loses nothing here, so it never refuses the edit (it was refusing every
        // switch in the game, the one that would mend it included); it runs again if the edit gives it a way
        let broken: Vec<bool> = lines.iter().map(|x| net.line_broken.get(x.0 as usize).copied().unwrap_or(false)).collect();
        let inv = self.w.sketch(op.clone(), false).map_err(|mut v| v.swap_remove(0))?;
        let net = &self.w.net;
        let mut rows = vec![];
        for (k, (l, stops, path, once, ones)) in lines.into_iter().enumerate() {
            let fwd_ok = path.iter().all(|&p| net.dir_ok(p));
            let new = if fwd_ok { Some(path.clone()) } else { net.route_hops(&stops, &ones).ok() };
            // (a loop the edit leaves no way back round runs one way, T-3835)
            let new = new.filter(|np| once || net.runs_once(l, &stops, np) || net.back_path_of(&stops, np, &ones).is_some());
            // T-3662: and it still passes every check a line does (a one-way station's place among its stops), or it
            // would go broken quietly: kept as it is, as the line is checked (its kept return too); rerouted, its
            // new path
            let new = new.filter(|np| if *np == path { net.check_line(l).is_ok() } else { net.check_route(l, &stops, np, once || net.runs_once(l, &stops, np)).is_ok() });
            if new.is_none() && broken[k] {
                continue;
            }
            let moved = match &new {
                Some(np) => *np != path || (!once && net.back_path_of(&stops, np, &ones) != was[k]),
                None => true,
            };
            if moved {
                rows.push((l, new));
            }
        }
        self.w.unsketch(inv);
        Ok((op, rows))
    }

    /// `oneway_plan` as the ops of one edit; `OneWayNoWay` names the first line with no other way.
    fn oneway_ops(&mut self, set: &[(u32, u8)]) -> Result<(Vec<Op>, usize), Issue> {
        let plan = self.oneway_plan(set)?;
        self.plan_ops(plan)
    }

    /// A way plan (`way_lines`) as the ops of one edit, refused with `OneWayNoWay` naming the first line it leaves
    /// with no way.
    #[allow(clippy::type_complexity)]
    pub(super) fn plan_ops(&mut self, (op, rows): (Op, Vec<(u32, Option<Vec<u32>>)>)) -> Result<(Vec<Op>, usize), Issue> {
        let mut ops = vec![op];
        for (l, path) in &rows {
            let Some(path) = path else { return Err(Issue::OneWayNoWay { line: *l }) };
            let mut ld = self.w.net.line_data(*l).ok_or(Issue::NoSuchLine { line: *l })?;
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
/// first asked wins. Refused (`Tracks`) for a way on anything but single track, as before.
pub(super) fn spread_ways(net: &crate::track::net::Network, set: &[(u32, u8)]) -> Result<Vec<(u32, u8)>, Issue> {
    let mut out: Vec<(u32, u8)> = vec![];
    let mut have = std::collections::HashSet::new();
    for &(edge, dir) in set {
        let d = net.edge_data(edge).filter(|_| net.edge_ok(edge)).ok_or(Issue::NoSuchEdge { edge })?;
        if dir > 3 || (dir != 0 && (d.tracks.n() != 1 || d.crossover)) {
            return Err(Issue::Tracks { edge });
        }
        if have.insert(edge) {
            out.push((edge, dir));
        }
    }
    for &(edge, dir) in set {
        if net.edge_tracks[edge as usize] != 1 || net.edge_crossover[edge as usize] {
            continue;
        }
        for (p, _, fwd) in net.track_trace(edge, 0) {
            if have.insert(p) {
                out.push((p, if fwd || dir == 0 || dir == 3 { dir } else { 3 - dir }));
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
            // T-4031: a loose end stays loose
            if net.join_applies(edge << 1 | end) && d.tracks.single_join(end as usize) != Join::Loose {
                let away = (dir == 1) == (end == 0);
                d.tracks.set_join(end as usize, crate::track::ways::join_for(away, net.right_hand));
            }
        }
    }
}

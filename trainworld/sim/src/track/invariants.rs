//! T-5477: runtime invariants, checked without panicking. Loud on 8800 and in dev builds (`wasm/invariants.rs`, the page's
//! `ui/InvariantPill.tsx`); a published build turns them on only with `?invariants=1`.
//!
//! - I0: no read of a dead derived id: `d_window` and `d_time` answer one with nothing and note it here.
//! - I1: every running rail line's stored cycle closes: run 0 then run 1, each step and both wraps pass `steps_on`.
//! - I2: every stored stop is where the train stands: a path entry arrives at its node, side and place, in stop order.
//! - I3: sampled placed rails stay within 1 cm, allowing a station's own edit, a direct neighbour's closing curve
//!   in that edit and linked-end following on unsplit pieces (E16).
//! - I4: preview equals edit: an edit after its own preview on the same world is refused or not alike, with the same
//!   issue kinds.
//!
//! I0, I3 and I4 are noted as they happen (`take_noted`); I1 and I2 are checked a line at a time (`line_breaks`).

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

use super::net::{face_blueprint, face_plan, path_dir, path_edge, Issue, Network, PathEntry, PlatformAt, Push, Spreads, StationData, Where, FACE_SIDES};
use super::runs::{exact_closed, run_ins, RunStop, Runs, EXACT_ONLY};
use super::world::Op;

/// I3: how far, ground m, a kept rail point may lie from every rail after an edit.
pub const RAIL_KEPT_M: f64 = 0.01;
/// I3: points per track of each piece sampled before an edit.
const SAMPLES: usize = 5;
/// What is held of the noted breaks before the page takes them; more are counted, not kept.
const NOTED_MAX: usize = 32;
/// No line or node.
pub const NONE: u32 = u32::MAX;

/// One broken invariant: its id (`I0`-`I4`), the line and node it is at (`NONE` where it has none), and what broke.
#[derive(Clone, Debug, PartialEq)]
pub struct Break {
    pub inv: &'static str,
    pub line: u32,
    pub node: u32,
    pub detail: String,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(cfg!(test)) };
    static NOTED: RefCell<Vec<Break>> = const { RefCell::new(Vec::new()) };
    static DROPPED: Cell<u32> = const { Cell::new(0) };
    static PREVIEW: RefCell<Option<Preview>> = const { RefCell::new(None) };
}

/// Whether the checks that cost an edit time (I3, I4) run: the clock worker turns them on for 8800 and dev builds.
pub fn on() -> bool {
    ON.with(Cell::get)
}

pub fn set_on(v: bool) {
    ON.with(|c| c.set(v));
    if !v {
        PREVIEW.with(|p| p.borrow_mut().take());
    }
}

/// Drops a preview `world` left, so a later world at its address is not checked against it.
#[cfg(test)]
pub(crate) fn forget_preview(world: usize) {
    PREVIEW.with(|p| {
        if p.borrow().as_ref().is_some_and(|pv| pv.world == world) {
            p.borrow_mut().take();
        }
    });
}

fn note(b: Break) {
    NOTED.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() < NOTED_MAX {
            n.push(b);
        } else {
            DROPPED.with(|d| d.set(d.get() + 1));
        }
    });
}

/// I0: derived id `d` was read after its track went (always noted: the hit path alone pays for it).
pub fn note_dead(d: u32) {
    let detail = format!("derived id {d} read after its track went");
    // (a run of reads of one dead id is one break)
    if !NOTED.with(|n| n.borrow().iter().any(|b| b.inv == "I0" && b.detail == detail)) {
        note(Break { inv: "I0", line: NONE, node: NONE, detail });
    }
}

/// The I0, I3 and I4 breaks noted since the last call, and how many more were not kept.
pub fn take_noted() -> (Vec<Break>, u32) {
    (NOTED.with(|n| std::mem::take(&mut *n.borrow_mut())), DROPPED.with(|d| d.replace(0)))
}

/// `breaks` as a JSON array of `{ inv, line, node, detail, name }` (`line`/`node` null where none; `name` the line's),
/// or "" for none.
pub fn breaks_json(breaks: &[Break], name: impl Fn(u32) -> String) -> String {
    if breaks.is_empty() {
        return String::new();
    }
    let num = |v: u32| if v == NONE { "null".to_string() } else { v.to_string() };
    let rows: Vec<String> = breaks
        .iter()
        .map(|b| {
            let nm = if b.line == NONE { String::new() } else { name(b.line) };
            format!(r#"{{"inv":"{}","line":{},"node":{},"detail":{},"name":{}}}"#, b.inv, num(b.line), num(b.node), json_str(&b.detail), json_str(&nm))
        })
        .collect();
    format!("[{}]", rows.join(","))
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Network {
    /// I1's rule, and `wasm/turns.rs`'s for a line's runs joining: the first step of `runs` joined end to end and
    /// closing onto the first entry that no train takes (`steps_on_at`), as its index into the joined entries.
    pub fn cycle_gap(&self, runs: &[&[PathEntry]]) -> Option<usize> {
        self.gap_with_ends(runs, &[])
    }

    pub(crate) fn legacy_turn(&self, a: PathEntry, b: PathEntry, ends: &[u32]) -> bool {
        let n = self.path_nodes(a).1;
        path_edge(a) == path_edge(b) && path_dir(a) != path_dir(b) && self.path_nodes(b).0 == n
            && (ends.contains(&n) || ends.iter().any(|&s| self.complex_of(s).contains(&n)))
    }

    fn gap_with_ends(&self, runs: &[&[PathEntry]], ends: &[u32]) -> Option<usize> {
        let all: Vec<PathEntry> = runs.iter().flat_map(|r| r.iter().copied()).collect();
        let n = all.len();
        (0..n).find(|&i| {
            let wrap = i + 1 == n;
            let joined = if wrap { self.steps_on(all[i], all[0]) } else { self.steps_on_at(&all, i + 1) };
            !joined && (ends.is_empty() || !(wrap || i + 1 == runs[0].len()) || !self.legacy_turn(all[i], all[(i + 1) % n], ends))
        })
    }

    /// Requires a nonempty outward path. A missing return strands an open line even if that path closes on itself.
    pub fn line_gap(&self, runs: &Runs, path: &[PathEntry], back: &[PathEntry], ends: &[u32]) -> Option<(usize, usize)> {
        let closed = exact_closed(&runs[0]);
        if !closed && back.is_empty() {
            return Some((0, path.len() - 1));
        }
        self.runs_gap(closed, [path, back], ends)
    }

    /// Shared by line_gap and cycle settling. Each lap closes onto itself for a loop (is_loop), else run 0 then
    /// run 1 make one cycle. Returns `(run, step)` of the first step no train takes (`steps_on`), or None.
    pub fn runs_gap(&self, is_loop: bool, paths: [&[PathEntry]; 2], ends: &[u32]) -> Option<(usize, usize)> {
        if is_loop {
            (0..2).find_map(|r| self.cycle_gap(&[paths[r]]).map(|k| (r, k)))
        } else {
            let n0 = paths[0].len();
            self.gap_with_ends(&paths, ends).map(|i| if i < n0 { (0, i) } else { (1, i - n0) })
        }
    }

    /// Whether I1 and I2 check line `l`: a live rail line running on its path (not broken, a bus or a ferry).
    pub fn invariant_line(&self, l: u32) -> bool {
        self.line_ok(l)
            && !self.line_broken.get(l as usize).copied().unwrap_or(true)
            && !self.is_bus(l)
            && !self.is_ferry(l)
            && !self.line_path(l).is_empty()
    }

    /// Whether some stored stop of line `l` stands nowhere its path or return run stops (an I2 break).
    pub fn stops_off_path(&self, l: u32) -> bool {
        self.invariant_line(l) && self.runs_off_path(self.line_runs(l), [self.line_path(l), &self.back_path(l).unwrap_or_default()], self.line_balloon(l))
    }

    /// I2 on `runs` run on `paths` (a line's runs as stored or as an edit settles them): whether some stop stands
    /// nowhere its run's path stops. False while a path names a dead piece (I1's break).
    pub fn runs_off_path(&self, runs: &Runs, paths: [&[PathEntry]; 2], balloon: bool) -> bool {
        self.dead_step(paths).is_none() && self.stop_gaps(runs, paths, balloon).iter().any(Option::is_some)
    }

    /// I1: the first step of `paths` naming a dead piece, as (run, step).
    fn dead_step(&self, paths: [&[PathEntry]; 2]) -> Option<(usize, usize)> {
        paths.iter().enumerate().find_map(|(r, path)| path.iter().position(|&p| !self.edge_ok(path_edge(p))).map(|k| (r, k)))
    }

    /// I2: each run's first stop off its path (`stop_gap`).
    fn stop_gaps(&self, runs: &Runs, paths: [&[PathEntry]; 2], balloon: bool) -> [Option<(usize, u32, String)>; 2] {
        let ins = run_ins(runs, paths, balloon);
        [0, 1].map(|r| self.stop_gap(&runs[r], paths[r], ins[r].map(|(_, p)| p), !runs[1 - r].is_empty()))
    }

    /// Line `l`'s I1 and I2 breaks (none for a line `invariant_line` leaves out).
    pub fn line_breaks(&self, l: u32) -> Vec<Break> {
        let mut out = vec![];
        if !self.invariant_line(l) {
            return out;
        }
        let back = self.back_path(l).unwrap_or_default();
        let paths: [&[PathEntry]; 2] = [self.line_path(l), &back];
        // (the step checks below read each entry's piece ends unchecked)
        if let Some((r, k)) = self.dead_step(paths) {
            let detail = format!("run {r} step {k} of {} names dead piece {}", paths[r].len(), path_edge(paths[r][k]));
            out.push(Break { inv: "I1", line: l, node: NONE, detail });
            return out;
        }
        let runs = self.line_runs(l);
        let gap = self.line_gap(runs, paths[0], paths[1], self.line_legacy_ends(l));
        if let Some((r, k)) = gap {
            let a = paths[r][k];
            let wrap = k + 1 == paths[r].len();
            let detail = format!("run {r} step {k} of {} at {} is no move, turn or stub turn{}", paths[r].len(), path_edge(a), if wrap { " (the wrap)" } else { "" });
            out.push(Break { inv: "I1", line: l, node: self.path_nodes(a).1, detail });
        }
        for (r, gap) in self.stop_gaps(runs, paths, self.line_balloon(l)).into_iter().enumerate() {
            if let Some((k, node, why)) = gap {
                out.push(Break { inv: "I2", line: l, node, detail: format!("run {r} stop {k}: {why}") });
            }
        }
        out
    }

    /// I2 for one run: the first stored stop no entry of `path` stands at (after the stops before it), as `settle_auto`
    /// settles them: index, node, why. `came_in`: the hop the train comes in on at the first stop (`run_ins`); `other`:
    /// the line has another run (with none routed in, where the first stop stands is unknown).
    fn stop_gap(&self, run: &[RunStop], path: &[PathEntry], came_in: Option<PathEntry>, other: bool) -> Option<(usize, u32, String)> {
        if run.len() < 2 || path.is_empty() {
            return None;
        }
        let s0 = run[0];
        let n0 = self.path_nodes(path[0]).0;
        if n0 != s0.node && n0 != s0.serves {
            return Some((0, s0.node, format!("the run leaves from node {n0}")));
        }
        let unknown = came_in.is_none() && !exact_closed(run) && other;
        if s0.side < EXACT_ONLY && !unknown {
            if let Some((side, place)) = self.start_stand(came_in, path) {
                if side != s0.side || (self.by_track(n0) && s0.place.is_some() && place != s0.place) {
                    return Some((0, s0.node, format!("stored side {} place {:?}, stands at side {side} place {place:?}", s0.side, s0.place)));
                }
            }
        }
        let stands = |s: &RunStop, p: PathEntry| {
            let arr = self.path_nodes(p).1;
            if arr != s.node && (s.is_pinned() || arr != s.serves) {
                return false;
            }
            if s.side >= EXACT_ONLY {
                return true;
            }
            let side = self.arrive_side(p);
            let place = || side.zip(self.entry_track(p)).and_then(|(sd, t)| self.arrive_place(arr, sd, t));
            side == Some(s.side) && (s.place.is_none() || !self.by_track(arr) || place() == s.place)
        };
        let mut at = 0usize;
        for (k, s) in run.iter().enumerate().skip(1) {
            let hit = if k + 1 == run.len() { stands(s, path[path.len() - 1]).then_some(path.len() - 1) } else { (at..path.len()).find(|&i| stands(s, path[i])) };
            match hit {
                Some(i) => at = i + 1,
                None => return Some((k, s.node, format!("no entry from {at} on arrives at node {} side {} place {:?}", s.node, s.side, s.place))),
            }
        }
        None
    }

    fn rail_points(&self, e: u32, spreads: &Spreads, out: &mut Vec<RailPoint>) {
        let len = self.edge_len[e as usize];
        for r in self.edge_recs[e as usize].recs() {
            let rail = self.rail(e, r.key);
            // Even spacing alone can miss a short platform on a long piece.
            let mids = track_pushes(spreads, e, r.key).map(|(_, p)| (p.s[0] + p.s[1]) / 2.0);
            for s in (1..=SAMPLES).map(|j| len * j as f64 / (SAMPLES + 1) as f64).chain(mids) {
                let (x, y, th) = rail.pos_at(s);
                let shares = shares_at(spreads, e, r.key, &rail, s);
                out.push(RailPoint { edge: e, key: r.key, s, at: [x, y], th, shares, moved: rail.off_at(s) - rail.laid_at(s), ramps: end_ramps(self, e, r.key, s) });
            }
        }
    }

    pub(crate) fn live_track(&self, e: u32, key: u8) -> Option<(u32, u8)> {
        (self.live_piece(e) && self.edge_recs.get(e as usize)?.slot_of(key).is_some()).then_some((e, key))
    }

    /// I3: gap in ground m to the point's own rail if within tolerance, otherwise to the nearest rail on `pieces`.
    pub(crate) fn rail_gap(&self, at: [f64; 2], own: Option<(u32, u8)>, pieces: &[u32], tolerance_m: f64) -> f64 {
        let k = self.k_at(at[1]);
        let distance = |e, key, s| {
            let (x, y, _) = self.track_pos_at(e, key, s);
            (x - at[0]).hypot(y - at[1]) / k
        };
        if let Some((e, key)) = own {
            let gap = distance(e, key, self.project(e, at[0], at[1]).0);
            if !gap.is_finite() || gap <= tolerance_m {
                return gap;
            }
        }
        let mut best = f64::INFINITY;
        for &p in pieces {
            let (s, _) = self.project(p, at[0], at[1]);
            for r in self.edge_recs[p as usize].recs() {
                let gap = distance(p, r.key, s);
                if !gap.is_finite() {
                    return gap;
                }
                best = best.min(gap);
            }
        }
        best
    }

    fn live_piece(&self, e: u32) -> bool {
        self.edge_ok(e) && !self.edge_pieces(e).is_empty()
    }

    /// I3: the pieces an edit may move the rails of: those `op` names, those at the nodes it names, and those meeting
    /// either at an end.
    fn op_pieces(&self, op: &Op, stations: &mut BTreeMap<u32, Option<StationData>>) -> Vec<u32> {
        let (mut edges, mut nodes) = (vec![], vec![]);
        op_names(self, op, &mut edges, &mut nodes, stations);
        for &e in &edges {
            if self.edge_ok(e) {
                nodes.extend([self.edge_a[e as usize], self.edge_b[e as usize]]);
            }
        }
        for &n in &nodes {
            if let Some(p) = self.node_ports.get(n as usize).filter(|_| self.node_ok(n)) {
                edges.extend(p.ends().iter().map(|c| c >> 1));
            }
        }
        edges.retain(|&e| self.live_piece(e));
        if !edges.is_empty() {
            let spreads = self.spread_all();
            let owners = owners_on(&spreads, &edges);
            for owner in owners {
                edges.extend(self.stored_spread(owner).iter().map(|p| p.piece).filter(|&e| self.live_piece(e)));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        edges
    }
}

/// The pieces and nodes `op` sets, removes or splits.
fn op_names(net: &Network, op: &Op, edges: &mut Vec<u32>, nodes: &mut Vec<u32>, stations: &mut BTreeMap<u32, Option<StationData>>) {
    match op {
        Op::Batch(v) => v.iter().for_each(|o| op_names(net, o, edges, nodes, stations)),
        Op::Edge { id, .. } | Op::DeleteEdge { id } => edges.push(*id),
        Op::Split { edge, .. } => edges.push(*edge),
        Op::Node { id, .. } => nodes.push(*id),
        Op::Conns { node, .. } => nodes.push(*node),
        Op::Station { node, data } => {
            nodes.push(*node);
            edges.extend(net.node_platforms(*node).filter_map(|(_, p)| p.at()).map(|PlatformAt::On { piece, .. }| piece));
            edges.extend(platform_pieces(data));
            edges.extend(net.stored_spread(net.spread_node(*node)).iter().map(|p| p.piece));
            stations.insert(*node, data.clone().filter(|d| d.platform > 0));
        }
        Op::Spread { node, pushes } => {
            nodes.push(*node);
            edges.extend(pushes.iter().chain(net.stored_spread(*node)).map(|p| p.piece));
        }
        _ => {}
    }
}

fn moves_rails(op: &Op) -> bool {
    match op {
        Op::Batch(v) => v.iter().any(moves_rails),
        Op::MovePlan(_) => true,
        _ => false,
    }
}

/// I3: the parts `op`'s splits cut each piece they split into. A point's rail is checked on the part holding it, so a
/// part the batch rewrites keeps its rails too, and one it drops or takes the track off took them with it (E3).
fn split_parts(op: &Op) -> Vec<(u32, Vec<u32>)> {
    fn walk(op: &Op, out: &mut Vec<(u32, Vec<u32>)>) {
        match op {
            Op::Batch(v) => v.iter().for_each(|o| walk(o, out)),
            Op::Split { edge, new_edge, .. } => {
                let i = out.iter().position(|x| x.1.contains(edge)).unwrap_or_else(|| {
                    out.push((*edge, vec![*edge]));
                    out.len() - 1
                });
                out[i].1.push(*new_edge);
            }
            _ => {}
        }
    }
    let mut out = vec![];
    walk(op, &mut out);
    out
}

/// I3: a piece's endpoints and interior vertices (a piece whose endpoints or PIs moved was reshaped on purpose).
fn piece_shape(net: &Network, e: u32) -> Vec<[f64; 2]> {
    let (a, b) = (net.edge_a[e as usize] as usize, net.edge_b[e as usize] as usize);
    let mut v = Vec::with_capacity(net.edge_vert(e).len() + 2);
    v.push([net.node_x[a], net.node_y[a]]);
    v.extend_from_slice(net.edge_vert(e));
    v.push([net.node_x[b], net.node_y[b]]);
    v
}

#[derive(Debug)]
struct RailPoint {
    edge: u32,
    key: u8,
    /// Its chainage along `edge`, m.
    s: f64,
    at: [f64; 2],
    /// The piece's heading there, rad.
    th: f64,
    shares: BTreeMap<u32, Share>,
    /// How far station spreads (E1) and linked-end following (E16) moved it aside there, ground m, left looking a to b (`Rail::off_at - Rail::laid_at`).
    moved: f64,
    ramps: [f64; 2],
}

fn end_ramps(net: &Network, e: u32, key: u8, s: f64) -> [f64; 2] {
    let mut ramps = [0.0; 2];
    for rec in net.edge_recs[e as usize].eases().iter().filter(|r| r.key == key && r.holds(s)) {
        for (w, value) in ramps.iter_mut().enumerate() {
            let end = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
            if rec.holds(end) {
                let mut one = rec.clone();
                one.d[1 - w] = 0;
                *value += one.value(s);
            }
        }
    }
    ramps
}

fn owners_on<'a>(spreads: &Spreads, pieces: impl IntoIterator<Item = &'a u32>) -> BTreeSet<u32> {
    pieces.into_iter().flat_map(|&e| spreads.on(e)).map(|&i| spreads.pushes[i].0).collect()
}

fn track_pushes(spreads: &Spreads, e: u32, key: u8) -> impl Iterator<Item = &(u32, Push)> {
    spreads.on(e).iter().map(|&i| &spreads.pushes[i]).filter(move |(_, p)| p.key == key)
}

#[derive(Default, Debug)]
struct Share {
    push: f64,
    flat: bool,
    reaches: bool,
}

fn shares_at(spreads: &Spreads, e: u32, key: u8, rail: &super::drawn::Rail<'_>, s: f64) -> BTreeMap<u32, Share> {
    // A curve can continue onto a piece whose start lies beyond the flat span's midpoint.
    let s = s.clamp(0.0, rail.len());
    let mut shares = BTreeMap::new();
    let total = rail.push_at(s);
    for &(owner, p) in track_pushes(spreads, e, key) {
        let share = shares.entry(owner).or_insert_with(|| Share { push: total - rail.push_excluding(s, &[owner]), ..Share::default() });
        share.flat |= p.s[0] <= s && s <= p.s[1];
        share.reaches |= p.s[0] - p.l[0] <= s && s <= p.s[1] + p.l[1];
    }
    shares
}

fn platform_pieces(data: &Option<StationData>) -> impl Iterator<Item = u32> + '_ {
    data.iter().flat_map(|d| d.at.all()).map(|&PlatformAt::On { piece, .. }| piece)
}

struct StationEdit {
    node: u32,
    owner: Option<u32>,
    old: Option<StationData>,
    new: Option<StationData>,
}

fn own_station_edit(edit: &StationEdit, root: impl Fn(u32) -> u32, kept: impl Fn(u32, u8) -> bool) -> bool {
    let (Some(old), Some(new)) = (&edit.old, &edit.new) else {
        return edit.old.is_some() != edit.new.is_some();
    };
    if old.platform != new.platform || old.one != new.one || old.built != new.built || (new.id.is_some() && new.id != old.id) {
        return true;
    }
    let sides = |f| (f & FACE_SIDES, face_plan(f), face_blueprint(f));
    let changed = |a: &StationData, b: &StationData| {
        a.at.all().any(|&PlatformAt::On { piece, key, along, face }| {
            kept(piece, key) && !b.at.all().any(|&PlatformAt::On { piece: q, key: k, along: at, face: f }| {
                // A split changes the origin of chainage on the new part.
                root(piece) == root(q) && key == k && sides(face) == sides(f) && (piece != q || match (along, at) {
                    (Where::Mid(x), Where::Mid(y)) => (x * 1000.0).round() == (y * 1000.0).round(),
                    _ => along == at,
                })
            })
        })
    };
    changed(old, new) || changed(new, old)
}

/// I4: a preview's op, the world it ran on and how it went.
struct Preview {
    world: usize,
    print: u64,
    rev: (usize, usize),
    kinds: Option<Vec<String>>,
}

/// I4: an outcome's issue kinds, sorted (None: it went ahead).
fn kinds_of<T>(r: &Result<T, Vec<Issue>>) -> Option<Vec<String>> {
    let e = r.as_ref().err()?;
    let mut k: Vec<String> = e.iter().map(|i| format!("{i:?}").split([' ', '{', '(']).next().unwrap_or("").to_string()).collect();
    k.sort_unstable();
    k.dedup();
    Some(k)
}

/// What `TrackWorld::apply_checked_inner` keeps of the world before an edit for I3 and I4 (only while the checks are
/// on); `after` checks the edit against it.
pub struct EditProbe {
    world: usize,
    print: u64,
    rev: (usize, usize),
    trial: bool,
    pieces: Vec<u32>,
    verts: Vec<Vec<[f64; 2]>>,
    points: Vec<RailPoint>,
    splits: Vec<(u32, Vec<u32>)>,
    stations: Vec<StationEdit>,
    pushes: BTreeMap<u32, Vec<Push>>,
}

impl EditProbe {
    /// `world`: the world's address; `rev`: what tells one state of it from another between a preview and its edit
    /// (the undo and redo depths).
    pub fn before(net: &Network, op: &Op, trial: bool, rev: (usize, usize), world: usize) -> Option<Self> {
        if !on() {
            return None;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{op:?}").hash(&mut h);
        let mut stations = BTreeMap::new();
        let pieces = if moves_rails(op) { vec![] } else { net.op_pieces(op, &mut stations) };
        let stations = stations.into_iter().map(|(node, new)| {
            let mut old = net.station_data(node);
            let owner = old.as_mut().map(|d| {
                d.id = net.station_of(node);
                net.stored_spread_group(node).0
            });
            StationEdit { node, owner, old, new }
        }).collect();
        let mut points = vec![];
        let mut pushes = BTreeMap::new();
        if !pieces.is_empty() {
            let spreads = net.spread_all();
            for &e in &pieces {
                net.rail_points(e, &spreads, &mut points);
            }
            for owner in owners_on(&spreads, &pieces) {
                pushes.insert(owner, net.stored_spread(owner).to_vec());
            }
        }
        let verts = pieces.iter().map(|&e| piece_shape(net, e)).collect();
        let splits = split_parts(op);
        Some(Self { world, print: h.finish(), rev, trial, pieces, verts, points, splits, stations, pushes })
    }

    /// I3 on the edit as applied (`touched`: the pieces it set or derived again), I6 at the end nodes of `touched`,
    /// and I4 on how it went.
    pub fn after<T>(self, net: &Network, r: &Result<T, Vec<Issue>>, touched: &[u32]) {
        if r.is_ok() {
            if !self.points.is_empty() {
                self.rails_kept(net, touched);
            }
            let mut nodes: Vec<u32> = touched
                .iter()
                .filter(|&&e| net.edge_ok(e))
                .flat_map(|&e| [net.edge_a[e as usize], net.edge_b[e as usize]])
                .collect();
            nodes.sort_unstable();
            nodes.dedup();
            for n in nodes {
                let bad = net.off_track_pairs(n);
                if !bad.is_empty() {
                    note(Break { inv: "I6", line: NONE, node: n, detail: format!("off-track pairs {bad:?}") });
                }
                if net.node_ok(n) && net.node_ports[n as usize].n >= 2 {
                    if net.node_ends(n).iter().any(|x| x.at.id == 0) {
                        note(Break { inv: "I6", line: NONE, node: n, detail: "unstored track end id at joint".into() });
                    }
                    let multi = net.non_meeting_multi_joins(n);
                    if !multi.is_empty() {
                        note(Break { inv: "I6", line: NONE, node: n, detail: format!("non-meeting multi-joins {multi:?}") });
                    }
                }
            }
        }
        let kinds = kinds_of(r);
        if self.trial {
            PREVIEW.with(|p| *p.borrow_mut() = Some(Preview { world: self.world, print: self.print, rev: self.rev, kinds }));
            return;
        }
        let Some(p) = PREVIEW.with(|p| p.borrow_mut().take()) else { return };
        if p.world == self.world && p.print == self.print && p.rev == self.rev && p.kinds != kinds {
            let say = |k: &Option<Vec<String>>| k.as_ref().map_or("went ahead".to_string(), |k| format!("refused {}", k.join(", ")));
            note(Break { inv: "I4", line: NONE, node: NONE, detail: format!("preview {}, edit {}", say(&p.kinds), say(&kinds)) });
        }
    }

    fn station_owners(&self, net: &Network, spreads: &Spreads) -> (BTreeSet<u32>, BTreeSet<u32>) {
        let mut own = BTreeSet::new();
        let mut pieces = BTreeSet::new();
        let root = |e| self.splits.iter().find(|(_, parts)| parts.contains(&e)).map_or(e, |x| x.0);
        let kept = |e, key| {
            self.points.iter().any(|p| p.edge == root(e) && p.key == key)
                && (net.live_track(e, key).is_some() || self.splits.iter().any(|(old, parts)| {
                    *old == e && parts.iter().any(|&q| net.live_track(q, key).is_some())
                }))
        };
        for edit in &self.stations {
            if own_station_edit(edit, root, kept) {
                own.extend(edit.owner);
                if net.station_of(edit.node).is_some() {
                    own.insert(net.stored_spread_group(edit.node).0);
                }
                pieces.extend(platform_pieces(&edit.old).chain(platform_pieces(&edit.new)));
            }
        }
        for &owner in &own {
            pieces.extend(self.pushes.get(&owner).into_iter().flatten().chain(net.stored_spread(owner)).map(|p| p.piece));
        }
        // Only the edited owners' pieces seed the search. A neighbour cannot bring in another neighbour.
        let mut neighbours = owners_on(spreads, &pieces);
        for (&owner, pushes) in &self.pushes {
            if pushes.iter().any(|p| pieces.contains(&p.piece)) {
                neighbours.insert(owner);
            }
        }
        (own, neighbours)
    }

    fn rails_kept(&self, net: &Network, touched: &[u32]) {
        // (a piece reshaped or removed moved its rails on purpose; one split keeps them on its parts)
        let kept: Vec<u32> = self
            .pieces
            .iter()
            .zip(&self.verts)
            .filter(|&(&e, v)| self.splits.iter().any(|x| x.0 == e) || (net.live_piece(e) && piece_shape(net, e) == *v))
            .map(|(&e, _)| e)
            .collect();
        let parts = self.splits.iter().flat_map(|x| x.1.iter().copied());
        let mut near: Vec<u32> = self.pieces.iter().chain(touched).copied().chain(parts).filter(|&e| net.live_piece(e)).collect();
        near.sort_unstable();
        near.dedup();
        let spreads = net.spread_all();
        let (edited, neighbours) = self.station_owners(net, &spreads);
        let mut changes = BTreeMap::new();
        for &owner in &edited {
            let before = self.pushes.get(&owner).into_iter().flatten().map(|p| (p, -1.0));
            let after = net.stored_spread(owner).iter().map(|p| (p, 1.0));
            for (p, sign) in before.chain(after).filter(|(p, _)| net.live_piece(p.piece)) {
                let len = net.edge_len[p.piece as usize];
                for (w, s) in [0.0, len].into_iter().enumerate() {
                    let node = net.end_node(p.piece, w as u32);
                    *changes.entry((node, owner, p.piece, p.key)).or_insert(0.0) += sign * super::net::push_at(p, s, len);
                }
            }
        }
        let moved_nodes: BTreeSet<_> = changes.into_iter().filter(|(_, d)| *d != 0.0).map(|((n, ..), _)| n).collect();
        for p in &self.points {
            // (on a split piece, the part holding the point and its chainage there are read from where the split put its
            // node, which may lie off the asked chainage: the live part nearest the point)
            let split = self.splits.iter().find(|x| x.0 == p.edge);
            let (part, s) = match split {
                None => (p.edge, p.s),
                Some(x) => {
                    let near_part = x.1.iter().filter(|&&q| net.live_piece(q)).map(|&q| (q, net.project(q, p.at[0], p.at[1]))).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1));
                    let Some((q, (s, _))) = near_part else { continue };
                    // (a point past that part's end lay on a part the edit dropped)
                    if (s <= 1e-6 || s >= net.edge_len[q as usize] - 1e-6) && x.1.iter().any(|&r| !net.live_piece(r)) {
                        continue;
                    }
                    (q, s)
                }
            };
            // (a track taken off a piece kept, or off the part of a split piece holding the point, took its rail with it)
            let own = net.live_track(part, p.key);
            if !kept.contains(&p.edge) || own.is_none() {
                continue;
            }
            let rail = net.rail(part, p.key);
            let now = shares_at(&spreads, part, p.key, &rail, s);
            let mut delta = 0.0;
            let mut culprit = None;
            let zero = Share::default();
            for &owner in p.shares.keys().chain(now.keys().filter(|k| !p.shares.contains_key(k))) {
                let before = p.shares.get(&owner).unwrap_or(&zero);
                let after = now.get(&owner).unwrap_or(&zero);
                let change = after.push - before.push;
                // Opening a seam can shorten the flat span. Only the common flat must stay put.
                let curve = neighbours.contains(&owner) && (before.reaches || after.reaches) && !(before.flat && after.flat);
                if edited.contains(&owner) || curve {
                    delta += change;
                } else if change != 0.0 {
                    culprit = Some(owner);
                }
                if split.is_none() {
                    delta -= change;
                }
            }
            // E16 follows a joined track, but a split must preserve the ramp itself.
            if split.is_none() {
                delta += rail.off_at(s) - rail.laid_at(s) - p.moved;
                if !moved_nodes.is_empty() {
                    for (w, ramp) in end_ramps(net, part, p.key, s).into_iter().enumerate() {
                        if moved_nodes.contains(&net.end_node(part, w as u32)) {
                            delta += ramp - p.ramps[w];
                        }
                    }
                }
            }
            let o = delta * net.k_at(p.at[1]);
            let gap = net.rail_gap([p.at[0] - p.th.sin() * o, p.at[1] + p.th.cos() * o], own, &near, RAIL_KEPT_M);
            if !gap.is_finite() || gap > RAIL_KEPT_M {
                let change = if gap.is_finite() {
                    format!("piece {} track {} rail moved {:.1} cm", p.edge, p.key, gap * 100.0)
                } else {
                    format!("a rail position is not finite while checking piece {} track {}", p.edge, p.key)
                };
                let station = culprit.map_or_else(String::new, |n| format!(" by station {n}"));
                let detail = format!("{change}{station} at ({:.1}, {:.1}){}", p.at[0], p.at[1], if self.trial { " (preview)" } else { "" });
                note(Break { inv: "I3", line: NONE, node: net.edge_a.get(p.edge as usize).copied().unwrap_or(NONE), detail });
                return;
            }
        }
    }
}

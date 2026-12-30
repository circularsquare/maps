//! T-5477: runtime invariants, checked without panicking. Loud on 8800 and in dev builds (`wasm/invariants.rs`, the page's
//! `ui/InvariantPill.tsx`); a published build turns them on only with `?invariants=1`.
//!
//! - I0: no read of a dead derived id: `d_window` and `d_time` answer one with nothing and note it here.
//! - I1: every running rail line's stored cycle closes: run 0 then run 1, each step and both wraps pass `steps_on`,
//!   and no rail line's stored path names a gone track.
//! - I2: every stored stop is where the train stands: a path entry arrives at its node, side and place, in stop order.
//! - I3: sampled placed rails stay within 1 cm, allowing a station's own edit, a direct neighbour's closing curve
//!   in that edit and the end ramps where those pushes changed. A piece the edit gives no new heights keeps its
//!   levels, and on its ramps its rails' height (5 cm).
//! - I4: preview equals edit: an edit after its own preview on the same world is refused or not alike, with the same
//!   issue kinds.
//! - I6: a joint's stored track pairs meet on the track, and rails that meet are joined.
//! - I7: a piece's ramps are in order, inside it, and end at its b node's level (`heights::broken`).
//! - I8: on a piece a station pushes tracks of, each rail runs straight on to the piece's ends, and past a push that stops
//!   inside it with no curve (`push_end_breaks`).
//!
//! I0, I3, I4, I6, I7 and I8 are noted as they happen (`take_noted`); I1 and I2 are checked a line at a time
//! (`line_breaks`). I8 also reads every pushed piece once when a game opens, and lets
//! old platforms that fill their piece through there.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

use super::ends::LEAD_M;
use super::geom::{self, Lv};
use super::heights;
use super::net::{add_part, path_edge, split_parts, Issue, Network, PathEntry, PlatformAt, Push, Spreads, StationData, StationEdit};
use super::runs::{exact_closed, RunStop, Runs, EXACT_ONLY};
use super::world::{Op, TrackRemap};

/// I3: how far, ground m, a kept rail point may lie from every rail after an edit.
pub const RAIL_KEPT_M: f64 = 0.01;
/// I3: how far, m of height, a kept rail may move at a place: 5 cm. Not metres along the piece: a cut measures a
/// curve's parts a little differently, so a ramp slides by more than anyone can see in its height.
pub const HEIGHT_KEPT_M: f64 = 0.05;
/// I8: how far inside a piece's end its rails are read, past the drift a push's stored end is allowed (`reaches_end`), m.
const END_INSIDE_M: f64 = 0.1;
/// I8: how far a rail may shift between there and the end, or over the place a push stops, ground m.
const END_JUMP_M: f64 = 0.5;
/// I8: how near its own station's platform end a push stops there, m.
const PLATFORM_END_M: f64 = 0.1;
/// I3: points per track of each piece sampled before an edit.
const SAMPLES: usize = 5;
/// What is held of the noted breaks before the page takes them; more are counted, not kept.
const NOTED_MAX: usize = 32;
/// No line or node.
pub const NONE: u32 = u32::MAX;

/// One broken invariant: its id (`I0`-`I8`), the line and node it is at (`NONE` where it has none), and what broke.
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

/// I8 on the pieces an edit may have moved the rails of (`Derived::rails`).
pub(crate) fn note_push_ends(net: &Network, rails: &[u32]) {
    net.push_end_breaks(rails.iter().copied(), false).into_iter().chain(net.push_join_breaks(rails)).for_each(note);
}

/// The breaks noted since the last call, and how many more were not kept.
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
        let all: Vec<PathEntry> = runs.iter().flat_map(|r| r.iter().copied()).collect();
        let n = all.len();
        (0..n).find(|&i| {
            let joined = if i + 1 == n { self.steps_on(all[i], all[0]) } else { self.steps_on_at(&all, i + 1) };
            !joined
        })
    }

    /// Requires a nonempty outward path. A missing return strands an open line even if that path closes on itself.
    pub fn line_gap(&self, runs: &Runs, path: &[PathEntry], back: &[PathEntry]) -> Option<(usize, usize)> {
        self.line_gap_with_source(runs, path, back).map(|(step, _)| step)
    }

    /// The last outward entry only stands in for the gap when the return is missing.
    pub(super) fn line_gap_with_source(&self, runs: &Runs, path: &[PathEntry], back: &[PathEntry]) -> Option<((usize, usize), bool)> {
        let closed = exact_closed(&runs[0]);
        if !closed && back.is_empty() {
            return Some(((0, path.len() - 1), true));
        }
        self.runs_gap(closed, [path, back]).map(|step| (step, false))
    }

    /// Shared by line_gap and cycle settling. Each lap closes onto itself for a loop (is_loop), else run 0 then
    /// run 1 make one cycle. Returns `(run, step)` of the first step no train takes (`steps_on`), or None.
    pub fn runs_gap(&self, is_loop: bool, paths: [&[PathEntry]; 2]) -> Option<(usize, usize)> {
        if is_loop {
            (0..2).find_map(|r| self.cycle_gap(&[paths[r]]).map(|k| (r, k)))
        } else {
            let n0 = paths[0].len();
            self.cycle_gap(&paths).map(|i| if i < n0 { (0, i) } else { (1, i - n0) })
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
        self.invariant_line(l) && self.runs_off_path(self.line_runs(l), [self.line_path(l), &self.back_path(l).unwrap_or_default()])
    }

    /// I2 on `runs` run on `paths` (a line's runs as stored or as an edit settles them): whether some stop stands
    /// nowhere its run's path stops. False while a path names a dead piece (I1's break).
    pub fn runs_off_path(&self, runs: &Runs, paths: [&[PathEntry]; 2]) -> bool {
        self.gone_entry(paths).is_none() && self.stop_gaps(runs, paths).iter().any(Option::is_some)
    }

    /// I1: the first entry of `paths` whose piece is dead or whose track key is gone from its piece, as (run, step).
    pub(crate) fn gone_entry(&self, paths: [&[PathEntry]; 2]) -> Option<(usize, usize)> {
        paths.iter().enumerate().find_map(|(r, path)| {
            path.iter().position(|&p| self.span_of(p).slot.is_none()).map(|k| (r, k))
        })
    }

    /// I2: each run's first stop off its path (`stop_gap`).
    fn stop_gaps(&self, runs: &Runs, paths: [&[PathEntry]; 2]) -> [Option<(usize, u32, String)>; 2] {
        [0, 1].map(|r| self.stop_gap(&runs[r], paths[r], paths[1 - r].last().copied(), !runs[1 - r].is_empty()))
    }

    /// Line `l`'s I1 and I2 breaks (for a broken rail line, only the I1 gone-track check).
    pub fn line_breaks(&self, l: u32) -> Vec<Break> {
        let mut out = vec![];
        if !self.line_ok(l) || self.is_bus(l) || self.is_ferry(l) {
            return out;
        }
        let stored_back: &[PathEntry] = self.line_back.get(l as usize).and_then(Option::as_ref).map_or(&[], |b| &b.path);
        let stored = [self.line_path(l), stored_back];
        // (the step checks below read each entry's piece ends unchecked)
        if let Some((r, k)) = self.gone_entry(stored) {
            let e = path_edge(stored[r][k]);
            let what = if self.edge_ok(e) { "gone track on piece" } else { "dead piece" };
            let detail = format!("run {r} step {k} of {} names {what} {e}", stored[r].len());
            out.push(Break { inv: "I1", line: l, node: NONE, detail });
            return out;
        }
        if !self.invariant_line(l) {
            return out;
        }
        let back = self.back_path(l).unwrap_or_default();
        let paths: [&[PathEntry]; 2] = [self.line_path(l), &back];
        let runs = self.line_runs(l);
        let gap = self.line_gap(runs, paths[0], paths[1]);
        if let Some((r, k)) = gap {
            let a = paths[r][k];
            let wrap = k + 1 == paths[r].len();
            let detail = format!("run {r} step {k} of {} at {} is no move, turn or stub turn{}", paths[r].len(), path_edge(a), if wrap { " (the wrap)" } else { "" });
            out.push(Break { inv: "I1", line: l, node: self.path_nodes(a).1, detail });
        }
        for (r, gap) in self.stop_gaps(runs, paths).into_iter().enumerate() {
            if let Some((k, node, why)) = gap {
                out.push(Break { inv: "I2", line: l, node, detail: format!("run {r} stop {k}: {why}") });
            }
        }
        out
    }

    /// I2 for one run: the first stored stop no entry of `path` stands at (after the stops before it), as `settle_auto`
    /// settles them: index, node, why. `came_in`: the hop the train comes in on at an open line's first stop; `other`:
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
        // (a loop's lap starts at its closing stop, looked at below as trains arrive there)
        let known = !exact_closed(run) && (came_in.is_some() || !other);
        if s0.side < EXACT_ONLY && known {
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

    /// I8's breaks on those of `pieces` a station pushes tracks of. As a game opens (`opening`), a push that stops where the
    /// station's own platform does is none: older versions laid platforms that leave their piece no room to close up.
    pub fn push_end_breaks(&self, pieces: impl IntoIterator<Item = u32>, opening: bool) -> Vec<Break> {
        let spreads = self.spread_all();
        let mut out = vec![];
        for e in pieces.into_iter().filter(|e| spreads.pieces.contains(e)) {
            let len = self.edge_len[e as usize];
            for r in self.edge_recs[e as usize].recs() {
                let rail = self.rail(e, r.key);
                for (w, end, inside) in [(0, 0.0, END_INSIDE_M), (1, len, len - END_INSIDE_M)] {
                    let jump = rail.off_at(end).gap(rail.off_at(inside)).abs();
                    if jump >= END_JUMP_M {
                        out.push(Break { inv: "I8", line: NONE, node: self.end_node(e, w), detail: format!("piece {e} track {} shifts {jump:.2} m at its end", r.key) });
                    }
                }
                for (o, p) in track_pushes(&spreads, e, r.key) {
                    for (w, s) in (0..2).filter(|&w| p.l[w] <= 0.0).map(|w| (w, p.s[w])).filter(|x| (END_INSIDE_M..len - END_INSIDE_M).contains(&x.1)) {
                        let jump = rail.off_at(s - END_INSIDE_M).gap(rail.off_at(s + END_INSIDE_M)).abs();
                        let at_platform = || self.platform_spans(*o, true).iter().any(|&(on, _, lo, hi)| on == e && ([lo, hi][w] - s).abs() <= PLATFORM_END_M);
                        if jump >= END_JUMP_M && !(opening && at_platform()) {
                            out.push(Break { inv: "I8", line: NONE, node: *o, detail: format!("piece {e} track {} shifts {jump:.2} m at {s:.0} m", r.key) });
                        }
                    }
                }
            }
        }
        out
    }

    /// I8's breaks at the joins of those of `pieces` a station pushes tracks of: two pieces of 2+ tracks, joined and apart.
    /// Not looked at as a game opens: a join a save has apart is mended by the next edit there (`stale_ends`).
    pub fn push_join_breaks(&self, pieces: &[u32]) -> Vec<Break> {
        let spreads = self.spread_all();
        let nodes: std::collections::BTreeSet<u32> = pieces.iter().filter(|e| spreads.pieces.contains(e)).flat_map(|&e| {
            let planned = self.edge_recs[e as usize].blueprint_nodes().iter().map(|b| b.node);
            [self.end_node(e, 0), self.end_node(e, 1)].into_iter().chain(planned)
        }).collect();
        let joins: Vec<[u32; 3]> = nodes.into_iter().flat_map(|n| self.conns_at(n).iter().map(move |&(a, b)| [n, a, b])).collect();
        self.unmet_joins(&joins, LEAD_M).into_iter().map(|([node, ..], [a, b], _)| {
            let gap = self.rail_gap_at_join(node, [a, b]);
            Break { inv: "I8", line: NONE, node, detail: format!("piece {} track {} and piece {} track {} are joined {gap:.2} m apart", a.0 >> 1, a.1, b.0 >> 1, b.1) }
        }).collect()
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
                out.push(RailPoint { edge: e, key: r.key, s, at: [x, y], th, shares, ramps: end_ramps(self, e, r.key, s) });
            }
        }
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
            let owners = spreads.owners_on(&edges);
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
            stations.insert(*node, data.clone());
        }
        Op::Spread { node, pushes } => {
            nodes.push(*node);
            edges.extend(pushes.iter().chain(net.stored_spread(*node)).map(|p| p.piece));
        }
        _ => {}
    }
}

/// The pieces `op` leaves deleted.
fn op_deletes(op: &Op, gone: &mut BTreeSet<u32>) {
    match op {
        Op::Batch(v) => v.iter().for_each(|o| op_deletes(o, gone)),
        Op::DeleteEdge { id } | Op::Edge { id, data: None } => {
            gone.insert(*id);
        }
        Op::Edge { id, .. } => {
            gone.remove(id);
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

/// I3: a piece whose ends or length changed was reshaped on purpose.
#[derive(PartialEq)]
struct Shape {
    ends: [[f64; 2]; 2],
    len: f64,
}

fn piece_shape(net: &Network, e: u32) -> Shape {
    Shape { ends: [0, 1].map(|w| net.line_end(e, w).into()), len: net.edge_len[e as usize] }
}

/// I3: a piece's level at its a end, the levels its ramps go to, and the ground points and heights along each ramp.
struct Heights {
    level: Lv,
    to: Vec<Lv>,
    at: Vec<([f64; 2], f64)>,
}

fn piece_heights(net: &Network, e: u32) -> Heights {
    let ramps = net.laid_ramps(e);
    // (quarters too: a ramp laid shorter about its own middle keeps its height at both ends and the middle)
    let along = ramps.iter().flat_map(|r| {
        let (s0, s1) = r.span();
        [0.0, 0.25, 0.5, 0.75, 1.0].map(|k| s0 + (s1 - s0) * k)
    });
    let at = along.map(|s| {
        let (x, y, _) = geom::pos_at(net.edge_pieces(e), s);
        ([x, y], geom::height_at(net.edge_vert(e), s))
    });
    Heights { level: net.node_level[net.edge_a[e as usize] as usize], to: ramps.iter().map(|r| r.to).collect(), at: at.collect() }
}

/// I3: the heights of each of `pieces`, or None where `op` changes them on purpose: it hands the piece other ramps
/// (or any for a part it cuts the piece into), or another level to a node at its end.
fn heights_before(net: &Network, op: &Op, pieces: &[u32], splits: &[(u32, Vec<u32>)]) -> Vec<Option<Heights>> {
    fn walk(net: &Network, op: &Op, splits: &[(u32, Vec<u32>)], edges: &mut BTreeSet<u32>, nodes: &mut BTreeSet<u32>) {
        match op {
            Op::Batch(v) => v.iter().for_each(|o| walk(net, o, splits, edges, nodes)),
            Op::Edge { id, data: Some(d) } => match splits.iter().find(|x| x.1.contains(id)) {
                Some(x) => {
                    edges.insert(x.0);
                }
                None => {
                    if net.edge_ok(*id) && !heights::same(&d.ramps, net.laid_ramps(*id)) {
                        edges.insert(*id);
                    }
                }
            },
            Op::Node { id, data: Some(d) } => {
                if net.node_level.get(*id as usize) != Some(&d.level) {
                    nodes.insert(*id);
                }
            }
            _ => {}
        }
    }
    let (mut edges, mut nodes) = (BTreeSet::new(), BTreeSet::new());
    walk(net, op, splits, &mut edges, &mut nodes);
    pieces
        .iter()
        .map(|&e| {
            let [a, b] = [net.edge_a[e as usize], net.edge_b[e as usize]];
            let meant = edges.contains(&e) || nodes.contains(&a) || nodes.contains(&b);
            (!meant).then(|| piece_heights(net, e))
        })
        .collect()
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
    ramps: [f64; 2],
}

fn end_ramps(net: &Network, e: u32, key: u8, s: f64) -> [f64; 2] {
    let mut ramps = [0.0; 2];
    for rec in net.edge_recs[e as usize].eases().iter().filter(|r| r.key == key && r.holds(s)) {
        for (w, value) in ramps.iter_mut().enumerate() {
            let end = if w == 0 { 0.0 } else { net.edge_len[e as usize] };
            if rec.holds(end) {
                let mut one = rec.clone();
                one.drop_end(1 - w);
                *value += one.value(s).own_line_m();
            }
        }
    }
    ramps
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
        let share = shares.entry(owner).or_insert_with(|| Share { push: total.gap(rail.push_excluding(s, &[owner])), ..Share::default() });
        let [a, b] = p.held(rail.len());
        share.flat |= a <= s && s <= b;
        share.reaches |= a - p.l[0] <= s && s <= b + p.l[1];
    }
    shares
}

fn platform_pieces(data: &Option<StationData>) -> impl Iterator<Item = u32> + '_ {
    data.iter().flat_map(|d| d.at.all()).map(|&PlatformAt::On { piece, .. }| piece)
}

struct ProbedStation {
    node: u32,
    members: Vec<u32>,
    edit: StationEdit,
    owner: Option<u32>,
    plats: Vec<(u32, u8, f64, f64)>,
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

/// What `TrackWorld::apply_checked` keeps of the world before an edit for I3 and I4 (only while the checks are
/// on); `after` checks the edit against it.
pub struct EditProbe {
    world: usize,
    print: u64,
    rev: (usize, usize),
    trial: bool,
    pieces: Vec<u32>,
    shapes: Vec<Shape>,
    heights: Vec<Option<Heights>>,
    points: Vec<RailPoint>,
    splits: Vec<(u32, Vec<u32>)>,
    /// Pieces the op deletes, by the number they had: the commit may give it to another one.
    gone: BTreeSet<u32>,
    /// Pieces the commit itself cut, and the half each cut made, in order (`follow_cuts`).
    cuts: Vec<(u32, u32)>,
    stations: Vec<ProbedStation>,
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
        let (splits, joins) = split_parts(op);
        let stations = stations.into_iter().filter_map(|(node, new)| {
            let edit = StationEdit::before(net, node, new.as_ref(), &splits, &joins)?;
            let (owner, mut members) = if edit.needs_old_spread() {
                let (owner, members) = net.stored_spread_group(node);
                (Some(owner), members)
            } else {
                (None, vec![])
            };
            if let Some(id) = net.station_of(node) {
                members.extend_from_slice(net.station_nodes(id));
            } else {
                members.push(node);
            }
            members.sort_unstable();
            members.dedup();
            let plats = owner.map(|_| net.platform_spans(node, false)).unwrap_or_default();
            Some(ProbedStation { node, edit, owner, members, plats })
        }).collect();
        let mut points = vec![];
        let mut pushes = BTreeMap::new();
        if !pieces.is_empty() {
            let spreads = net.spread_all();
            for &e in &pieces {
                net.rail_points(e, &spreads, &mut points);
            }
            for owner in spreads.owners_on(&pieces) {
                pushes.insert(owner, net.stored_spread(owner).to_vec());
            }
        }
        let shapes = pieces.iter().map(|&e| piece_shape(net, e)).collect();
        let heights = heights_before(net, op, &pieces, &splits);
        let mut gone = BTreeSet::new();
        op_deletes(op, &mut gone);
        Some(Self { world, print: h.finish(), rev, trial, pieces, shapes, heights, points, splits, gone, cuts: vec![], stations, pushes })
    }

    /// The commit's own cuts at blueprint nodes (`Touch::cuts`), which the op doesn't name.
    pub(crate) fn follow_cuts(&mut self, cuts: &[TrackRemap]) {
        self.cuts.extend(cuts.iter().filter_map(|c| if let TrackRemap::Split { edge, new_edge, .. } = c { Some((*edge, *new_edge)) } else { None }));
    }

    /// I3 on the edit as applied (`touched`: the pieces it set or derived again), I7 on `touched`, I6 at their end nodes,
    /// and I4 on how it went.
    pub fn after<T>(self, net: &Network, r: &Result<T, Vec<Issue>>, touched: &[u32]) {
        if r.is_ok() {
            if !self.points.is_empty() {
                self.rails_kept(net, touched);
            }
            for &e in touched.iter().filter(|&&e| net.edge_ok(e)) {
                let i = e as usize;
                let (a, b) = (net.edge_a[i], net.edge_b[i]);
                if let Some(why) = heights::broken(net.node_level[a as usize], net.laid_ramps(e), net.node_level[b as usize], net.edge_len[i]) {
                    note(Break { inv: "I7", line: NONE, node: b, detail: format!("piece {e}: {why}") });
                }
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
                if net.is_live_joint(n) {
                    if net.has_unstored_end(n) {
                        note(Break { inv: "I6", line: NONE, node: n, detail: "unstored track end id at joint".into() });
                    }
                    let missing = net.meet_pairs_skip(&[n], |_, _| true);
                    if !missing.pairs.is_empty() {
                        let pairs: Vec<(u32, u32)> = missing.pairs.into_iter().map(|(_, p)| p).collect();
                        note(Break { inv: "I6", line: NONE, node: n, detail: format!("rails meet unjoined {pairs:?}") });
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

    pub(crate) fn station_owners(&self, net: &Network, spreads: &Spreads) -> (BTreeSet<u32>, BTreeSet<u32>) {
        let mut own = BTreeSet::new();
        let mut was = vec![];
        let mut now = vec![];
        for station in &self.stations {
            if station.edit.own_station_edit(net, &self.splits).0 {
                own.extend(station.owner);
                was.extend_from_slice(&station.plats);
                for &m in &station.members {
                    if net.station_of(m).is_some() {
                        own.insert(net.stored_spread_group(m).0);
                    }
                }
                if net.station_of(station.node).is_some() {
                    now.extend(net.platform_spans(station.node, false));
                }
            }
        }
        let mut pushes = vec![];
        for &owner in &own {
            pushes.extend(self.pushes.get(&owner).into_iter().flatten().chain(net.stored_spread(owner)).copied());
        }
        let neighbours = net.edit_neighbours(spreads, &now, &was, &pushes, &self.pushes, &[])
            .into_iter().map(|(n, _)| n).filter(|n| !own.contains(n)).collect();
        (own, neighbours)
    }

    fn rails_kept(&self, net: &Network, touched: &[u32]) {
        // (a half the commit cut off a piece, or off a part of one the op split, is a part of that piece, next after what
        // it was cut from)
        let mut splits = self.splits.clone();
        // (parts the op deleted go first, as a cut may take their number)
        let mut lost = BTreeSet::new();
        for (e, parts) in &mut splits {
            let n = parts.len();
            parts.retain(|q| !self.gone.contains(q));
            if parts.len() < n {
                lost.insert(*e);
            }
        }
        for &(edge, half) in &self.cuts {
            add_part(&mut splits, edge, half);
        }
        // (a piece reshaped or removed moved its rails on purpose; one split keeps them on its parts)
        let kept: Vec<u32> = self
            .pieces
            .iter()
            .zip(&self.shapes)
            .filter(|&(&e, was)| {
                self.splits.iter().any(|x| x.0 == e)
                    || match splits.iter().find(|x| x.0 == e) {
                        Some((_, parts)) => parts.iter().all(|&q| net.live_piece(q)) && {
                            // (a cut in the first leg turns that leg by its rounding, and a line's end beside its node with it)
                            let kept = |q: u32, w: usize, was: [f64; 2]| { let (x, y) = net.line_end(q, w); (x - was[0]).hypot(y - was[1]) <= RAIL_KEPT_M };
                            let whole: f64 = parts.iter().map(|&q| net.edge_len[q as usize]).sum();
                            (whole - was.len).abs() <= RAIL_KEPT_M && kept(e, 0, was.ends[0]) && kept(parts[parts.len() - 1], 1, was.ends[1])
                        },
                        None => net.live_piece(e) && piece_shape(net, e) == *was,
                    }
            })
            .map(|(&e, _)| e)
            .collect();
        let parts = splits.iter().flat_map(|x| x.1.iter().copied());
        let mut near: Vec<u32> = self.pieces.iter().chain(touched).copied().chain(parts).filter(|&e| net.live_piece(e)).collect();
        near.sort_unstable();
        near.dedup();
        let spreads = net.spread_all();
        let (edited, neighbours) = self.station_owners(net, &spreads);
        let mut changes = BTreeMap::new();
        for &owner in edited.iter().chain(&neighbours) {
            let before = self.pushes.get(&owner).into_iter().flatten().map(|p| (p, -1.0));
            let after = net.stored_spread(owner).iter().map(|p| (p, 1.0));
            for (p, sign) in before.chain(after).filter(|(p, _)| net.live_piece(p.piece)) {
                let len = net.edge_len[p.piece as usize];
                for (w, s) in [0.0, len].into_iter().enumerate() {
                    let node = net.end_node(p.piece, w as u32);
                    *changes.entry((node, owner, p.piece, p.key)).or_insert(0.0) += sign * super::net::push_at(p, s, len).own_line_m();
                }
            }
        }
        let moved_nodes: BTreeSet<_> = changes.into_iter().filter(|(_, d)| *d != 0.0).map(|((n, ..), _)| n).collect();
        for p in &self.points {
            // (on a split piece, the part holding the point and its chainage there are read from where the split put its
            // node, which may lie off the asked chainage: the live part nearest the point)
            let split = splits.iter().find(|x| x.0 == p.edge);
            let (part, s) = match split {
                None => (p.edge, p.s),
                Some(x) => {
                    let near_part = x.1.iter().filter(|&&q| net.live_piece(q)).map(|&q| (q, net.project(q, p.at[0], p.at[1]))).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1));
                    let Some((q, (s, _))) = near_part else { continue };
                    // (a point past that part's end lay on a part the edit dropped)
                    if (s <= 1e-6 || s >= net.edge_len[q as usize] - 1e-6) && (lost.contains(&p.edge) || x.1.iter().any(|&r| !net.live_piece(r))) {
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
            }
            if !self.splits.iter().any(|x| x.0 == p.edge) && !moved_nodes.is_empty() {
                for (w, ramp) in end_ramps(net, part, p.key, s).into_iter().enumerate() {
                    if moved_nodes.contains(&net.end_node(part, w as u32)) {
                        delta += ramp - p.ramps[w];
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
                self.note_moved(net, p.edge, format!("{change}{station} at ({:.1}, {:.1})", p.at[0], p.at[1]));
                return;
            }
        }
        for (&e, was) in self.pieces.iter().zip(&self.heights) {
            let Some(was) = was.as_ref().filter(|_| kept.contains(&e)) else { continue };
            let parts = splits.iter().find(|x| x.0 == e).map_or_else(|| vec![e], |x| x.1.clone());
            // (a part the edit dropped took its stretch of the heights with it)
            if lost.contains(&e) || !parts.iter().all(|&q| net.live_piece(q)) {
                continue;
            }
            let level = net.node_level[net.edge_a[parts[0] as usize] as usize];
            if level != was.level || !parts.iter().flat_map(|&q| net.laid_ramps(q)).map(|r| r.to).eq(was.to.iter().copied()) {
                self.note_moved(net, e, format!("piece {e} changed level"));
                return;
            }
            let moved = was.at.iter().filter_map(|&(at, height)| {
                let near = parts.iter().map(|&q| (q, net.project(q, at[0], at[1]))).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1));
                near.map(|(q, (s, _))| ((geom::height_at(net.edge_vert(q), s) - height).abs(), at))
            });
            if let Some((by, at)) = moved.max_by(|a, b| a.0.total_cmp(&b.0)).filter(|m| m.0 > HEIGHT_KEPT_M) {
                self.note_moved(net, e, format!("piece {e} ramp moved: {:.0} cm of height at ({:.1}, {:.1})", by * 100.0, at[0], at[1]));
                return;
            }
        }
    }

    fn note_moved(&self, net: &Network, e: u32, what: String) {
        let detail = format!("{what}{}", if self.trial { " (preview)" } else { "" });
        note(Break { inv: "I3", line: NONE, node: net.edge_a.get(e as usize).copied().unwrap_or(NONE), detail });
    }
}

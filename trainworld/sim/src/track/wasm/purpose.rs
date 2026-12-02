//! Track purpose (T-3973, notes/T-3973.md): a track open only to some lines (`TrackRec::only`), and the lines it sends
//! another way.

use super::oneway::{effect_rows, WayPlan};
use super::*;

#[wasm_bindgen]
impl TrackApi {
    /// Track `slots[k]` (from the left looking a to b) of piece `edges[k]` made open only to `lines` (line ids), or to
    /// any line (`any`, or no line named). Free and one undoable edit; the purpose is just the tracks named, spread to
    /// no other. A line on a track it is no longer open to takes another way through the same stops in the same edit,
    /// and the edit is refused (`PurposeLine`) naming a line that has none.
    pub fn set_tracks_purpose(&mut self, edges: &[u32], slots: &[u8], lines: &[u32], any: bool) -> u32 {
        let sets = self.w.net.only_sets.len();
        let plan = self.purpose_plan(edges, slots, lines, any).and_then(|p| match self.plan_ops(p) {
            Err(Issue::OneWayNoWay { line }) => Err(Issue::PurposeLine { line }),
            r => r,
        });
        match plan {
            Ok((ops, _)) => self.run_free(Op::Batch(ops), false),
            Err(i) => {
                self.w.net.only_sets.truncate(sets);
                self.refuse(i)
            }
        }
    }

    /// `oneway_effects` for `set_tracks_purpose`: the lines it moves, three numbers each (line, 0 it has no other way and
    /// 1 it takes one, 2 it stops at another platform or station for the stop that follows, the stop).
    pub fn track_purpose_effects(&mut self, edges: &[u32], slots: &[u8], lines: &[u32], any: bool) -> Vec<f64> {
        let sets = self.w.net.only_sets.len();
        let plan = self.purpose_plan(edges, slots, lines, any);
        self.release_way_plan(&plan);
        // a look at the edit keeps no set, which would end the one-test route while no track has a purpose
        self.w.net.only_sets.truncate(sets);
        effect_rows(plan)
    }

    /// Every track open only to some lines, as runs of numbers: piece, slot, how many lines, those lines.
    pub fn track_purposes(&self) -> Vec<u32> {
        let net = &self.w.net;
        let mut out = vec![];
        if net.only_sets.is_empty() {
            return out;
        }
        for e in (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e)) {
            for (s, t) in net.edge_recs[e as usize].recs().iter().enumerate().filter(|(_, t)| t.only != 0) {
                let lines = net.only_lines(t.only);
                out.extend([e, s as u32, lines.len() as u32]);
                out.extend_from_slice(lines);
            }
        }
        out
    }
}

impl TrackApi {
    /// The edits taking line `line` out of every purpose that names it (a track left with none is open to any line again),
    /// made with the line's removal so an undo puts both back, and its id, given to a new line later, never opens a track.
    pub(super) fn purpose_strip(&mut self, line: u32) -> Vec<Op> {
        let named: Vec<(u32, usize, u16)> = {
            let net = &self.w.net;
            (0..net.edge_count() as u32)
                .filter(|&e| net.edge_ok(e))
                .flat_map(|e| net.edge_recs[e as usize].recs().iter().enumerate().filter(|(_, t)| t.only != 0 && net.only_lines(t.only).contains(&line)).map(move |(s, t)| (e, s, t.only)).collect::<Vec<_>>())
                .collect()
        };
        let mut ops: Vec<Op> = vec![];
        for (e, s, only) in named {
            let rest: Vec<u32> = self.w.net.only_lines(only).iter().copied().filter(|&l| l != line).collect();
            let now = self.w.net.only_id(&rest);
            let Some(d) = self.w.net.edge_data(e) else { continue };
            let k = ops.iter().position(|o| matches!(o, Op::Edge { id, .. } if *id == e));
            match k {
                Some(k) => {
                    if let Op::Edge { data: Some(d), .. } = &mut ops[k] {
                        d.tracks.recs_mut()[s].only = now;
                    }
                }
                None => {
                    let mut d = d;
                    d.tracks.recs_mut()[s].only = now;
                    ops.push(Op::Edge { id: e, data: Some(d) });
                }
            }
        }
        ops
    }

    /// The edit and the lines it moves, each with its new path (None: it has none): the tracks' records set, then
    /// `way_lines` over the pieces.
    fn purpose_plan(&mut self, edges: &[u32], slots: &[u8], lines: &[u32], any: bool) -> Result<WayPlan, Issue> {
        // a line that is gone or a hidden twin has no purpose of its own, and its id would open the track to the next line made
        if let Some(&line) = lines.iter().find(|&&l| !any && (!self.w.net.line_ok(l) || self.w.net.is_share(l))) {
            return Err(Issue::NoSuchLine { line });
        }
        let only = if any { 0 } else { self.w.net.only_id(lines) };
        let net = &self.w.net;
        let mut pieces: Vec<(u32, EdgeData)> = vec![];
        for (&edge, &slot) in edges.iter().zip(slots) {
            let k = match pieces.iter().position(|x| x.0 == edge) {
                Some(k) => k,
                None => {
                    let d = net.edge_data(edge).filter(|_| net.edge_ok(edge)).ok_or(Issue::NoSuchEdge { edge })?;
                    pieces.push((edge, d));
                    pieces.len() - 1
                }
            };
            let d = &mut pieces[k].1;
            if slot >= d.tracks.n() {
                return Err(Issue::Tracks { edge });
            }
            d.tracks.recs_mut()[slot as usize].only = only;
        }
        pieces.retain(|(e, d)| net.edge_recs[*e as usize] != d.tracks);
        let edges = pieces.iter().map(|x| x.0).collect();
        let ops = pieces.into_iter().map(|(id, d)| Op::Edge { id, data: Some(d) }).collect();
        self.way_lines(ops, edges, false, true)
    }
}

//! The crossovers past an end of a line, or up to its last stop, nearer than where its trains turn (R80, D1).

use super::*;
use crate::track::net::FarEnd;

/// A piece where a train going on past an end's last stop, or up to it (`shunt` None), and coming back uses two tracks: its
/// entry out and back, and how far into the way out a crossover there may start, m.
struct FarPiece {
    /// From the platform's end to the piece, m.
    distance: f64,
    p: PathEntry,
    q: PathEntry,
    shunt: Option<FarTurn<'static>>,
    near: f64,
}

/// Whether trains of an open line may go on past an end before they turn: the player put a waypoint beside its last stop, or
/// picked the platform and side they stop at.
pub(super) fn may_pass_end(c: &CycleRuns) -> bool {
    !c.one_way && !crate::track::runs::stops_closed(c.runs[0]) && (0..2).any(|r| {
        c.exact[r].last().is_some_and(|s| s.picked() && s.lit == 0 && s.side < 2)
            || c.vias[r].iter().any(|v| beside_end(v.0, c.runs[r]))
    })
}

/// Whether hop `hop` of a run with the stops `run` leads from an end of an open line or to one.
pub(in crate::track::wasm) fn beside_end(hop: usize, run: &[u32]) -> bool {
    hop == 0 || hop + 2 == run.len()
}

impl TrackApi {
    /// The places for a crossover nearer to `end` than its trains turn, nearest first, from `from` m past the platform on.
    fn far_pieces(&self, runs: &CycleRuns, end: &FarEnd, from: f64) -> Vec<FarPiece> {
        let net = &self.w.net;
        let mut back = std::collections::HashMap::new();
        for &q in end.returning {
            back.entry((path_edge(q), path_part(q), 1 - path_dir(q))).or_insert_with(Vec::new).push(q);
        }
        let mut pieces = Vec::new();
        let far = FarTurn { shunt_m: net.shunt_m(&runs.runs), tram: runs.tram, mirror: &[] };
        for (side, shunt) in [(end.past, Some(far)), (end.approach, None)] {
            let mut distance = -end.reach;
            // (what is left of `from`)
            let mut near = from;
            for i in 0..side.len() {
                let p = side[if shunt.is_some() { i } else { side.len() - 1 - i }];
                let len = net.entry_len(p);
                if near == 0.0 || near < len {
                    let matches = back.get(&(path_edge(p), path_part(p), path_dir(p))).into_iter().flatten();
                    pieces.extend(matches.filter(|&&q| path_key(p) != path_key(q)).map(|&q| FarPiece { distance, p, q, shunt, near }));
                }
                distance += len;
                near = (near - len).max(0.0);
            }
        }
        pieces.sort_by(|a, b| a.distance.total_cmp(&b.distance));
        pieces
    }

    /// Lay a crossover for line `l` at the first of `pieces` where one fits, on the sides not `judged` yet. The side of the stop
    /// it is on, 1 past it.
    fn far_spot(&mut self, l: u32, pieces: &mut impl Iterator<Item = FarPiece>, judged: [bool; 2], built: bool, out: &mut Laid) -> Option<usize> {
        for FarPiece { p, q, shunt, near, .. } in pieces {
            let side = usize::from(shunt.is_some());
            if judged[side] { continue; }
            let recs = &self.w.net.edge_recs[path_edge(p) as usize];
            let [Some(a), Some(b)] = [p, q].map(|x| recs.slot_of(path_key(x))) else { continue };
            let mark = out.mark();
            out.cuts.clear();
            if !self.lay_on_part(p, q, [a as usize, b as usize], shunt, near, built, out) { continue; }
            if !self.on_dropped(l, &out.singles[mark[5]..]) {
                return Some(side);
            }
            self.unlay_to(out, mark);
        }
        None
    }

    /// Lay the nearest crossover past each end that trip `base` goes on past before it stops, or past a waypoint there, where it
    /// turns over one still to lay. `base` needs crossovers no room was found for, so none can be judged by the trip it makes,
    /// and a spot from which trains may not reach the waypoint isn't tried. Whether any was laid.
    pub(super) fn lay_past_ends(&mut self, read: &CycleInput, read_at: usize, base: Proposal, built: bool, out: &mut Laid) -> bool {
        let first = out.singles.len();
        let (mut paths, mut lacks) = (base.cycle.runs, base.laid);
        for i in 0.. {
            let now = read.past_splits(&out.ops[read_at..]);
            let runs = now.runs();
            let ends = self.w.net.far_end_turns(&runs, paths.each_ref().map(Vec::as_slice), true);
            let Some(end) = ends.into_iter().filter(|end| end.passed || end.from > 0.0).nth(i) else { break };
            if !end.turn.windows(2).any(|w| lacks.iter().any(|&c| steps_over(&self.w.net, w[0], w[1], c))) {
                continue;
            }
            let mut pieces = self.far_pieces(&runs, &end, end.from).into_iter();
            if self.far_spot(read.line_id(), &mut pieces, [false; 2], built, out).is_some() {
                for cut in &out.cuts {
                    paths = paths.map(|path| cut.path(&path));
                    lacks = lacks.into_iter().filter_map(|c| c.past_cut(cut)).collect();
                }
            }
        }
        out.singles.len() > first
    }

    /// One crossover nearer an end where the train turns further off, where it saves `least` seconds. `edit`: `far_end_turns`.
    pub(super) fn lay_far_end(&mut self, inp: &CycleInput, cycle: &Cycle, built: bool, least: f64, edit: bool, out: &mut Laid) -> Option<Cycle> {
        let runs = inp.runs();
        let read_at = out.ops.len();
        let paths = cycle.runs.each_ref().map(Vec::as_slice);
        let before = self.w.net.laid_rank(&runs, cycle);
        let mark = out.mark();
        for end in self.w.net.far_end_turns(&runs, paths, edit).into_iter().filter(FarEnd::is_far) {
            // (trains may still reach a waypoint from a spot before it, and else need one past it)
            for from in std::iter::once(0.0).chain((end.from > 0.0).then_some(end.from)) {
                let mut pieces = self.far_pieces(&runs, &end, from).into_iter();
                // From a farther spot on the same side a train runs all of the nearer one's way and more, so where the nearest
                // that fits saves too little, no other can do better.
                let mut judged = [false; 2];
                while let Some(side) = self.far_spot(inp.line_id(), &mut pieces, judged, built, out) {
                    judged[side] = true;
                    #[cfg(test)]
                    FAR_ENDS_JUDGED.with_borrow_mut(|n| n.push(side));
                    let net = &self.w.net;
                    let cut = inp.past_splits(&out.ops[read_at..]);
                    if let Some(after) = net.route_cycle(&out.runs(&cut)).filter(|c| net.laid_rank(&cut.runs(), c).better_than(before, least)) {
                        return Some(after);
                    }
                    self.unlay_to(out, mark);
                }
            }
        }
        None
    }
}

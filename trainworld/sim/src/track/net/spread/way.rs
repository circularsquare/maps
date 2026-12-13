use super::*;

/// T-4940: one piece along a moved track's way out from its platforms, through plain joints where the track carries on
/// (`Network::way_out`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Leg {
    pub(super) parted: bool,
    pub(super) piece: u32,
    pub(super) slot: usize,
    /// Chainage where the way enters the piece (the platforms' end on the first).
    from: f64,
    /// The way runs toward the piece's b end.
    pub(super) fwd: bool,
    /// Metres of the way before this piece.
    pub(super) at: f64,
    /// Metres of the way on this piece.
    pub(super) len: f64,
}

#[derive(Default)]
pub(super) struct Way {
    pub(super) legs: Vec<Leg>,
    pub(super) ended: bool,
}

#[derive(Default)]
pub(super) struct WayOut {
    pub(super) main: Way,
    pub(super) branches: Vec<Way>,
}

impl Leg {
    /// The piece's chainage `w` m along the way (the platforms' end is 0).
    pub(super) fn chain(&self, w: f64) -> f64 {
        if self.fwd { self.from + (w - self.at) } else { self.from - (w - self.at) }
    }
    /// How far along the way chainage `y` of the piece is.
    pub(super) fn along(&self, y: f64) -> f64 {
        self.at + if self.fwd { y - self.from } else { self.from - y }
    }
    /// The chainage of the piece the way covers, low to high.
    pub(super) fn span(&self) -> (f64, f64) {
        if self.fwd { (self.from, self.from + self.len) } else { (self.from - self.len, self.from) }
    }
}

impl Network {
    /// The legs after any already emitted that a push moving its track `reach` m beyond the platforms' end runs on
    /// into: each whose piece the moved stretch enters, so one the platforms themselves run onto (entered before the
    /// way starts, across an inline node) even with no S beyond (T-5418).
    pub(super) fn pushed_legs<'a>(&'a self, way: &'a [Leg], reach: f64, skip: usize) -> impl Iterator<Item = &'a Leg> {
        way.iter().skip(skip).filter(move |g| g.along(if g.fwd { 0.0 } else { self.edge_len[g.piece as usize] }) < reach)
    }

    /// The pieces `pushed_legs` gives on the way out from `s` along track `slot` of `e`, to test it.
    #[cfg(test)]
    pub(crate) fn pushed_pieces(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64) -> Vec<u32> {
        let way = self.way_out(e, slot, s, fwd, reach + 100.0, None, false);
        self.pushed_legs(&way.main.legs, reach, 1).map(|g| g.piece).collect()
    }

    /// T-4940 / T-5169: the way out along track `slot` of piece `e` from chainage `s`, toward its b end (`fwd`) or its
    /// a end, piece after piece through the nodes the track carries on through (`track_step`: past crossovers; past
    /// turnouts too on legacy load or where told to (T-5170), or onto a piece of `allowed`), for `reach` m.
    /// Branches share the distance from the platform so the same S meets every outgoing rail at the node.
    pub(super) fn way_out(&self, e: u32, slot: usize, s: f64, fwd: bool, reach: f64, allowed: Option<&[u32]>, allow_turnout: bool) -> WayOut {
        let mut out = WayOut::default();
        let mut way = &mut out.main;
        let mut pending = vec![];
        // A fork can reach several slots on one piece. Reserve each track once, even in a loop.
        let mut visited = std::collections::HashSet::from([(e, slot)]);
        let mut parted = false;
        let (mut p, mut slot, mut from, mut fwd, mut at) = (e, slot, s, fwd, 0.0);
        let through = if !self.spreads_known || allow_turnout { Through::PastTurnout } else { Through::PastCrossover };
        loop {
            let len = if fwd { self.edge_len[p as usize] - from } else { from }.max(0.0);
            way.legs.push(Leg { piece: p, slot, from, fwd, at, len, parted });
            at += len;
            if at < reach {
                let end = fwd as usize;
                let past_turnout = || self.track_step(p, end, slot, Through::PastTurnout).filter(|&(o, _, _)| allowed.is_some_and(|a| a.contains(&o)));
                if let Some((o, which, s)) = self.track_step(p, end, slot, through).or_else(past_turnout).filter(|&(o, _, t)| visited.insert((o, t))) {
                    parted = self.parts_at(p, end);
                    // Platforms can extend across an inline joint into the next piece.
                    let over = if fwd { from - self.edge_len[p as usize] } else { -from }.max(0.0);
                    (p, slot, fwd) = (o, s, which == 0);
                    from = if fwd { over } else { self.edge_len[o as usize] - over };
                    continue;
                }
                let n = self.end_node(p, end as u32);
                way.ended = true;
                if self.platform_len(n) == 0 && !self.is_loose_end(p, end, slot) {
                    let pairs = self.node_at(n);
                    if let Some(i) = pairs.ends.iter().position(|x| (x.edge, x.w, x.slot) == (p, end, slot)) {
                        for &j in &pairs.conn[i] {
                            let x = &pairs.ends[j];
                            if allowed.is_none_or(|a| a.contains(&x.edge)) && !self.is_crossover_single(x.edge) && visited.insert((x.edge, x.slot)) {
                                pending.push((x.edge, x.slot, x.w == 0, at));
                                way.ended = false;
                            }
                        }
                    }
                }
            }
            let Some(start) = pending.pop() else { return out };
            (p, slot, fwd, at) = start;
            from = if fwd { 0.0 } else { self.edge_len[p as usize] };
            parted = false;
            out.branches.push(Way::default());
            way = out.branches.last_mut().unwrap();
        }
    }
}

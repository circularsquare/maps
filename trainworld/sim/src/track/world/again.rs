//! Edits off the undo history, made again after the step that took them back.
//! T-8352: a crossover the game builds after an edit (`finalize_line_crossovers`) belongs to that edit
//! (docs/track-and-service.md, "Blueprint, trains and running costs"). The step that takes the edit back or makes it
//! again takes the crossover back too, with its price, and builds it again where it still stands planned.

use super::history::{construction_charge, Apply, Pricing};
use super::*;

/// A crossover, told from another piece that has its id since: its id, its end nodes and the start of its track.
pub(super) type Crossover = (u32, [u32; 2], u32);

/// An edit off the history, as the step before it makes it again.
#[derive(Clone, Debug)]
pub(super) enum Again {
    Edit(Op),
    /// Crossovers built together, and the price paid for them (US$M).
    Build(Vec<Crossover>, f64),
}

impl Again {
    pub(super) fn paid(&self) -> f64 {
        if let Again::Build(_, paid) = self { *paid } else { 0.0 }
    }
    pub(super) fn is_build(&self) -> bool {
        matches!(self, Again::Build(..))
    }
}

fn crossover(net: &Network, id: u32) -> Option<Crossover> {
    let i = id as usize;
    net.edge_ok(id).then(|| (id, [net.edge_a[i], net.edge_b[i]], net.edge_recs[i].recs()[0].end[0]))
}

impl TrackWorld {
    /// What the history keeps of `op`, done with `mode` for `paid`, to make it again.
    pub(super) fn again_of(&self, op: &Op, mode: HistoryMode, paid: f64) -> Option<Again> {
        match mode {
            HistoryMode::Off { with_edit: true } => Some(Again::Edit(op.clone())),
            HistoryMode::Built => {
                let ops = if let Op::Batch(v) = op { &v[..] } else { std::slice::from_ref(op) };
                let ids = ops.iter().filter_map(|o| if let Op::Edge { id, .. } = o { crossover(&self.net, *id) } else { None });
                Some(Again::Build(ids.collect(), paid))
            }
            _ => None,
        }
    }

    /// Edits off the history made again in order, each kept on the undo stack. Returns what they built costs.
    pub(super) fn make_again(&mut self, all: &mut Option<EditResult>, again: Vec<Again>) -> f64 {
        let mut paid = 0.0;
        for a in again {
            let mut op = match a { Again::Edit(op) => op, Again::Build(xos, _) => { paid += self.build_again(all, xos); continue } };
            // T-3655: a count edit's rates as they stand here, not as on the state it was first made
            // on, or a line would start from the other state's rate
            let net = &self.net;
            let fresh = |o: &mut Op| if let Op::TrainCounts { id, tph, .. } = o { if net.line_ok(*id) { *tph = net.rows_of(net.line_tph[*id as usize]); } };
            match &mut op { Op::Batch(v) => v.iter_mut().for_each(fresh), o => fresh(o) }
            if let Ok((r, inv)) = self.commit_recorded(op.clone(), None, Apply::Edit, Pricing::None) {
                merge_results(all, r);
                self.undo.push(Back { step: inv, again: Some(Again::Edit(op)) });
            }
        }
        paid
    }

    /// Those of `xos` that still stand planned built again, as they are now. Returns their price, together: a junction two
    /// of them share is priced once.
    fn build_again(&mut self, all: &mut Option<EditResult>, mut xos: Vec<Crossover>) -> f64 {
        let net = &self.net;
        xos.retain(|x| crossover(net, x.0) == Some(*x) && !net.edge_built[x.0 as usize]);
        let mut edges: Vec<u32> = xos.iter().map(|x| x.0).collect();
        let mut nodes: Vec<u32> = xos.iter().flat_map(|x| x.1).collect();
        for v in [&mut edges, &mut nodes] {
            v.sort_unstable();
            v.dedup();
        }
        let ops: Vec<Op> = edges.iter().filter_map(|&e| Some(Op::Edge { id: e, data: Some(net.edge_data(e)?.all_built()) })).collect();
        if ops.is_empty() {
            return 0.0;
        }
        let before = net.partial_cost(&edges, &nodes).1;
        let Ok((r, inv)) = self.commit_recorded(Op::Batch(ops), None, Apply::Edit, Pricing::None) else { return 0.0 };
        merge_results(all, r);
        let paid = construction_charge(self.net.partial_cost(&edges, &nodes).1 - before);
        self.undo.push(Back { step: inv, again: Some(Again::Build(xos, paid)) });
        paid
    }
}

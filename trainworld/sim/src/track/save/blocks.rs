//! Per-block trailing-section readers and writers (`BLOCKS`), paired side by side.

use super::super::geom::Lv;
use super::super::net::{EdgeData, Network};
use super::{live_rail, plat_place};
use std::collections::BTreeMap;

pub(super) mod early;
pub(super) mod late;
pub(super) mod mid;

pub(super) use late::{fold_ltw, prune_moves};

pub(super) struct EncodeCtx<'a> {
    pub(super) net: &'a Network,
    pub(super) nodes: &'a [u32],
    pub(super) edges: &'a [u32],
    pub(super) lines: &'a [u32],
    pub(super) node_id: &'a [u32],
    pub(super) edge_id: &'a [u32],
    pub(super) line_id: &'a [u32],
}

impl EncodeCtx<'_> {
    /// Node `n`'s place in the save, None for one no longer there.
    fn node(&self, n: u32) -> Option<u64> {
        self.node_id.get(n as usize).filter(|&&id| id != u32::MAX).map(|&id| id as u64)
    }

    /// `node` for an edge.
    fn edge(&self, e: u32) -> Option<u64> {
        self.edge_id.get(e as usize).filter(|&&id| id != u32::MAX).map(|&id| id as u64)
    }
}

/// The items of `ids` (an `EncodeCtx` list) that `of` gives something for, each with its place in the save.
pub(super) fn picked<'a, T: 'a>(ids: &'a [u32], of: impl Fn(u32) -> Option<T> + 'a) -> impl Iterator<Item = (u64, T)> + 'a {
    ids.iter().enumerate().filter_map(move |(i, &id)| Some((i as u64, of(id)?)))
}

pub(super) struct DecodeCtx<'a> {
    pub(super) net: &'a mut Network,
    pub(super) n_nodes: usize,
    pub(super) n_edges: usize,
    pub(super) n_lines: usize,
    pub(super) level: u32,
    pub(super) unknown: usize,
    /// `LRS1`'s, until `place_runs`.
    pub(super) runs: Vec<(u32, crate::track::runs::Runs)>,
    pub(super) dead_node: Option<u32>,
    pub(super) manual: Vec<u32>,
    pub(super) ltw_counts: Vec<u8>,
    pub(super) ltw_parent: Vec<Option<(u32, u8)>>,
    pub(super) ltw1_twins: Vec<usize>,
    /// `LFS1`'s lines, for `LFR3`.
    pub(super) ferries_over_180: Vec<usize>,
    /// None in a save that stores its ramps.
    pub(super) corner_levels: Option<CornerLevels>,
}

/// The level of each corner of each piece in a save that has no ramps, and of each planned one (`decide_ramps`).
pub(super) struct CornerLevels {
    pub(super) pieces: Vec<Vec<Lv>>,
    pub(super) planned: BTreeMap<u32, Vec<Lv>>,
}

impl DecodeCtx<'_> {
    fn live_rail(&self, i: usize) -> bool {
        i < self.n_lines && live_rail(self.net, i as u32)
    }

    /// A live rail line that is no hidden twin (`LTW1`, `LTW2`).
    fn whole_rail(&self, i: usize) -> bool {
        self.live_rail(i) && self.ltw_parent.get(i).copied().flatten().is_none()
    }

    fn make_ltw_rows(&mut self) {
        self.ltw_parent.resize(self.n_lines, None);
        self.ltw_counts.resize(self.n_lines, 0);
    }

    /// The station at stop `j` of rail line `i`, None where there is none.
    fn rail_stop(&self, i: usize, j: usize) -> Option<u32> {
        self.live_rail(i).then(|| self.net.line_stops(i as u32).get(j).copied()).flatten()
    }

    /// Node `i` where it has a station.
    fn station_at(&self, i: usize) -> Option<u32> {
        (i < self.net.node_count() && self.net.is_station(i as u32)).then_some(i as u32)
    }

    fn edit_edge(&mut self, i: usize, edit: impl FnOnce(&mut EdgeData)) -> Result<(), String> {
        if let Some(mut d) = (i < self.n_edges).then(|| self.net.edge_data(i as u32)).flatten() {
            edit(&mut d);
            self.net.set_edge(i as u32, Some(d)).map_err(|e| format!("{e:?}"))?;
        }
        Ok(())
    }

    /// What riders may do at station `s` of line `i`: the first given for a station counts.
    fn add_only(&mut self, i: usize, s: u32, kinds: u8) {
        if !self.net.line_only[i].iter().any(|x| x.0 == s) {
            self.net.line_only[i].push((s, kinds));
        }
    }

    /// Line `i`'s platform pick at stop `s` on side `side`; one that cannot be placed or repeats counts as unread.
    fn add_plat(&mut self, i: usize, s: Option<u32>, side: u64, slot: u64) {
        match s.filter(|_| side < 2).and_then(|s| Some((s, plat_place(self.net, s, slot)?))) {
            Some((s, place)) if !self.net.load_table.lines[i].plats.iter().any(|x| (x.0, x.1) == (s, side as u8)) => {
                self.net.load_table.lines[i].plats.push((s, side as u8, place));
            }
            _ => self.unknown += 1,
        }
    }

    pub(super) fn dead_node(&mut self) -> u32 {
        let net = &mut *self.net;
        *self.dead_node.get_or_insert_with(|| net.alloc_node())
    }

    /// The node a run's stop names: `u32::MAX` is one deleted under the line.
    fn saved_node(&mut self, node: u64) -> Option<u32> {
        if node == u32::MAX as u64 {
            return Some(self.dead_node());
        }
        u32::try_from(node).ok().filter(|&n| (n as usize) < self.n_nodes)
    }

    /// The place a run's stop at `n` names: 255 is none picked; None where the slot is not there.
    fn saved_place(&self, n: Option<u32>, slot: u64) -> Option<Option<u8>> {
        if slot == 255 {
            return Some(None);
        }
        n.filter(|&n| self.net.is_station(n)).and_then(|n| plat_place(self.net, n, slot)).map(Some)
    }
}

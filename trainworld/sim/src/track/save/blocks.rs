//! Per-block trailing-section readers and writers (`BLOCKS`), paired side by side.

use super::super::net::Network;

pub(super) mod early;
pub(super) mod late;
pub(super) mod mid;

pub(super) use late::fold_ltw;

pub(super) struct EncodeCtx<'a> {
    pub(super) net: &'a Network,
    pub(super) nodes: &'a [u32],
    pub(super) edges: &'a [u32],
    pub(super) lines: &'a [u32],
    pub(super) node_id: &'a [u32],
    pub(super) edge_id: &'a [u32],
    pub(super) line_id: &'a [u32],
}

pub(super) struct DecodeCtx<'a> {
    pub(super) net: &'a mut Network,
    pub(super) n_nodes: usize,
    pub(super) n_edges: usize,
    pub(super) n_lines: usize,
    pub(super) level: u32,
    pub(super) unknown: usize,
    pub(super) dead_node: Option<u32>,
    pub(super) manual: Vec<u32>,
    pub(super) ltw_counts: Vec<u8>,
    pub(super) ltw_parent: Vec<Option<(u32, u8)>>,
    pub(super) ltw1_twins: Vec<usize>,
}

impl DecodeCtx<'_> {
    pub(super) fn whole_rail(&self, i: usize) -> bool {
        i < self.n_lines
            && self.net.line_ok(i as u32)
            && !self.net.is_bus(i as u32)
            && !self.net.is_ferry(i as u32)
            && self.ltw_parent.get(i).copied().flatten().is_none()
    }

    pub(super) fn dead_node(&mut self) -> u32 {
        let net = &mut *self.net;
        *self.dead_node.get_or_insert_with(|| net.alloc_node())
    }
}

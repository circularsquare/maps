//! The one-time load step for 0.4 saves where a double splits into two one-way singles (T-7360): each single is paired
//! with its own track. The ends stay automatic: linked, they stop a line that turns back on one of the singles (T-7530).

use super::conns::{pair, NodeEnd};
use super::*;

impl Network {
    /// T-7360: before legacy end easing (`store_missing_ends`), at a 3-port split where one double meets two
    /// one-way singles on the opposite side and each single can run onto a distinct track of the double, store
    /// end ids and those two 1-to-1 pairs so the double keeps its spacing and each single eases onto its own track.
    pub(crate) fn store_split_pairs(&mut self) -> bool {
        let mut any = false;
        for n in 0..self.node_count() as u32 {
            if !self.node_ok(n) || self.port_count(n) != 3 || !self.conns_at(n).is_empty() {
                continue;
            }
            let p = self.ports_at(n);
            let ends = self.node_ends(n);
            if ends.len() != 4 || ends.iter().any(|x| x.at.id != 0 || x.at.loose || x.at.linked) {
                continue;
            }
            let s0_ports: Vec<usize> = (0..3).filter(|&k| p.side[k] == 0).collect();
            let s1_ports: Vec<usize> = (0..3).filter(|&k| p.side[k] == 1).collect();
            let (pd, ps0, ps1) = match (s0_ports.as_slice(), s1_ports.as_slice()) {
                (&[d], &[a, b]) | (&[a, b], &[d]) => (d, a, b),
                _ => continue,
            };
            let (d_edge, d_w) = (p.end[pd] >> 1, (p.end[pd] & 1) as usize);
            let (s0_edge, s1_edge) = (p.end[ps0] >> 1, p.end[ps1] >> 1);
            if d_edge == s0_edge || d_edge == s1_edge || s0_edge == s1_edge {
                continue;
            }
            if !self.edge_ok(d_edge)
                || !self.edge_ok(s0_edge)
                || !self.edge_ok(s1_edge)
                || self.edge_kind[d_edge as usize].is_busway()
                || self.edge_kind[s0_edge as usize].is_busway()
                || self.edge_kind[s1_edge as usize].is_busway()
                || self.edge_tracks[d_edge as usize] != 2
                || self.edge_tracks[s0_edge as usize] != 1
                || self.edge_tracks[s1_edge as usize] != 1
            {
                continue;
            }
            let Some(&s0) = ends.iter().find(|x| x.at.port as usize == ps0) else { continue };
            let Some(&s1) = ends.iter().find(|x| x.at.port as usize == ps1) else { continue };
            let (w0, w1) = (self.edge_way(s0.edge), self.edge_way(s1.edge));
            if !matches!(w0, 1 | 2) || !matches!(w1, 1 | 2) {
                continue;
            }
            let ways = self.slot_ways(d_edge);
            if ways.len() != 2 {
                continue;
            }
            let only_slot = |s: NodeEnd, w: u8| -> Option<usize> {
                let leaves = (w == 1) == (s.w == 0);
                let mut found = None;
                for (slot, &sw) in ways.iter().enumerate() {
                    if crate::track::ways::fits_single(leaves, d_w, sw) {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(slot);
                    }
                }
                found
            };
            let (Some(slot0), Some(slot1)) = (only_slot(s0, w0), only_slot(s1, w1)) else { continue };
            if slot0 == slot1 {
                continue;
            }
            let id_d0 = self.next_end;
            let id_d1 = self.next_end + 1;
            let id_s0 = self.next_end + 2;
            let id_s1 = self.next_end + 3;
            self.next_end += 4;
            let d_ids = [id_d0, id_d1];
            {
                let recs = self.edge_recs[d_edge as usize].recs_mut();
                recs[0].end[d_w] = id_d0;
                recs[1].end[d_w] = id_d1;
            }
            self.edge_recs[s0.edge as usize].recs_mut()[s0.slot].end[s0.w] = id_s0;
            self.edge_recs[s1.edge as usize].recs_mut()[s1.slot].end[s1.w] = id_s1;
            for e in [d_edge, s0.edge, s1.edge] {
                self.note_ends(e);
                self.touch.edges.push(e);
            }
            self.touch_node(n);
            let mut conns = vec![pair(id_s0, d_ids[slot0]), pair(id_s1, d_ids[slot1])];
            conns.sort_unstable();
            self.set_conns(n, conns);
            any = true;
        }
        any
    }
}

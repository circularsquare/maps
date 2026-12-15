use super::{Network, Push, Spreads, LANE_REACH_M};
use crate::track::params::PLATFORM_MAX;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[cfg(test)]
thread_local! {
    static OMIT_READERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn by_owner(index: &Spreads) -> BTreeMap<u32, Vec<Push>> {
    let mut groups = BTreeMap::new();
    for &(owner, p) in &index.pushes {
        groups.entry(owner).or_insert_with(Vec::new).push(p);
    }
    groups
}

impl Network {
    #[cfg(test)]
    pub(crate) fn omit_spread_readers(omit: bool) {
        OMIT_READERS.set(omit);
    }

    /// A spread can be priced at a different station after a group splits, or after its owner disappears.
    /// Both generations of the pushes and both locations of a moved piece matter.
    pub(crate) fn spread_readers(
        &self,
        mut pieces: BTreeSet<u32>,
        mut boxes: Vec<[f64; 4]>,
        named: &[u32],
        previous: &Arc<Spreads>,
        held: &BTreeSet<u32>,
        bbox: impl Fn(u32) -> Option<[f64; 4]>,
        old_owner: impl Fn(u32) -> Option<u32>,
    ) -> BTreeSet<u32> {
        #[cfg(test)]
        if OMIT_READERS.get() {
            return BTreeSet::new();
        }
        let now = self.spread_all();
        if !Arc::ptr_eq(previous, &now) {
            let before = by_owner(previous);
            let after = by_owner(&now);
            for (a, b) in [(&before, &after), (&after, &before)] {
                for (owner, pushes) in a {
                    if b.get(owner) != Some(pushes) {
                        pieces.extend(pushes.iter().map(|p| p.piece));
                    }
                }
            }
        }
        let mut owners = BTreeSet::new();
        for e in &pieces {
            for index in [previous, &now] {
                owners.extend(index.on(*e).iter().map(|&i| index.pushes[i].0));
            }
        }
        // Any old pushes missing from the current station were already named by the comparison above.
        for &v in &owners {
            pieces.extend(self.live_stored_spread(v).iter().map(|p| p.piece));
        }
        boxes.extend(pieces.into_iter().filter_map(&bbox));
        let mut near = BTreeSet::new();
        let mut wide = vec![];
        let overlaps = |e, [x0, y0, x1, y1]: [f64; 4]| {
            bbox(e).is_some_and(|[a, b, c, d]| {
                let dx = super::frame::wrap_dx((a + c - x0 - x1) / 2.0);
                b <= y1 && d >= y0 && dx.abs() <= (c - a + x1 - x0) / 2.0
            })
        };
        for [x0, y0, x1, y1] in boxes {
            let pad = (LANE_REACH_M + PLATFORM_MAX as f64 / 2.0) * self.k_at(y0).max(self.k_at(y1));
            let area = [x0 - pad, y0 - pad, x1 + pad, y1 + pad];
            if let Some(edges) = self.grid.in_box(area) {
                near.extend(edges.into_iter().filter(|&e| overlaps(e, area)));
            } else {
                wide.push(area);
            }
        }
        // Boxes larger than the grid share one edge pass, with the same reach across the map seam.
        if !wide.is_empty() {
            near.extend((0..self.edge_count() as u32).filter(|&e| wide.iter().any(|&area| overlaps(e, area))));
        }

        let mut found = owners;
        found.extend(named);
        for e in near.into_iter().filter(|&e| self.edge_ok(e)) {
            found.extend(self.stops_cut_on(e));
            found.extend([self.edge_a[e as usize], self.edge_b[e as usize]]);
        }
        let mut groups = BTreeSet::new();
        for v in found {
            groups.extend(old_owner(v));
            if self.node_ok(v) && self.station_faced(v) {
                groups.insert(self.spread_node(v));
            }
        }
        let mut readers = groups.clone();
        for v in groups {
            if self.node_ok(v) {
                readers.extend(self.stored_spread_group(v).1);
            }
        }
        // Held sides price a new curve which can reach beyond every stored push.
        for &v in held {
            readers.insert(v);
            if self.node_ok(v) {
                let (active, off) = self.held_members(v, None);
                readers.extend(active);
                readers.extend(off);
            }
        }
        readers
    }
}

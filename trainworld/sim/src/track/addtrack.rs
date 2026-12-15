use super::net::{EdgeData, Issue, Network};
use super::tracks::{Join, TrackRec, MAX_TRACKS};
use super::world::join::vertices_of;

#[derive(Clone, Copy)]
pub(crate) enum Laying {
    Segment,
    Station(u32),
}

pub(super) struct NewTrack {
    pub left: bool,
    pub way: u8,
}

pub(super) struct Addition<'a> {
    pub edge: u32,
    pub data: EdgeData,
    pub news: Vec<NewTrack>,
    pub join: [Join; 2],
    // Empty for whole pieces, including pieces already cut for the edit.
    pub spans: &'a [(f64, f64)],
}

pub(super) type Added = (u32, EdgeData, Vec<(u8, usize)>, [bool; 2]);

impl Network {
    pub(super) fn segment_step(&self, node: u32, from: u32) -> Option<u32> {
        let p = &self.node_ports[node as usize];
        if p.n != 2 || p.side[0] == p.side[1] {
            return None;
        }
        let &c = p.ends().iter().find(|&&c| c >> 1 != from)?;
        let (i, j) = (from as usize, (c >> 1) as usize);
        (self.edge_tracks[i] == self.edge_tracks[j] && self.edge_kind[i] == self.edge_kind[j]).then_some(c)
    }

    /// T-4024: the segment through piece `edge`: its pieces in order (piece, whether it runs b to a), starting with
    /// `edge` itself run a to b, and its nodes end to end. It carries on through plain joints and stations into
    /// pieces of the same track count and kind, and stops at a junction (crossovers' ends among them), a track end,
    /// another count or kind, or a crossover.
    pub(super) fn track_segment(&self, edge: u32) -> (Vec<(u32, bool)>, Vec<u32>) {
        let mut run = vec![(edge, false)];
        let mut nodes = vec![self.edge_a[edge as usize], self.edge_b[edge as usize]];
        for back in [false, true] {
            loop {
                let (node, from) = if back { (nodes[0], run[0].0) } else { (*nodes.last().unwrap(), run.last().unwrap().0) };
                let Some(c) = self.segment_step(node, from) else { break };
                let e = c >> 1;
                if run.iter().any(|r| r.0 == e) {
                    break;
                }
                let far = self.end_node(e, 1 - (c & 1));
                if back {
                    run.insert(0, (e, c & 1 == 0));
                    nodes.insert(0, far);
                } else {
                    run.push((e, c & 1 == 1));
                    nodes.push(far);
                }
            }
        }
        (run, nodes)
    }

    pub(super) fn add_tracks_on<'a>(
        &self,
        run: impl IntoIterator<Item = Result<Addition<'a>, Issue>>,
        laying: Laying,
        planned: bool,
        check_tight: bool,
    ) -> Result<Vec<Added>, Issue> {
        let mut items = Vec::new();
        let mut windows = Vec::new();
        for piece in run {
            let Addition { edge: e, data: mut d, news, join, spans } = piece?;
            let mut recs = d.tracks.recs().to_vec();
            if let [single] = recs.as_mut_slice() {
                single.join = single.join.map(|j| if j.side().is_some() { Join::Auto } else { j });
            } else {
                // Freeze the old defaults before the new slots change them.
                for (r, way) in recs.iter_mut().zip(d.tracks.ways(self.right_hand)) {
                    r.way = way;
                }
            }
            let mut unused = (0..MAX_TRACKS as u8).filter(|&k| d.tracks.slot_of(k).is_none());
            let mut keys = Vec::with_capacity(news.len());
            for NewTrack { left, way } in news {
                let key = unused.next().ok_or(Issue::AddTrack { edge: e, why: "NoFit" })?;
                let slot = if left { 0 } else { recs.len() };
                recs.insert(slot, TrackRec {
                    key, way, partner: None, join, end: [0; 2], planned: planned && d.built,
                    held: false, set: false, opened: 0, off: None,
                });
                keys.push(key);
            }
            let slots: Vec<_> = keys.into_iter().map(|k| (k, recs.iter().position(|r| r.key == k).unwrap())).collect();
            if let &[(a, i), (b, j)] = slots.as_slice() {
                recs[i].partner = Some(b);
                recs[j].partner = Some(a);
            }
            let (tracks, strip) = self.beside(e, &d.tracks, d.tracks.laid_beside(recs), laying);
            d.tracks = tracks;
            items.push((e, d, slots, strip));
            windows.push(spans);
        }
        if items.len() > 1 && items.iter().any(|x| x.3.contains(&true)) {
            let mut refs: Vec<_> = items.iter_mut().map(|x| (x.0, &mut x.1, x.3)).collect();
            self.carry_platform_strip(&mut refs, laying);
            let strips: Vec<_> = refs.into_iter().map(|r| r.2).collect();
            for (item, strip) in items.iter_mut().zip(strips) {
                item.3 = strip;
            }
        }
        if check_tight {
            for ((e, d, slots, _), spans) in items.iter().zip(windows) {
                self.tight_for(*e, d, slots, spans)?;
            }
        }
        Ok(items)
    }

    fn tight_for(&self, e: u32, d: &EdgeData, slots: &[(u8, usize)], spans: &[(f64, f64)]) -> Result<(), Issue> {
        if d.pis.is_empty() && d.thru.is_empty() {
            return Ok(());
        }
        let editable;
        let shape = if d.thru.is_empty() {
            d
        } else {
            editable = self.editable_edge(e).ok_or(Issue::NoSuchEdge { edge: e })?;
            &editable
        };
        let fit = self.fit(&vertices_of(self, shape, &[]));
        let was = self.edge_recs[e as usize].outer_off_m();
        let min = d.kind.spec().min_radius - 1e-6;
        for (arc, &vertex) in fit.pieces.iter().zip(&fit.piece_at_vertex) {
            // A cut can keep only part of an arc, even when its midpoint is outside the window.
            if arc.k == 0.0 || !spans.is_empty() && !spans.iter().any(|&(a, b)| a < arc.s0 + arc.len && b > arc.s0) {
                continue;
            }
            let radius = fit.radius[vertex as usize];
            if radius - was >= min && slots.iter().any(|&(_, slot)| {
                let off = d.tracks.slot_off_m(slot);
                arc.k * off > 0.0 && radius - off.abs() < min
            }) {
                return Err(Issue::AddTrack { edge: e, why: "Tight" });
            }
        }
        Ok(())
    }
}

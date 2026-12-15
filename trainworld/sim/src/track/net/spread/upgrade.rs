use super::*;

impl Network {
    pub(crate) fn mark_legacy_stations(&mut self) {
        for i in 0..self.stations.len() {
            if let Some(s) = &self.stations[i] {
                let n = s.nodes[0];
                if self.is_unfaced_station(n) {
                    self.station_mut(n).unwrap().legacy = true;
                }
            }
        }
    }

    pub fn is_legacy_station(&self, n: u32) -> bool {
        self.station(n).is_some_and(|s| s.legacy) && self.is_unfaced_station(n)
    }

    pub(crate) fn is_unfaced_station(&self, n: u32) -> bool {
        if !self.node_ok(n) || self.platform_len(n) == 0 || self.trackless(n) || self.station_faced(n) {
            return false;
        }
        let nodes = match self.station_of(n) {
            Some(s) => self.station_nodes(s),
            None => std::slice::from_ref(&n),
        };
        nodes.iter().any(|&m| {
            self.node_ok(m)
                && self.anchor_of(m).is_some()
                && self.node_platforms(m).any(|(_, p)| {
                    matches!(p.at(), Some(PlatformAt::On { piece, key, face, .. })
                        if self.edge_ok(piece)
                            && (face & FACE_SIDES) == 0
                            && face_plan(face) == 0
                            && !face_blueprint(face)
                            && !self.is_looped_single(m, piece, key))
                })
        })
    }

    /// T-5226: number of unique legacy unfaced anchor stations in the network (counted by `spread_node`).
    pub fn legacy_station_count(&self) -> u32 {
        (0..self.node_count() as u32)
            .filter(|&n| self.node_ok(n) && self.spread_node(n) == n && self.is_legacy_station(n))
            .count() as u32
    }

    /// T-5226: `StationData` for stop node `m` with every unfaced non-looped `PlatformAt::On` promoted to its drawn face
    /// (preserving any `face_use`), or `None` if no platform changes.
    pub(crate) fn legacy_upgrade_data(&self, m: u32) -> Option<StationData> {
        let mut d = self.station_data(m)?;
        let right = Self::picture_right(self.node_heading[m as usize]);
        let mut changed = false;
        for p in d.at.all_mut() {
            let PlatformAt::On { piece, key, along: Where::Mid(m_s), face } = p else { continue };
            if !self.edge_ok(*piece)
                || (*face & FACE_SIDES) != 0
                || face_plan(*face) != 0
                || face_blueprint(*face)
                || self.is_looped_single(m, *piece, *key)
            {
                continue;
            }
            let Some(drawn) = self.drawn_face(*piece, *key, *m_s, right) else { continue };
            let u = face_use(*face, false).max(face_use(*face, true));
            *face = with_face_use(drawn, drawn == FACE_RIGHT, u);
            changed = true;
        }
        changed.then_some(d)
    }

    /// T-5226: sorted, deduplicated stop nodes of all unfaced stations overlapping `spans` (`(piece, mid, platform_len)`)
    /// on parallel lanes (`lanes_around`), expanded transitively across overlapping side-by-side unfaced stations so a
    /// coordinated quad or multi-pair cluster upgrades together.
    pub(crate) fn legacy_cluster_around_spans(&self, spans: &[(u32, f64, f64)]) -> Vec<u32> {
        let mut queue: Vec<(u32, f64, f64)> = spans.to_vec();
        let mut seen_roots: Vec<u32> = vec![];
        let mut out_nodes: Vec<u32> = vec![];
        let mut cursor = 0usize;
        while cursor < queue.len() {
            let (e, mid, plen) = queue[cursor];
            cursor += 1;
            if !self.edge_ok(e) || self.edge_vert(e).is_empty() || plen <= 0.0 {
                continue;
            }
            let half = plen / 2.0;
            let (sample, ds) = self.cover_sample(e, mid, half);
            let (lanes, _) = self.lanes_around(e, sample, plen);
            let mut lane_pieces: Vec<u32> = lanes.iter().map(|l| l.piece).collect();
            lane_pieces.sort_unstable();
            lane_pieces.dedup();
            for p in lane_pieces {
                for po in self.platforms_on(p, 0.0) {
                    let sm = self.spread_node(po.node);
                    if seen_roots.contains(&sm) || !self.is_unfaced_station(sm) {
                        continue;
                    }
                    let (m_nodes, m_plats) = self.station_plats(sm, false);
                    let overlaps = m_plats.iter().any(|&(mp, mk, mm, mh, _)| {
                        lanes.iter().any(|l| {
                            let lmid = if l.turned { l.chain + ds } else { l.chain - ds };
                            l.piece == mp && l.key == mk && mm - mh < lmid + half - 1e-6 && mm + mh > lmid - half + 1e-6
                        })
                    });
                    if !overlaps {
                        continue;
                    }
                    seen_roots.push(sm);
                    for &mn in &m_nodes {
                        if !out_nodes.contains(&mn) {
                            out_nodes.push(mn);
                        }
                        for c in self.platform_cover(mn) {
                            queue.push((c.piece, c.mid, self.platform_len(mn) as f64));
                        }
                    }
                }
            }
        }
        out_nodes.sort_unstable();
        out_nodes
    }

    /// T-5226: `legacy_cluster_around_spans` seeded from unfaced station `n` itself.
    pub(crate) fn legacy_cluster_of(&self, n: u32) -> Vec<u32> {
        if !self.is_unfaced_station(n) {
            return vec![];
        }
        let sn = self.spread_node(n);
        let nodes: Vec<u32> = match self.station_of(sn) {
            Some(s) => self.station_nodes(s).to_vec(),
            None => vec![sn],
        };
        let mut spans = vec![];
        for &mn in &nodes {
            for c in self.platform_cover(mn) {
                spans.push((c.piece, c.mid, self.platform_len(mn) as f64));
            }
        }
        let mut out = self.legacy_cluster_around_spans(&spans);
        for mn in nodes {
            if !out.contains(&mn) {
                out.push(mn);
            }
        }
        out.sort_unstable();
        out
    }
}

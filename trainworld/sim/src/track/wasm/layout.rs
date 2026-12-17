//! T-3982: a station's layout as the station tool's settings. The tool lays a station from its template, track count and
//! length (T-3963, T-4774), so reading those back from a station placed or drawn any way gives the settings that place
//! another like it, here or in another game (the bar's settings are the browser's, not a save's).

use super::draw::{TEMPLATE_ISLAND, TEMPLATE_OUTER, TEMPLATE_SIDE, TEMPLATE_SINGLE};
use super::*;
use crate::track::net::{face_planned, spread_face_swap, PlatformAt, Where, FACE_LEFT, FACE_RIGHT};
use crate::track::tracks::MAX_TRACKS;

impl TrackApi {
    /// The template and track count that lay station `n`'s platforms again: Single for one platform, Outer for two
    /// outer-facing platforms with bare tracks between them (count = track span), else Island where the leftmost
    /// covered track's platform has its edge toward the tracks beside it (`template_faces`), else Side (every station
    /// from before faces too). The count is the tracks with a platform among those side by side at the station
    /// (`lanes_around`, across pieces), so a station with a gap in its tracks gives the same number of platforms. None
    /// for no station, a port or a BRT station.
    pub(super) fn layout_of(&self, n: u32) -> Option<(u8, u8)> {
        let net = &self.w.net;
        if !net.node_ok(n) || net.platform_len(n) == 0 || net.station_berth(n).is_some() || net.station_road(n).is_some() {
            return None;
        }
        let fam = net.node_kind(n).spec().family;
        let nodes: Vec<u32> = net
            .station_of(n)
            .map_or(vec![n], |s| net.station_nodes(s).iter().copied().filter(|&m| net.node_kind(m).spec().family == fam).collect());
        // (a platform naming no track beside those that do is the second one a one-platform station on 3 or more tracks is given: left out)
        // every platform on a live piece's track: piece, key, its faces as that piece's own left and right, and the first one's place
        let (mut plats, mut first, mut by_node) = (vec![], None, 0usize);
        // T-5445: a by-track node station's tracks with a platform (node, axis slot)
        let mut slots: Vec<(u32, u8)> = vec![];
        for &m in &nodes {
            for (_, p) in net.node_platforms(m) {
                match p.at() {
                    Some(PlatformAt::On { piece, key, along: Where::Mid(mid), face }) if net.edge_ok(piece) => {
                        first = first.or(Some((piece, mid)));
                        plats.push((piece, key, face_planned(face)));
                    }
                    Some(PlatformAt::On { key, along: Where::End(_), .. }) => {
                        if !slots.contains(&(m, key)) {
                            slots.push((m, key));
                        }
                    }
                    _ => by_node += 1,
                }
            }
        }
        let Some((e, mid)) = first else {
            if !slots.is_empty() {
                // (slot platforms have no faces, so as a station from before faces: Side, or Single on one track)
                return Some(if slots.len() < 2 { (TEMPLATE_SINGLE, 1) } else { (TEMPLATE_SIDE, slots.len().clamp(2, MAX_TRACKS) as u8) });
            }
            // a station by its node's axis: one platform, or one each way
            return Some(if by_node <= 1 { (TEMPLATE_SINGLE, 1) } else { (TEMPLATE_SIDE, 2) });
        };
        let lanes: Vec<_> = net
            .lanes_around(e, mid, net.platform_len(n) as f64)
            .0
            .into_iter()
            .filter(|l| net.edge_kind[l.piece as usize].spec().family == fam)
            .collect();
        // each covered lane's index and faces as the left and right of `e`
        let lane_faces: Vec<(usize, u16)> = lanes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                plats
                    .iter()
                    .filter(|p| p.0 == l.piece && p.1 == l.key)
                    .map(|p| p.2)
                    .reduce(|a, b| a | b)
                    .map(|f| (i, if l.turned { spread_face_swap(f) } else { f }))
            })
            .collect();
        // (a network not derived yet has no lanes to read: count the tracks)
        let count = if lane_faces.is_empty() {
            let mut keys: Vec<(u32, u8)> = plats.iter().map(|p| (p.0, p.1)).collect();
            keys.sort();
            keys.dedup();
            keys.len()
        } else {
            lane_faces.len()
        };
        if count < 2 {
            return Some((TEMPLATE_SINGLE, 1));
        }
        // T-6316: two platforms with bare tracks between them, both facing out, read as Outer with their track span.
        if lane_faces.len() == 2 {
            let [(i0, f0), (i1, f1)] = [lane_faces[0], lane_faces[1]];
            if i1 - i0 >= 2 && f0 & FACE_LEFT != 0 && f0 & FACE_RIGHT == 0 && f1 & FACE_RIGHT != 0 && f1 & FACE_LEFT == 0 {
                return Some((TEMPLATE_OUTER, (i1 - i0 + 1).clamp(3, MAX_TRACKS) as u8));
            }
        }
        let lead = lane_faces.first().map(|x| x.1).unwrap_or(0);
        let template = if lead & FACE_RIGHT != 0 && lead & FACE_LEFT == 0 { TEMPLATE_ISLAND } else { TEMPLATE_SIDE };
        Some((template, count.clamp(2, MAX_TRACKS) as u8))
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-3982, T-6316: station `node`'s layout as the station tool's settings: [template (0 side, 1 island, 2 single, 3 outer), track
    /// count (2 to 16; 1 with single; 3 to 16 with outer)]. Empty for no station, a port or a BRT station.
    pub fn station_layout(&self, node: u32) -> Vec<f64> {
        self.layout_of(node).map_or(vec![], |(t, c)| vec![t as f64, c as f64])
    }
}

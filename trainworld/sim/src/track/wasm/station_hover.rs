//! T-7827: the station hover's shape, one box per run of tracks and the island between two, read by
//! `preview_boxes` and `preview_island`.

use super::*;
use crate::track::net::PlatformAt;

/// Numbers before each box's platform line in `preview_boxes`: `[piece, platform, rows, left, right, line length]`.
pub(super) const STATION_BOX_HEADER: usize = 6;

impl TrackApi {
    pub(super) fn clear_preview_shape(&mut self) {
        self.preview_boxes.clear();
        self.preview_island.clear();
    }

    /// The one box of a spot with no station plan: the platform as asked, on `edge` at `s`.
    pub(super) fn preview_bare(&mut self, edge: u32, s: f64, platform: u16) {
        let way = polylines::platform_way_in(&self.w.net, edge, s, platform, &[], false);
        self.push_preview_box(edge, platform, 0, [f64::NAN; 2], &way);
    }

    fn push_preview_box(&mut self, piece: u32, platform: u16, rows: usize, beside: [f64; 2], way: &[f64]) {
        let header: [f64; STATION_BOX_HEADER] = [piece as f64, platform as f64, rows as f64, beside[0], beside[1], way.len() as f64];
        self.preview_boxes.extend(header);
        self.preview_boxes.extend_from_slice(way);
    }

    /// `preview_boxes` (one per run of `plan`, with its `beside`) and `preview_island` (between two legs' boxes, by the
    /// built stations' rule) of the station planned on `edge`.
    pub(super) fn preview_shape(&mut self, edge: u32, s: f64, platform: u16, plan: &across::StationPlan, beside: &[[f64; 2]]) {
        if plan.runs.is_empty() {
            return self.preview_bare(edge, s, platform);
        }
        // each box's part: the only run is the hovered part's, else a run is its own leg's
        let parts: Vec<Option<&across::PlannedPiece>> = plan
            .runs
            .iter()
            .map(|run| match plan.runs.len() {
                1 => plan.parts.iter().find(|q| q.piece == edge || q.from == edge).or_else(|| plan.parts.first()),
                _ => plan.parts.iter().find(|q| q.piece == run[0].piece),
            })
            .collect();
        for (i, (run, part)) in plan.runs.iter().zip(&parts).enumerate() {
            let Some(part) = part else { continue };
            let way = self.preview_way_for(part, platform);
            self.push_preview_box(part.piece, part.place.platform(platform), run.len(), beside.get(i).copied().unwrap_or([f64::NAN; 2]), &way);
        }
        let [Some(a), Some(b)] = parts[..] else { return };
        // as on the map, only platforms of one station make an island
        if self.leg_station(a) != self.leg_station(b) {
            return;
        }
        // (in `plan.parts`' order, the order the click makes their nodes and so the built island's two sides)
        let swapped = plan.parts.first().is_some_and(|p| p.piece == b.piece);
        let (a, b) = if swapped { (b, a) } else { (a, b) };
        let (la, lb) = (self.island_leg(a, platform), self.island_leg(b, platform));
        let lanes_a = self.w.net.lanes_around(la.piece, la.mid, la.plat).0;
        if let Some((st, sa, sb)) = self.island_between(&la, &lanes_a, &lb, false) {
            let (ia, ib) = if swapped { (1.0, 0.0) } else { (0.0, 1.0) };
            self.preview_island = vec![ia, ib, st.turned as u8 as f64, sa as f64, sb as f64, st.a0, st.a1, st.b0, st.b1];
        }
    }

    /// The planned part's platforms as the built station will hold them: those it joins and those it adds.
    fn island_leg(&self, part: &across::PlannedPiece, platform: u16) -> across::wedge::IslandLeg {
        let net = &self.w.net;
        let joined = part.place.anchor().into_iter().flat_map(|m| net.node_platforms(m).filter_map(|(_, p)| p.at()));
        across::wedge::IslandLeg {
            piece: part.piece,
            mid: part.place.mid(),
            plat: part.place.platform(platform) as f64,
            slots: across::wedge::island_slots(net, part.piece, joined.chain(part.plats.iter().copied()), false),
        }
    }

    /// T-5770: `platform_way_in` for one planned part (resolved middle, length, and track keys).
    fn preview_way_for(&self, part: &across::PlannedPiece, platform: u16) -> Vec<f64> {
        let net = &self.w.net;
        let mut keys = part.place.anchor().map_or_else(Vec::new, |m| net.anchor_keys(m, part.piece));
        for &at in &part.plats {
            let PlatformAt::On { piece, key, .. } = at;
            if piece == part.piece {
                keys.push(key);
            }
        }
        keys.sort_unstable();
        keys.dedup();
        polylines::platform_way_in(net, part.piece, part.place.mid(), part.place.platform(platform), &keys, part.place.anchor().is_some_and(|m| net.over_crossovers(m)))
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// The boxes of the last `preview_station_pick` / `preview_station` call, one after another: `[piece, platform
    /// (m), rows of the pick on it, left, right, length of the line]` (`left` and `right`: the next track past the
    /// box's rows, `Network::beside_at`, in their offsets, NaN for none), then its platform line as `platform_way`
    /// packs it. Empty for non-edge previews.
    pub fn preview_boxes(&self) -> Vec<f64> {
        self.preview_boxes.clone()
    }
    /// The island between two of those boxes: `[box_a, box_b, turned, slot_a, slot_b, a0, a1, b0, b1]`, as
    /// `station_islands` has it for built ones; empty for none.
    pub fn preview_island(&self) -> Vec<f64> {
        self.preview_island.clone()
    }
}

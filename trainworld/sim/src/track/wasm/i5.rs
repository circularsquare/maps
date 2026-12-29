use super::*;
use crate::track::ends::LEAD_M;
use std::collections::{HashMap, HashSet};

// The points of a cut row cover only its own window. A shared stroke can lie
// between two tracks, so compare the routed samples before stroke grouping.
fn rail_gap(api: &TrackApi, row: &[f64], points: &[f64]) -> f64 {
    let net = &api.w.net;
    let (piece, key) = (row[3] as u32, row[4] as u8);
    let Some(t) = net.piece_tracks(piece).find(|&t| net.track(t).key == key) else { return f64::INFINITY };
    let rail = if row[8] as u32 & LINE_TURN != 0 {
        // A turn can follow a lead onto its neighbour instead of the bare rail.
        let Some(ls) = api.svc_geom(row[0] as u32) else { return f64::INFINITY };
        line_entry(net, ls, row[1] as usize, row[2] as usize, &net.leads_at(&[piece])).rail
    } else {
        net.track_rail(t)
    };
    let (from, to) = if row[5] == 0.0 { (row[6], row[7]) } else { (row[7], row[6]) };
    let mut expected = Vec::new();
    if rail.sample(from, to, &mut expected) != row[16] as usize {
        return f64::INFINITY;
    }
    let start = row[15] as usize * LINE_PT_STRIDE;
    expected.chunks_exact(PT_STRIDE).zip(points[start..].chunks_exact(LINE_PT_STRIDE)).map(|(q, p)| {
        let gap = (q[0] - p[0]).hypot(q[1] - p[1]) / net.k_at(q[1]);
        // max would discard a NaN when the next sample is valid.
        if gap.is_finite() { gap } else { f64::INFINITY }
    }).fold(0.0, f64::max)
}

#[wasm_bindgen]
impl TrackApi {
    /// I5 over this model's fresh line_polylines buffer. Pairs of row index and
    /// ground metres off the rail (-1 for a branch disconnected from its spine).
    pub fn i5_branch_breaks(&self, lines: &[f64]) -> Vec<f64> {
        let (rows, points) = lines[1..].split_at(lines[0] as usize * LINE_STRIDE);
        let mut out = Vec::new();
        let mut spine = HashSet::new();
        let mut ways = HashMap::<(u32, u32, u32), Vec<u32>>::new();
        let mut branches: Vec<(usize, &[f64], u32)> = Vec::new();
        for (i, row) in rows.chunks_exact(LINE_STRIDE).enumerate() {
            let flags = row[8] as u32;
            if flags & LINE_STROKE != 0 {
                continue;
            }
            let (line, a, b) = (row[0] as u32, row[11] as u32, row[12] as u32);
            if row[13] < 0.0 {
                spine.extend([(line, a), (line, b)]);
                continue;
            }
            let gap = rail_gap(self, row, points);
            if !(gap <= LEAD_M) {
                out.extend([i as f64, gap]);
            }
            if let Some((_, _, end)) = branches.last_mut().filter(|(_, first, _)| {
                first[0] == row[0] && first[1] == row[1] && first[13] == row[13]
            }) {
                *end = b;
            } else {
                branches.push((i, row, b));
            }
        }
        // Alternate platform ways share pieces and can run either way. Each
        // emitted piece has its own branch id, even inside a single way.
        for &(_, row, b) in &branches {
            if row[8] as u32 & LINE_ALT != 0 {
                let (line, run, a) = (row[0] as u32, row[1] as u32, row[11] as u32);
                ways.entry((line, run, a)).or_default().push(b);
                ways.entry((line, run, b)).or_default().push(a);
            }
        }
        let mut pending: Vec<_> = ways.keys().copied().filter(|&(l, _, n)| spine.contains(&(l, n))).collect();
        while let Some((l, r, n)) = pending.pop() {
            if let Some(next) = ways.remove(&(l, r, n)) {
                pending.extend(next.into_iter().map(|m| (l, r, m)));
            }
        }
        for (i, row, b) in branches {
            let (l, r, a) = (row[0] as u32, row[1] as u32, row[11] as u32);
            let detached = if row[8] as u32 & LINE_ALT != 0 {
                ways.contains_key(&(l, r, a))
            } else {
                !spine.contains(&(l, a)) && !spine.contains(&(l, b))
            };
            if detached {
                out.extend([i as f64, -1.0]);
            }
        }
        out
    }
}

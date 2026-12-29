//! Read-only per-piece delete stretches (T-7763): cuts each piece into the stretches the delete tool
//! highlights and clicks, sharing `plan_removal`'s cut loop (`links::plan_piece_removal`).

use super::links::{self, is_staying_node_station, node_station_has_slot};
use super::rebuild::WHOLE;
use super::*;
use crate::track::net::{PlatformAt, PlatformOn};

/// One contiguous stretch along a piece for either All tracks (`slot: None`) or one track (`Some(slot)`).
/// Positions (`from`, `to`, `spans`) are 2D plane arc-length fractions in `[0, 1]`, matching `fractionAlong`
/// and `trimPolylineLane` on the page.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct StretchRow {
    pub(super) slot: Option<u8>,
    pub(super) from: f64,
    pub(super) to: f64,
    pub(super) station: Option<u32>,
    pub(super) takes_platform: bool,
    pub(super) part_lo: u32,
    pub(super) part_hi: u32,
    pub(super) metres: f64,
    pub(super) spans: Vec<(f64, f64)>,
    pub(super) why: String,
}

#[wasm_bindgen]
impl TrackApi {
    /// T-7763: per-piece delete stretches for `edges`, for All tracks (`slot = -1`) and, when a piece has
    /// 2 or more tracks, each track alone (`slot = 0..n`).
    ///
    /// Wire format: repeated `(edge, row_count, rows...)` where each row is
    /// `[slot, from, to, station, takes_platform, part_lo, part_hi, metres, span_count, f0, f1..., why_len, utf16...]`.
    /// Sentinels: `slot = -1` (all tracks), `station = -1` (none), `part_lo = part_hi = -1` (whole piece).
    pub fn delete_stretches(&self, edges: &[u32]) -> Vec<f64> {
        let net = &self.w.net;
        let mut out = vec![];
        for &e in edges {
            if !net.edge_ok(e) {
                continue;
            }
            let rows = piece_stretches(net, e);
            out.push(e as f64);
            out.push(rows.len() as f64);
            for r in rows {
                out.push(r.slot.map_or(-1.0, |s| s as f64));
                out.push(r.from);
                out.push(r.to);
                out.push(r.station.map_or(-1.0, |s| s as f64));
                out.push(if r.takes_platform { 1.0 } else { 0.0 });
                out.push(if r.part_lo == WHOLE { -1.0 } else { r.part_lo as f64 });
                out.push(if r.part_hi == WHOLE { -1.0 } else { r.part_hi as f64 });
                out.push(r.metres);
                out.push(r.spans.len() as f64);
                for (f0, f1) in r.spans {
                    out.push(f0);
                    out.push(f1);
                }
                let why_u16: Vec<u16> = r.why.encode_utf16().collect();
                out.push(why_u16.len() as f64);
                out.extend(why_u16.into_iter().map(f64::from));
            }
        }
        out
    }
}

/// Convert ground chainage `s` along piece `e` to 2D plane arc-length fraction in `[0, 1]`.
pub(super) fn plane_frac(net: &Network, e: u32, s: f64) -> f64 {
    let len = net.edge_len[e as usize];
    if s <= 0.0 || len <= 0.0 {
        return 0.0;
    }
    if s >= len {
        return 1.0;
    }
    let pieces = net.edge_pieces(e);
    let total_plen: f64 = pieces.iter().map(|p| p.plen).sum();
    if pieces.is_empty() || total_plen <= 0.0 {
        return (s / len).clamp(0.0, 1.0);
    }
    let mut acc_p = 0.0;
    for (i, p) in pieces.iter().enumerate() {
        if i + 1 == pieces.len() || s <= p.s0 + p.len {
            let ds = (s - p.s0).clamp(0.0, p.len);
            return ((acc_p + p.plane_d(ds)) / total_plen).clamp(0.0, 1.0);
        }
        acc_p += p.plen;
    }
    1.0
}

pub(super) fn piece_stretches(net: &Network, e: u32) -> Vec<StretchRow> {
    let n = net.edge_recs[e as usize].n() as usize;
    let len = net.edge_len[e as usize];
    let cuts = net.pick_cuts(e);
    let plats = net.platforms_on(e, Network::PLATFORM_CLEAR_M);
    // Planned branches only stop a delete when a station stands inside the piece (docs/ui-building.md).
    let has_anchor = cuts.iter().any(|&(m, _)| net.host_at(m, e).is_none());

    let mut rows = rows_for_mode(net, e, len, n, &cuts, &plats, has_anchor, None);
    if n >= 2 {
        for s in 0..n as u8 {
            rows.extend(rows_for_mode(net, e, len, n, &cuts, &plats, has_anchor, Some(s)));
        }
    }
    rows
}

#[allow(clippy::too_many_arguments)]
fn rows_for_mode(
    net: &Network,
    e: u32,
    len: f64,
    n: usize,
    cuts: &[(u32, f64)],
    plats: &[PlatformOn],
    has_anchor: bool,
    mode_slot: Option<u8>,
) -> Vec<StretchRow> {
    let slots: Vec<u8> = match mode_slot {
        None => (0..n as u8).collect(),
        Some(s) => vec![s],
    };
    let base_subs = links::plan_piece_removal(net, e, &slots, None, &[], cuts, plats, None);

    // Every staying station that keeps at least one slot in `slots` on piece `e`, with its middle along `e`.
    let mut keepers: Vec<(u32, f64)> = vec![];
    for w in 0..2u32 {
        let m = net.end_node(e, w);
        if is_staying_node_station(net, m, &[]) && slots.iter().any(|&s| node_station_has_slot(net, m, e, w, s)) {
            keepers.push((m, if w == 0 { 0.0 } else { len }));
        }
    }
    for p in plats {
        if slots.iter().any(|&s| p.has_slot(net, e, s as usize)) {
            keepers.push((p.node, p.mid));
        }
    }
    keepers.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));

    let mut pts: Vec<f64> = vec![0.0, len];
    if has_anchor {
        pts.extend(cuts.iter().map(|&(_, s)| s.clamp(0.0, len)));
    }
    for sp in &base_subs {
        pts.push(sp.s0.clamp(0.0, len));
        pts.push(sp.s1.clamp(0.0, len));
    }
    for pair in keepers.windows(2) {
        if pair[0].0 != pair[1].0 {
            pts.push((0.5 * (pair[0].1 + pair[1].1)).clamp(0.0, len));
        }
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    let mut uniq: Vec<f64> = vec![];
    for x in pts {
        if uniq.last().is_none_or(|&prev| x - prev > 1e-6) {
            uniq.push(x);
        }
    }
    if uniq.len() < 2 {
        uniq = vec![0.0, len];
    } else {
        *uniq.last_mut().unwrap() = len;
    }

    let stops = |i: u32| {
        let node = cuts[i as usize].0;
        mode_slot.is_none_or(|slot| {
            net.host_at(node, e).is_some() || plats.iter().any(|p| p.node == node && p.has_slot(net, e, slot as usize))
        })
    };
    let stretch_end = |mut hi: u32| {
        while hi < cuts.len() as u32 && !stops(hi) {
            hi += 1;
        }
        hi
    };
    let mut out: Vec<StretchRow> = vec![];
    for w in uniq.windows(2) {
        let (a, b) = (w[0], w[1]);
        let mid = 0.5 * (a + b);

        let kept = base_subs.iter().find(|sp| sp.s0 <= mid && mid <= sp.s1).is_some_and(|sp| sp.drop.len() < slots.len());
        let nearest = |x: &&(u32, f64), y: &&(u32, f64)| {
            (x.1 - mid).abs().total_cmp(&(y.1 - mid).abs()).then(x.0.cmp(&y.0))
        };
        let mut station = if kept { keepers.iter().min_by(nearest).map(|x| x.0) } else { None };

        let (part_lo, mut part_hi) = if !has_anchor {
            (WHOLE, WHOLE)
        } else {
            let k = cuts.iter().filter(|c| c.1 < mid).count() as u32;
            let mut lo = k;
            while lo > 0 && !stops(lo - 1) {
                lo -= 1;
            }
            let hi = stretch_end(k);
            if lo == 0 && hi == cuts.len() as u32 { (WHOLE, WHOLE) } else { (lo, hi) }
        };

        let mut plan_parts: Option<Vec<u32>> = if part_lo == WHOLE { None } else { Some((part_lo..=part_hi).collect()) };
        // Two cuts can leave too little room even outside the whole piece's platform spans.
        // Between branches take the next stretch too. Only an adjacent station can own a short gap.
        let mut partial = None;
        if !kept {
            if let Some(parts) = &mut plan_parts {
                let left = part_lo.checked_sub(1).map(|i| cuts[i as usize].0);
                let branch = |m| net.host_at(m, e).is_some();
                loop {
                    let subs = links::plan_piece_removal(net, e, &slots, Some(parts), &[], cuts, plats, None);
                    let right = cuts.get(part_hi as usize).map(|c| c.0);
                    if subs.iter().any(|sp| !sp.drop.is_empty()) {
                        partial = Some(subs);
                        break;
                    }
                    if !left.is_some_and(branch) || !right.is_some_and(branch) {
                        station = keepers.iter()
                            .filter(|&&(m, s)| left.map_or(s <= 0.0, |l| m == l) || right.map_or(s >= len, |r| m == r))
                            .min_by(nearest).map(|x| x.0);
                        partial = Some(subs);
                        break;
                    }
                    let next = part_hi + 1;
                    part_hi = stretch_end(next);
                    parts.extend(next..=part_hi);
                }
            }
        }

        // Match `oneway::through_station` for one-track rows on a station's kept span.
        let mut takes_platform = false;
        let mut dropped_platform = None;
        if let (Some(slot), Some(at)) = (mode_slot, station) {
            if let Some(old) = net.station_data(at).filter(|d| d.berth.is_none() && d.road.is_none()) {
                let key = net.edge_recs[e as usize].recs()[slot as usize].key;
                let found = if net.home_of(at).map(|x| x.0) == Some(e) {
                    old.at.iter().copied().find(|q| matches!(q, PlatformAt::On { piece, key: k, .. } if *piece == e && *k == key))
                } else {
                    None
                };
                let drop = found.is_some_and(|q| old.at.iter().any(|x| *x != q));
                takes_platform = drop;
                if drop {
                    dropped_platform = Some((at, slot));
                }
                if net.anchor_of(at).map(|x| x.0) == Some(e) && (found.is_none() || drop) {
                    let i = cuts.iter().position(|x| x.0 == at).unwrap_or(0) as u32;
                    if let Some(ks) = plan_parts.as_mut().filter(|ks| ks.iter().any(|&k| k == i || k == i + 1)) {
                        ks.extend([i, i + 1]);
                        ks.sort_unstable();
                        ks.dedup();
                    }
                }
            }
        }

        if dropped_platform.is_some() || (kept && plan_parts.is_some()) {
            partial = Some(links::plan_piece_removal(net, e, &slots, plan_parts.as_deref(), &[], cuts, plats, dropped_platform));
        }
        let subs = partial.as_ref().unwrap_or(&base_subs);

        let any_change = subs.iter().any(|sp| !sp.drop.is_empty());
        let ramps = links::ramps_off_cuts(net, e, subs);
        let (spans, metres, why) = if !any_change {
            (vec![], 0.0, issue_kind(net, &Issue::StationTrack { edge: e }))
        } else if let Some(err) = (1..subs.len()).rev().find_map(|i| net.split_joint_with(e, subs[i].s0, ramps.as_deref()).err()) {
            (vec![], 0.0, issue_kind(net, &err))
        } else {
            let raw = links::shown_spans(subs, n, slots.len());
            let metres = raw.iter().map(|&(s0, s1)| s1 - s0).sum();
            let spans = raw.into_iter().map(|(s0, s1)| (plane_frac(net, e, s0), plane_frac(net, e, s1))).collect();
            (spans, metres, String::new())
        };

        let from = plane_frac(net, e, a);
        let to = plane_frac(net, e, b);
        if let Some(last) = out.last_mut() {
            if last.station == station
                && last.takes_platform == takes_platform
                && last.part_lo == part_lo
                && last.part_hi == part_hi
                && last.spans == spans
                && last.why == why
            {
                last.to = to;
                continue;
            }
        }
        out.push(StretchRow { slot: mode_slot, from, to, station, takes_platform, part_lo, part_hi, metres, spans, why });
    }
    if let Some(first) = out.first_mut() {
        first.from = 0.0;
    }
    if let Some(last) = out.last_mut() {
        last.to = 1.0;
    }
    out
}

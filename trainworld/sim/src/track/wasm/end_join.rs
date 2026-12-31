//! A route must aim at the same rails it will join, even if fitting changes its lean.
use super::draw::{carry_on, end_pick, laid_tracks, leaving, link_pick, pick_window, stroke_lean, stroke_view};
use super::*;
use crate::track::net::conns::{fan_pairs, group_by_place, nearest_pairs, preferred_side, BundleWiden, PickedEnd};

#[derive(Default)]
pub(super) enum Write {
    #[default]
    Auto,
    Link,
    Pick,
    Carry { groups: Vec<(f64, Vec<usize>)>, mapped: Vec<(usize, usize)> },
    Widen(BundleWiden),
    Trial { split: bool, pairs: Vec<(usize, PickedEnd)> },
}

#[derive(Default)]
pub(super) struct EndJoin {
    pub row: Vec<PickedEnd>,
    pub write: Write,
    pub th: f64,
}

fn middle(row: &[PickedEnd]) -> f64 {
    let (lo, hi) = row.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), e| (l.min(e.place), h.max(e.place)));
    if row.is_empty() { 0.0 } else { (lo + hi) / 2.0 }
}

impl EndJoin {
    pub fn aim(&self) -> f64 { middle(&self.row) }
}

fn single_track_pick(net: &Network, r: &Resolved, (th, mine): (f64, f64)) -> Option<PickedEnd> {
    let p = &net.ports_at(r.node);
    let mut across_multi: Vec<(u32, usize, f64)> = vec![];
    let mut same_side: Vec<(u32, usize, f64, bool)> = vec![];
    let left_of = |x: f64, y: f64| th.cos() * (y - r.y) - th.sin() * (x - r.x);
    for (j, &c) in p.ends().iter().enumerate() {
        if net.linked_onto(r.node, p, j).is_some() {
            continue;
        }
        let (e, which) = (c >> 1, (c & 1) as usize);
        let (pcs, len) = (net.edge_pieces(e), net.edge_len[e as usize]);
        if pcs.is_empty() {
            continue;
        }
        let h = net.bearing_at(r.node, c)?;
        let cos = (h - th).cos();
        if cos <= 0.0 {
            if net.edge_recs[e as usize].n() >= 2 {
                across_multi.push((e, which, -cos));
            }
        } else {
            let d = len.min(crate::track::net::RANK_D);
            let s = net.port_s(r.node, c);
            let (x, y, _) = geom::pos_at(pcs, if which == 0 { (s + d).min(len) } else { (s - d).max(0.0) });
            same_side.push((e, which, left_of(x, y), net.edge_recs[e as usize].n() >= 2));
        }
    }
    if across_multi.is_empty() {
        return None;
    }
    let target_of = |e: u32, w: usize, slot: usize| -> PickedEnd {
        let s_end = net.port_s(r.node, e << 1 | w as u32);
        let recs = &net.edge_recs[e as usize];
        let key = recs.recs()[slot].key;
        // T-3609 / T-5172: a double that currently tapers into an unjoined single draws both tracks at 0 at the
        // node, but untapers to its own track offsets once a second single splits it.
        let off_m = if recs.n() == 2
            && net.track_off_at(e, recs.recs()[0].key, s_end).gap(net.track_off_at(e, recs.recs()[1].key, s_end)).abs() < 1e-3
        {
            recs.slot_off_m(slot)
        } else {
            net.track_off_at(e, key, s_end)
        };
        let offset_m = net.place_past(r.node, e << 1 | w as u32, off_m);
        PickedEnd { edge: e, w, slot, place: offset_m }
    };
    // T-3609 / T-5194: when no track slot was explicitly picked and double track splits into singles
    // (only singles on the route's side), take the track on the route's own side so the legs don't cross.
    if across_multi.len() == 1 && !same_side.is_empty() && same_side.iter().all(|s| !s.3) {
        let (e_d, w_d, _) = across_multi[0];
        if net.edge_recs[e_d as usize].n() == 2 {
            let want_left = if same_side.iter().all(|s| mine > s.2) {
                Some(true)
            } else if same_side.iter().all(|s| mine < s.2) {
                Some(false)
            } else {
                None
            };
            if let Some(left) = want_left {
                let t0 = target_of(e_d, w_d, 0);
                let t1 = target_of(e_d, w_d, 1);
                let pick_t = if (t0.place >= t1.place) == left { t0 } else { t1 };
                return Some(pick_t);
            }
        }
    }
    end_pick(net, r.node, (th, mine), None, 1, false)?.slots.first().copied()
}

impl TrackApi {
    pub(super) fn end_join(&self, r: &Resolved, other: &Resolved, out: &[Pi], (pick, toward): (Option<TrackPick>, (f64, f64)), tracks: u8, quad: bool) -> EndJoin {
        let net = &self.w.net;
        if r.dirs.is_empty() || r.dirs.len() > 2 { return EndJoin::default(); }
        let k = tracks as usize;
        let (th, mine) = leaving(net, r, out);
        let lean = stroke_lean(mine);
        let answer = |row, write| EndJoin { row, write, th };
        let drawn = || {
            let laid = laid_tracks(tracks, self.route_pitch, &[], self.quad_ways(tracks, net.right_hand));
            (0..k).map(|i| laid.slot_off_m(i).own_line_m()).collect::<Vec<_>>()
        };
        if !quad {
            if let Some(all) = carry_on(net, r, th, pick) {
                let groups = group_by_place(all.slots.iter().enumerate().map(|(i, e)| (e.place, i)));
                let targets: Vec<_> = groups.iter().map(|g| g.0).collect();
                let mid = middle(&all.slots);
                let wide: Vec<_> = drawn().into_iter().map(|x| x + mid).collect();
                let mapped = fan_pairs(&wide, &targets, preferred_side(lean, net.side_of(all.slots[0].edge)));
                return answer(all.slots, Write::Carry { groups, mapped });
            }
            if k == 1 {
                if let Some((c, slot)) = link_pick(net, r, th, pick) {
                    if !other.ops.iter().any(|o| matches!(o, Op::Split { edge, .. } if *edge == c >> 1)) {
                        return answer(vec![at_node(net, r.node, c, slot)], Write::Link);
                    }
                }
            }
        }
        if let Some(edge) = r.split_orig(net, other) {
            let s = net.project(edge, r.x, r.y).0.clamp(0.0, net.edge_len[edge as usize]);
            let along = (geom::pos_at(net.edge_pieces(edge), s).2 - th).cos() >= 0.0;
            let recs = net.edge_recs[edge as usize].recs();
            let n = recs.len();
            let prefer = preferred_side(lean, net.side_of(edge));
            let window = pick.and_then(|pk| pick_window(net, pk, edge, k, s, toward));
            let slots = window.unwrap_or_else(|| {
                if k == 1 { vec![if (prefer > 0.0) == along { 0 } else { n - 1 }] }
                else { (0..n).map(|i| if along { i } else { n - 1 - i }).collect() }
            });
            let mut ends: Vec<_> = slots.into_iter().map(|slot| {
                let place = net.place_seen(None, net.track_off_at(edge, recs[slot].key, s), along);
                PickedEnd { edge, slot, w: usize::from(along), place }
            }).collect();
            // Platform clearance can force departure opposite to the pointer's heading.
            ends.sort_by(|a, b| b.place.total_cmp(&a.place));
            let places: Vec<_> = ends.iter().map(|e| (e.place, false)).collect();
            let pairs: Vec<_> = nearest_pairs(&drawn(), &places, lean, net.side_of(edge)).into_iter().map(|(i, j)| (i, ends[j])).collect();
            let row = pairs.iter().map(|p| p.1).collect();
            return answer(row, Write::Trial { split: true, pairs });
        }
        if !net.node_ok(r.node) { return EndJoin::default(); }
        if !quad && r.ops.is_empty() {
            let row = if k == 1 && pick.is_none() {
                single_track_pick(net, r, (th, mine)).map(|e| vec![e])
            } else {
                let view = if pick.is_some() { stroke_view(toward.0 - r.x, toward.1 - r.y, &r.dirs) } else { (th, mine) };
                end_pick(net, r.node, view, pick, k, false).map(|p| p.slots)
            };
            if let Some(row) = row { return answer(row, Write::Pick); }
            if let Some(widen) = net.bundle_widen(r.node, th, k, lean) {
                let c = widen.edge << 1 | widen.w as u32;
                let row = widen.pairs.iter().map(|&(_, slot)| at_node(net, r.node, c, slot)).collect();
                return answer(row, Write::Widen(widen));
            }
        }

        let node = r.node;
        let sign = if (th - net.node_heading[node as usize]).cos() >= 0.0 { 1.0 } else { -1.0 };
        let mut across = vec![];
        for (x, edge, slot, w) in net.meet_ends(node, &[]) {
            if x.onto || x.side == u8::from(sign > 0.0) { continue; }
            let end = at_node(net, node, edge << 1 | w as u32, slot);
            across.push((end, (sign * x.pos, x.loose)));
        }
        across.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
        let active: Vec<_> = across.iter().filter(|x| !x.1.1).collect();
        let port = |e: PickedEnd| e.edge << 1 | e.w as u32;
        let mut ports: Vec<_> = across.iter().map(|x| port(x.0)).collect();
        ports.sort_unstable();
        ports.dedup();
        // Compiled positions keep branches in order even when their rails share one point.
        let bundle = active.len() == k && active.iter().any(|x| port(x.0) != port(active[0].0))
            && (k >= 3 || (active[0].0.place - active[1].0.place).abs() >= TRACK_PITCH_M / 2.0);
        let mine = drawn();
        let mut pairs = vec![];
        let mut row = vec![];
        let mut best = None;
        for c in ports {
            let group: Vec<_> = across.iter().filter(|x| if bundle { !x.1.1 } else { port(x.0) == c }).collect();
            let places: Vec<_> = group.iter().map(|x| x.1).collect();
            let start = pairs.len();
            pairs.extend(nearest_pairs(&mine, &places, lean, net.side_of(c >> 1)).into_iter().map(|(i, j)| (i, group[j].0)));
            let rank = if group.len() == k { 2 } else if group.len() > k { 1 } else { 0 };
            let straight = net.bearing_at(node, c).map(|h| -(h - th).cos());
            let score = (rank, straight);
            if start < pairs.len() && best.is_none_or(|old| score >= old) {
                best = Some(score);
                row = pairs[start..].iter().map(|p| p.1).collect();
            }
            if bundle { break; }
        }
        answer(row, if net.port_count(node) < 2 { Write::Auto } else { Write::Trial { split: false, pairs } })
    }
}

fn at_node(net: &Network, node: u32, c: u32, slot: usize) -> PickedEnd {
    let edge = c >> 1;
    let key = net.edge_recs[edge as usize].recs()[slot].key;
    let place = net.place_past(node, c, net.track_off_at(edge, key, net.port_s(node, c)));
    PickedEnd { edge, slot, w: (c & 1) as usize, place }
}

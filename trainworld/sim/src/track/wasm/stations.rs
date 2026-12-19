//! Station placement, templates, previews, naming, binding, lengthening and removal exports.

use super::*;
use super::crossovers::Laid;
use crate::track::net::{PlatformAt, PlatformsAt};
use crate::track::world::{carry_lines, TrackRemap};
use std::cell::OnceCell;
use std::collections::BTreeMap;

const END_PAD: f64 = 3.0;

fn anchor_mid(s: f64, len: f64) -> f64 {
    (s.clamp(0.0, len) * 1000.0).round() / 1000.0
}

fn end_mid(len: f64, platform: u16) -> f64 {
    (platform as f64 / 2.0 + END_PAD).min(len / 2.0)
}

fn from_end(len: f64, at_b: bool, offset: f64) -> f64 {
    if at_b { len - offset } else { offset }
}

fn anchor_cut(net: &Network, edge: u32, mid: f64) -> u32 {
    net.cuts_of(edge).partition_point(|c| c.1 < mid) as u32
}

fn may_loop_anchor(net: &Network, e: u32, plat_count: usize) -> bool {
    net.edge_recs[e as usize].n() == 1 && !matches!(net.edge_way(e), 1 | 2) && (plat_count == 0 || plat_count >= 2)
}

fn carry_platforms<'a>(keys: &[u8], hop_piece: u32, hop_keys: &[u8], hop_flip: bool, plats: impl IntoIterator<Item = &'a mut PlatformAt>) -> [Option<u8>; crate::track::tracks::MAX_TRACKS] {
    let mut mapped = [None; crate::track::tracks::MAX_TRACKS];
    for (&old, &new) in keys.iter().zip(hop_keys) { mapped[old as usize] = Some(new); }
    for PlatformAt::On { piece, key, face, .. } in plats {
        *piece = hop_piece;
        *key = mapped[*key as usize].expect("anchor track on its home piece");
        if hop_flip { *face = crate::track::net::spread_face_swap(*face); }
    }
    mapped
}

pub(super) struct EndSlide { pub home: u32, pub s: f64, pub hop: Option<(u32, Vec<u8>, bool)>, pub away_stop: Option<(u32, u32, f64, crate::track::net::Meets)> }

// Cut splits through paths. A terminus moving into the run leaves the old tail beyond its new cut.
fn trim_terminus(line: &mut LineData, node: u32, edge: u32, k: u32) {
    use crate::track::net::{path_dir, path_part};
    for (run, path) in line.runs.iter().zip(std::iter::once(&mut line.path).chain(line.back.iter_mut().map(|b| &mut b.path))) {
        if run.first().is_some_and(|s| s.node == node) {
            if let Some(i) = path.iter().position(|&p| path_edge(p) == edge && path_part(p) == k + 1 - path_dir(p)) {
                path.drain(..i);
            }
        }
        if run.last().is_some_and(|s| s.node == node) {
            if let Some(i) = path.iter().rposition(|&p| path_edge(p) == edge && path_part(p) == k + path_dir(p)) {
                path.truncate(i + 1);
            }
        }
    }
}

/// Packed row layout for `station_pick` (`app/src/workers/infoRows.ts`): header `[joined, count, island]`, then 8 per track.
pub(super) const STATION_PICK_HEADER: usize = 3;
pub(super) const STATION_PICK_STRIDE: usize = 8;

/// Resolved middle, length, and joined/snapped station for one planned piece (`TrackApi::planned_mid`).
pub(super) struct PlannedMid {
    pub mid: f64,
    pub platform: u16,
    pub anchor: Option<u32>,
    pub joined: Option<u32>,
    pub snapped: Option<u32>,
}

#[wasm_bindgen]
impl TrackApi {
    /// A blueprint station: on an existing node (kind 1, `id`), or inside edge `id` near (x, y) (kind 2, the station
    /// tool's, T-4037; 3 the same) as an anchor, the track left whole (a station within a split's reach of a bare track
    /// end still goes on that end). Kind 4 splits the edge there instead, as stations were placed before T-4037
    /// (old saves hold such stations; tests compare the two).
    pub fn add_station(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, name: String) -> u32 {
        self.station_at(kind, id, x, y, platform, name, false, self.old_pick())
    }

    /// T-3963, T-6316: `add_station` with the station tool's template (`TEMPLATE_SIDE`, `TEMPLATE_ISLAND`, `TEMPLATE_SINGLE`, `TEMPLATE_OUTER`) and
    /// the pointer (px, py), which picks the tracks (`pick_plan`); `set_station_one` is not read. T-4774: `count`, the
    /// tracks Side platforms, Outer and an island cover (2-16, 3-16 for Outer).
    #[allow(clippy::too_many_arguments)]
    pub fn add_station_as(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, name: String, template: u8, count: u8, px: f64, py: f64) -> u32 {
        self.station_at(kind, id, x, y, platform, name, false, Pick { template, count, pt: Some([px, py]), room: true })
    }

    /// T-3963: `preview_station` for `add_station_as`.
    #[allow(clippy::too_many_arguments)]
    pub fn preview_station_as(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, template: u8, count: u8, px: f64, py: f64) -> u32 {
        self.station_at(kind, id, x, y, platform, String::new(), true, Pick { template, count, pt: Some([px, py]), room: true })
    }

    /// T-5163, T-5253: combined hover preview for `add_station_as` on an edge (`STATION_KIND`).
    /// Validates placement without full-network cost scans (`trial_check`) and returns `[ok, ...station_pick rows]`
    /// (`ok` is `1.0` when accepted, `0.0` when refused with `issue_kinds()` holding the reasons) while reusing
    /// `project`, `lanes_around`, `pick_plan`, and `wedge_parts`. Returns empty when no pick can be resolved.
    #[allow(clippy::too_many_arguments)]
    pub fn preview_station_pick(&mut self, edge: u32, x: f64, y: f64, platform: u16, template: u8, count: u8, px: f64, py: f64) -> Vec<f64> {
        self.preview_way.clear();
        if !self.w.net.edge_ok(edge) {
            self.refuse(Issue::NoSuchEdge { edge });
            return vec![];
        }
        let pick = Pick { template, count, pt: Some([px, py]), room: true };
        let s = self.w.net.project(edge, x, y).0;
        let st = StationData { platform, name: String::new(), named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own: String::new(), road: None, at: Default::default(), id: None };
        let plan = match self.resolve_edge_pick(edge, s, platform, pick) {
            Ok(p) => p,
            Err(i) => {
                self.preview_way = polylines::platform_way_in(&self.w.net, edge, s, platform, &[]);
                self.refuse(i);
                return vec![];
            }
        };
        let (ok, rows) = match plan {
            across::EdgePlan::Lanes { lanes, parts } => {
                self.preview_way = self.preview_way_for(edge, s, platform, &parts, true);
                let ok = if self.w.net.move_plan.touches_edge(&self.w.net, edge) || parts.iter().any(|p| self.w.net.move_plan.touches_edge(&self.w.net, p.0)) {
                    self.refuse(Issue::PendingMove);
                    false
                } else {
                    self.place_planned(&parts, &st, true, true, pick) == 0
                };
                // Refused previews run `fast_spread = false` so `pick_pushes` drops unbuildable spreads cleanly.
                let rows = self.station_pick_with(edge, s, platform, &lanes, &parts, ok, pick);
                (ok, rows)
            }
            across::EdgePlan::Wedge(parts) => {
                let planned = self.parts_to_planned(&parts, pick.room);
                self.preview_way = self.preview_way_for(edge, s, platform, &planned, false);
                let ok = if self.w.net.move_plan.touches_edge(&self.w.net, edge) || planned.iter().any(|p| self.w.net.move_plan.touches_edge(&self.w.net, p.0)) {
                    self.refuse(Issue::PendingMove);
                    false
                } else {
                    self.place_planned(&planned, &st, true, true, pick) == 0
                };
                let rows = self.station_pick_wedge(edge, s, platform, &parts, pick);
                (ok, rows)
            }
        };
        let mut out = Vec::with_capacity(1 + rows.len());
        out.push(if ok { 1.0 } else { 0.0 });
        out.extend(rows);
        out
    }

    /// T-3963, T-4827, T-5062: the station tool's preview of `add_station_as` inside edge `edge` near (x, y): the
    /// station it would add a platform to (-1 for a new one), the track count, then per track from the left looking
    /// a to b its platform's two ends (x0, y0, x1, y1, world frame, T-5090: at the track's current pre-spread drawn
    /// position), its way (1 a to b, 2 b to a, 3 both), 0 where it gets no platform, 1 a new one, 2 one the station
    /// has, and its offset left of the hovered piece's centre line (m; as drawn there: eased, ramped, then pushed, for
    /// the ghost box). Where the window covers pieces beside, the rows are every track side by side across those
    /// pieces. Empty where nothing would be placed on the piece (refused, a node).
    #[allow(clippy::too_many_arguments)]
    pub fn station_pick(&self, edge: u32, x: f64, y: f64, platform: u16, template: u8, count: u8, px: f64, py: f64) -> Vec<f64> {
        let net = &self.w.net;
        if !net.edge_ok(edge) || net.move_plan.touches_edge(net, edge) {
            return vec![];
        }
        let pick = Pick { template, count, pt: Some([px, py]), room: true };
        let s = net.project(edge, x, y).0;
        match self.resolve_edge_pick(edge, s, platform, pick) {
            Ok(across::EdgePlan::Lanes { lanes, parts }) => {
                if parts.iter().any(|p| net.move_plan.touches_edge(net, p.0)) {
                    return vec![];
                }
                self.station_pick_with(edge, s, platform, &lanes, &parts, false, pick)
            }
            Ok(across::EdgePlan::Wedge(parts)) => {
                if parts.iter().any(|p| net.move_plan.touches_edge(net, p.0)) {
                    return vec![];
                }
                self.station_pick_wedge(edge, s, platform, &parts, pick)
            }
            Err(_) => vec![],
        }
    }

    /// T-5429: the piece station `node`'s slots (`station_slots`) count on and where along it the station stands, m
    /// (`Network::slot_place`: an anchor's own piece, a by-track node station's), then each platform's key (the line
    /// buttons' `place`) and its slot on that piece, in pairs; empty for any other node.
    pub fn station_slot_place(&self, node: u32) -> Vec<f64> {
        let net = &self.w.net;
        let Some((e, s)) = net.slot_place(node) else { return vec![] };
        let mut out = vec![e as f64, s];
        for (_, p) in net.node_platforms(node) {
            if let Some((a, slot)) = p.at().and_then(|a| Some((a, net.slot_on(node, e, a)?))) {
                out.extend([a.place() as f64, slot as f64]);
            }
        }
        out
    }

    /// Drawn lateral offsets (m, left looking a to b) of every slot of station `node`'s piece at the station
    /// (`Network::station_slot_offs`), in slot order; empty for any other node.
    pub fn station_slot_offs(&self, node: u32) -> Vec<f64> {
        self.w.net.station_slot_offs(node)
    }

    /// T-4857, T-5063, T-5429: the slots (from the left looking a to b along `station_slot_place`'s piece,
    /// `station_pick`'s order) of the tracks a station's non-blueprint platforms are on, ascending; empty where its
    /// platforms name no tracks. The map draws one box per contiguous run of slots (`anchorSpans` / `platformSpans`).
    pub fn station_slots(&self, node: u32) -> Vec<u8> {
        self.slots_held(node, false)
    }

    /// T-5066: the slots (`station_slots`'s order) of a constructed station's platforms still in the blueprint
    /// (`face_blueprint`), ascending; empty for any other node. The map draws a blueprint box over them.
    pub fn station_planned_slots(&self, node: u32) -> Vec<u8> {
        if !self.w.net.station_built(node) {
            return vec![];
        }
        self.slots_held(node, true)
    }

    /// T-5092, T-4998: each track of home-piece station `node`'s piece that has a platform of `node`, as `(slot, faces)`
    /// pairs sorted by slot from the left looking a to b: `faces` has `FACE_LEFT` (1) for a laid platform edge left of
    /// that track and `FACE_RIGHT` (2) right of it (0 on legacy single track before faces, so the map uses its drawn
    /// side), plus bits 2-3 (left edge) and 4-5 (right edge) for each laid edge's use (`face_use`: 0 both, 1 board, 2
    /// alight). Empty for stations without a home piece, ports, BRT stations and single-track passing loops.
    pub fn station_faces(&self, node: u32) -> Vec<u8> {
        use crate::track::net::{face_use, with_face_use, FACE_LEFT, FACE_RIGHT, FACE_SIDES};
        let net = &self.w.net;
        if !net.node_ok(node) || net.platform_len(node) == 0 || net.station_berth(node).is_some() || net.station_road(node).is_some() {
            return vec![];
        }
        let Some((e, _)) = net.home_of(node) else { return vec![] };
        let recs = &net.edge_recs[e as usize];
        let n = recs.n() as usize;
        let mut by_slot: Vec<(u8, u8)> = vec![];
        let mut on_single = 0usize;
        for (_, p) in net.node_platforms(node) {
            let Some(PlatformAt::On { piece, key, face: pf, .. }) = p.at() else { continue };
            if piece != e || crate::track::net::face_blueprint(pf) {
                continue;
            }
            on_single += 1;
            let Some(slot) = recs.slot_of(key) else { continue };
            let f = if pf & FACE_SIDES != 0 {
                let sides = pf & FACE_SIDES;
                let mut out = sides;
                if sides & FACE_LEFT != 0 {
                    out |= pf & 0x0c;
                }
                if sides & FACE_RIGHT != 0 {
                    out |= pf & 0x30;
                }
                out as u8
            } else if n >= 2 {
                let side = if 2 * (slot as usize) < n { FACE_LEFT } else { FACE_RIGHT };
                let u = face_use(pf, false).max(face_use(pf, true));
                with_face_use(side, side == FACE_RIGHT, u) as u8
            } else {
                (pf & 0x3c) as u8
            };
            if let Some(x) = by_slot.iter_mut().find(|x| x.0 == slot) {
                x.1 |= f;
            } else {
                by_slot.push((slot, f));
            }
        }
        if n == 1 && on_single > 1 {
            return vec![];
        }
        by_slot.sort_unstable_by_key(|x| x.0);
        let mut out = Vec::with_capacity(by_slot.len() * 2);
        for (slot, f) in by_slot {
            out.push(slot);
            out.push(f);
        }
        out
    }

    /// T-5226: whether `node` is a legacy unfaced anchor station whose platforms can be upgraded to take up space.
    pub fn station_legacy(&self, node: u32) -> bool {
        self.w.net.is_legacy_station(node)
    }

    /// T-5226: number of legacy unfaced anchor stations in the network.
    pub fn legacy_station_count(&self) -> u32 {
        self.w.net.legacy_station_count()
    }

    /// T-5226: upgrade legacy station `node` (and any overlapping side-by-side legacy partners in its `lanes_around`
    /// cluster) to modern faced platforms that take up space, for free. 0 on success; otherwise `issue_kinds()` says why.
    pub fn upgrade_legacy_station(&mut self, node: u32) -> u32 {
        if !self.w.net.is_legacy_station(node) {
            return 0;
        }
        let cluster = self.w.net.legacy_cluster_of(node);
        let ops: Vec<Op> = cluster
            .into_iter()
            .filter_map(|m| self.w.net.legacy_upgrade_data(m).map(|d| Op::Station { node: m, data: Some(d) }))
            .collect();
        if ops.is_empty() {
            return 0;
        }
        self.unrefused(|a| a.commit(Op::Batch(ops), EditMode::free(false)))
    }

    /// T-5226: upgrade every legacy unfaced anchor station that has room to spread, for free, in one undoable edit;
    /// stations without room are skipped. Returns `[upgraded, failed]` station counts.
    pub fn upgrade_all_legacy_stations(&mut self) -> Vec<u32> {
        self.pay_owed();
        let roots: Vec<u32> = (0..self.w.net.node_count() as u32)
            .filter(|&n| self.w.net.node_ok(n) && self.w.net.spread_node(n) == n && self.w.net.is_legacy_station(n))
            .collect();
        if roots.is_empty() {
            return vec![0, 0];
        }
        let mut visited: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut invs: Vec<Op> = vec![];
        let mut good_ops: Vec<Op> = vec![];
        let (mut upgraded, mut failed) = (0u32, 0u32);
        for root in roots {
            if visited.contains(&root) || !self.w.net.is_legacy_station(root) {
                continue;
            }
            let cluster = self.w.net.legacy_cluster_of(root);
            let mut cluster_roots: Vec<u32> = cluster.iter().map(|&m| self.w.net.spread_node(m)).collect();
            cluster_roots.sort_unstable();
            cluster_roots.dedup();
            let count = cluster_roots.iter().filter(|&&r| self.w.net.is_legacy_station(r)).count() as u32;
            for &r in &cluster_roots {
                visited.insert(r);
            }
            let ops: Vec<Op> = cluster
                .into_iter()
                .filter_map(|m| self.w.net.legacy_upgrade_data(m).map(|d| Op::Station { node: m, data: Some(d) }))
                .collect();
            if ops.is_empty() {
                continue;
            }
            match self.w.sketch_spread(Op::Batch(ops.clone())) {
                Ok(inv) => {
                    invs.push(inv);
                    good_ops.extend(ops);
                    upgraded += count;
                }
                Err(_) => {
                    failed += count;
                }
            }
        }
        for inv in invs.into_iter().rev() {
            self.w.unsketch(inv);
        }
        if !good_ops.is_empty() && self.unrefused(|a| a.commit(Op::Batch(good_ops), EditMode::free(false))) != 0 {
            return vec![0, upgraded + failed];
        }
        vec![upgraded, failed]
    }

    /// Whether `add_station` with these arguments would succeed, without doing it (T-311): the
    /// placement ghost's colour. The same code as `add_station` with the edit tried and rolled
    /// back, so the ghost and the click agree on every check and on the construction price
    /// (T-4249: the services as they are, `attempt`). 0 when it would work; otherwise
    /// `issue_kinds()` says why.
    pub fn preview_station(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16) -> u32 {
        self.station_at(kind, id, x, y, platform, String::new(), true, self.old_pick())
    }

    /// An edit, or with `dry` a trial of it: checked as a real edit is, then rolled back. T-4249: the
    /// trial leaves the services as they are (`trial_light`): rebuilding them (every bus line and way
    /// back on a station, the settle, the retiming) made a station's ghost check cost more than the
    /// edit itself (25-80 ms on her Asia save), and a click arriving meanwhile waited behind it.
    /// T-4272: no money check, as the click is never refused for money (`run_answered`).
    pub(super) fn attempt(&mut self, op: Op, dry: bool) -> u32 {
        self.attempt_with(op, dry, false, &[])
    }

    pub(super) fn attempt_with(&mut self, op: Op, dry: bool, fast_check: bool, want: &[u32]) -> u32 {
        if !dry {
            return self.run_answered(op);
        }
        if fast_check {
            return match self.w.trial_check(op, |_| ()) {
                Ok(()) => {
                    self.station_cost = 0.0;
                    self.issues.clear();
                    self.money_short = None;
                    0
                }
                Err(e) => self.done(Err(e)),
            };
        }
        match self.w.trial_light(op, |w| {
            if want.is_empty() {
                return None;
            }
            let rails = polylines::rail_polylines_in(&w.net, want);
            let offs = want
                .iter()
                .filter(|&&e| w.net.edge_ok(e))
                .flat_map(|&e| w.net.platforms_on(e, 0.0))
                .next()
                .map(|p| w.net.station_slot_offs(p.node))
                .unwrap_or_default();
            Some((rails, offs))
        }) {
            Ok((r, drawn)) => {
                if let Some((rails, offs)) = drawn {
                    self.preview_rails = rails;
                    self.preview_slot_offs = offs;
                }
                self.station_cost = r.cost_after - r.cost_before;
                self.issues.clear();
                self.money_short = None;
                0
            }
            Err(e) => self.done(Err(e)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn station_at(&mut self, kind: u32, id: u32, x: f64, y: f64, platform: u16, name: String, dry: bool, pick: Pick) -> u32 {
        if dry {
            self.preview_way.clear();
        }
        let own = if dry { String::new() } else { self.new_own(&name) };
        let mut st = StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own, road: None, at: Default::default(), id: None };
        // On quad track only the pair clicked gets the station (T-1687); one level with it on the
        // pair beside lends its name, so the two read as one station.
        if kind == 1 {
            if !self.w.net.node_ok(id) {
                return self.refuse(Issue::NoSuchNode { node: id });
            }
            if self.w.net.move_plan.touches_node(&self.w.net, id) {
                return self.refuse(Issue::PendingMove);
            }
            if self.w.net.platform_len(id) > 0 {
                return self.refuse(Issue::StationPorts { node: id });
            }
            let first = self.w.net.node_ports[id as usize].ends().first().map(|&c| {
                let (e, which) = (c >> 1, c & 1);
                (e, if which == 0 { 0.0 } else { self.w.net.edge_len[e as usize] })
            });
            if !dry {
                if let Some((e, s)) = first {
                    if let Some(n) = self.station_beside(e, s) {
                        st.name = self.w.net.station_name(n).to_string();
                        st.named = self.w.net.station_named(n);
                        st.own = self.w.net.station_own(n).to_string();
                    }
                }
            }
            if pick.room {
                if !matches!(self.w.net.ports_at(id).n, 1 | 2) {
                    return self.refuse(Issue::StationPorts { node: id });
                }
                let (e, s) = first.unwrap();
                if self.w.net.move_plan.touches_edge(&self.w.net, e) {
                    return self.refuse(Issue::PendingMove);
                }
                return self.station_on_edge(e, s, platform, st, dry, pick);
            }
            // Legacy node-station builder: tests and tools only; nothing in the game calls it.
            return self.station_ops(None, &[(u32::MAX, id as f64, vec![])], &st, dry, false, pick, &[]);
        }
        if !self.w.net.edge_ok(id) {
            return self.refuse(Issue::NoSuchEdge { edge: id });
        }
        if self.w.net.move_plan.touches_edge(&self.w.net, id) {
            return self.refuse(Issue::PendingMove);
        }
        let s = self.w.net.project(id, x, y).0;
        if !dry {
            if let Some(n) = self.station_beside(id, s) {
                st.name = self.w.net.station_name(n).to_string();
                st.named = self.w.net.station_named(n);
                st.own = self.w.net.station_own(n).to_string();
            }
        }
        if kind == 4 {
            if dry {
                self.preview_way = polylines::platform_way_in(&self.w.net, id, s, platform, &[]);
            }
            // Legacy split-station builder: tests and tools only; nothing in the game calls it.
            return self.station_ops(None, &[(id, s, vec![])], &st, dry, false, pick, &[]);
        }
        self.station_on_edge(id, s, platform, st, dry, pick)
    }

    fn station_on_edge(&mut self, id: u32, s: f64, platform: u16, st: StationData, dry: bool, pick: Pick) -> u32 {
        let plan = match self.resolve_edge_pick(id, s, platform, pick) {
            Ok(p) => p,
            Err(i) => {
                if dry {
                    self.preview_way = polylines::platform_way_in(&self.w.net, id, s, platform, &[]);
                }
                return self.refuse(i);
            }
        };
        let (planned, level_beside) = match plan {
            across::EdgePlan::Lanes { parts, .. } => (parts, true),
            across::EdgePlan::Wedge(parts) => (self.parts_to_planned(&parts, pick.room), false),
        };
        if dry {
            self.preview_way = self.preview_way_for(id, s, platform, &planned, level_beside);
        }
        if planned.iter().any(|p| self.w.net.move_plan.touches_edge(&self.w.net, p.0)) {
            return self.refuse(Issue::PendingMove);
        }
        self.place_planned(&planned, &st, dry, false, pick)
    }

    /// Resolve a planned station's middle, platform length, and joined/snapped station on piece `p` near chainage `sp`
    /// (shared by `station_pick_with`, `station_pick_wedge`, and `preview_way_for`).
    pub(super) fn planned_mid(&self, p: u32, sp: f64, platform: u16, level_beside: bool) -> PlannedMid {
        let net = &self.w.net;
        if let Some(m) = self.anchor_joined(p, sp, platform) {
            if let Some((_, mid)) = net.anchor_of(m) {
                return PlannedMid { mid, platform: net.platform_len(m), anchor: Some(m), joined: Some(m), snapped: Some(m) };
            }
        }
        let end = self.bare_end_at(p, sp, platform);
        if end.is_none() && level_beside {
            if let Some((m, level)) = self.beside_level(p, sp, platform) {
                return PlannedMid { mid: level, platform, anchor: None, joined: self.joins_into(m).then_some(m), snapped: Some(m) };
            }
        }
        let mid = end.map_or(sp, |(at_b, _, covered)| {
            let keys: Vec<_> = net.edge_recs[p as usize].recs().iter().map(|t| t.key).collect();
            self.end_slide(p, sp, at_b, covered, &keys, platform).filter(|sl| sl.home == p).map_or_else(|| {
                let len = net.edge_len[p as usize];
                let offset = end_mid(len, platform);
                (sp + if at_b { covered - offset } else { offset - covered }).clamp(0.0, len)
            }, |sl| sl.s)
        });
        PlannedMid { mid, platform, anchor: None, joined: None, snapped: None }
    }

    /// T-5770: `platform_way_in` for the station planned on `edge` (resolved middle, length, and track keys).
    fn preview_way_for(&self, edge: u32, s: f64, platform: u16, planned: &[across::PlannedPiece], level_beside: bool) -> Vec<f64> {
        let net = &self.w.net;
        let Some(&(p, sp, ref plats)) = planned.iter().find(|q| q.0 == edge).or_else(|| planned.first()) else {
            return polylines::platform_way_in(net, edge, s, platform, &[]);
        };
        let pm = self.planned_mid(p, sp, platform, level_beside);
        let mut keys = pm.anchor.map_or_else(Vec::new, |m| net.anchor_keys(m, p));
        for &at in plats {
            let PlatformAt::On { piece, key, .. } = at;
            if piece == p {
                keys.push(key);
            }
        }
        keys.sort_unstable();
        keys.dedup();
        polylines::platform_way_in(net, p, pm.mid, pm.platform, &keys)
    }

    /// The station on the pair beside edge `e` (quad track) whose platform is level with chainage `s`.
    pub(super) fn station_beside(&self, e: u32, s: f64) -> Option<u32> {
        let (f, fs) = self.pair_beside(e, s)?;
        let net = &self.w.net;
        let (x, y, _) = geom::pos_at(net.edge_pieces(f), fs);
        // the stations at that piece's ends, or on it as anchors (T-4037)
        [net.edge_a[f as usize], net.edge_b[f as usize]]
            .into_iter()
            .filter(|&n| net.is_station(n))
            .chain(net.platforms_on(f, 0.0).into_iter().map(|p| p.node))
            .map(|n| (n, crate::track::frame::wrap_dx(net.node_x[n as usize] - x).hypot(net.node_y[n as usize] - y)))
            .filter(|&(n, d)| d <= net.platform_len(n) as f64 / 2.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| n)
    }

    /// A station on open ground (T-794): a straight piece of new track between two free `ends` (as
    /// `add_route`'s, both kind 0) and a station at its middle, one undoable edit. The piece's ends
    /// are ordinary loose ends. On quad (`tracks` 4) one piece of 4 tracks with a platform on each (T-4776). 0 when placed;
    /// otherwise `issue_kinds()` says why.
    pub fn add_free_station(&mut self, ends: &[f64], tracks: u8, platform: u16, name: String) -> u32 {
        self.free_station(ends, tracks, platform, name, false)
    }

    /// Whether `add_free_station` would succeed, tried and rolled back (the ghost); `station_cost`
    /// then holds what it would add to the blueprint, US$M.
    pub fn preview_free_station(&mut self, ends: &[f64], tracks: u8, platform: u16) -> u32 {
        self.free_station(ends, tracks, platform, String::new(), true)
    }

    /// What the last station tried (`preview_*station`) or placed adds to the blueprint, US$M.
    pub fn station_cost(&self) -> f64 {
        self.station_cost
    }

    /// T-4214: the station nodes the last `add_station` or `add_free_station` placed (none when refused).
    pub fn last_stations(&self) -> Vec<u32> {
        self.last_stations.clone()
    }

    /// T-4214: name stations placed before their name was known (the page sends a station at its
    /// click and its name when the name lookup ends): each of `nodes` still a station with no name
    /// takes `name`, as it would have at its placing (and as its own name where new stations start
    /// unbound; not a BRT station's or a port's). Outside the undo history: an undo of the placing
    /// takes the station away whatever it is called, and its redo brings it back as it was then.
    /// How many it named.
    pub fn name_new_stations(&mut self, nodes: &[u32], name: String) -> u32 {
        let mut n = 0;
        for &node in nodes {
            let Some(old) = self.w.net.station_data(node) else { continue };
            if !old.name.is_empty() || name.is_empty() {
                continue;
            }
            let own = if old.own.is_empty() && old.road.is_none() && old.berth.is_none() { self.new_own(&name) } else { old.own.clone() };
            if self.w.net.set_station(node, Some(StationData { name: name.clone(), own, ..old })).is_ok() {
                n += 1;
            }
        }
        if n > 0 {
            // (a name moves no track, platform or service: nothing is derived again, and the next state reads the rows)
            let _ = self.w.net.take_touch();
            self.touched.note(&crate::track::world::Dirty { nodes: nodes.to_vec(), ..Default::default() });
            self.kept.note_records(&[], nodes);
        }
        n
    }

    pub(super) fn free_station(&mut self, ends: &[f64], tracks: u8, platform: u16, name: String, dry: bool) -> u32 {
        self.preview_rails.clear();
        self.preview_slot_offs.clear();
        if ends.len() < 10 || ends[0] != 0.0 || ends[5] != 0.0 {
            return self.refuse(Issue::Geom { edge: u32::MAX, issue: GeomIssue::ZeroLeg(0) });
        }
        // through: two pairs' express pair (`old_quads`) gets its own ends beside the drawn pair's
        // a platform is level, so the piece never ramps over track it crosses; free stations never inherit track-tool arrows
        let keep = (self.route_tangent, self.route_ramp, std::mem::take(&mut self.route_laid_ways));
        (self.route_tangent, self.route_ramp) = (true, false);
        let r = self.route_op(ends, &[], tracks, false);
        (self.route_tangent, self.route_ramp, self.route_laid_ways) = keep;
        let (route, _, nn, ne) = match r {
            Ok(v) => v,
            Err(i) => return self.refuse(i),
        };
        let inv = match self.w.sketch(route.clone(), false) {
            Ok(inv) => inv,
            Err(e) => {
                self.release(&nn, &ne);
                return self.done(Err(e));
            }
        };
        let (mx, my) = ((ends[2] + ends[7]) / 2.0, (ends[3] + ends[8]) / 2.0);
        let mid = ne.iter().filter(|&&e| self.w.net.edge_ok(e)).map(|&e| (e, self.w.net.project(e, mx, my))).min_by(|a, b| a.1 .1.total_cmp(&b.1 .1)).map(|(e, (s, _))| (e, s));
        // a piece this short crossing other track flat would put the crossing at the platform's end
        let flat = self.w.net.crossings.iter().any(|c| matches!(c.kind, CrossKind::Flat(_)) && (ne.contains(&c.e1) || ne.contains(&c.e2)));
        self.w.unsketch(inv);
        if flat {
            self.release(&nn, &ne);
            return self.refuse(Issue::PlatformCrossing { node: u32::MAX });
        }
        let Some((e, s)) = mid else {
            self.release(&nn, &ne);
            return self.refuse(Issue::Geom { edge: u32::MAX, issue: GeomIssue::ZeroLeg(0) });
        };
        let own = self.new_own(&name);
        let st = StationData { platform, name, named: false, built: false, off: false, upgrades: 0, berth: None, day: 0, one: 0, fare: 0, own, road: None, at: Default::default(), id: None };
        // T-4776, T-5295: faced pick on the new piece's tracks so loose ends spread cleanly via Stop::Loose
        let pick = if self.station_one.is_some() {
            Pick { template: TEMPLATE_SINGLE, count: 1, pt: self.station_one, room: true }
        } else {
            Pick { template: TEMPLATE_SIDE, count: tracks.max(2), pt: Some([mx, my]), room: true }
        };
        let want: &[u32] = if dry { &ne } else { &[] };
        let r = self.station_ops(Some(&route), &[(e, s, vec![])], &st, dry, true, pick, want);
        if r != 0 || dry {
            self.release(&nn, &ne);
        }
        r
    }

    /// Stations splitting edges at chainages, one undoable edit (`add_station`). The joints of a
    /// drawn route (T-244, T-418) within a platform's reach go first: the pieces become one edge
    /// again, so the platform has room. `(u32::MAX, node, [])` puts one on an existing node instead.
    /// `route`: new track laid first in the same edit (`add_free_station`, T-794), sketched while
    /// the stations are planned on it. T-4037: `anchor`, a station inside a piece is an anchor (`anchor_ops`) and
    /// leaves the track whole.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn station_ops(&mut self, route: Option<&Op>, planned: &[across::PlannedPiece], st: &StationData, dry: bool, anchor: bool, pick: Pick, drawn_want: &[u32]) -> u32 {
        self.station_ops_with(route, planned, st, dry, anchor, false, pick, drawn_want)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn station_ops_with(&mut self, route: Option<&Op>, planned: &[across::PlannedPiece], st: &StationData, dry: bool, anchor: bool, fast_check: bool, pick: Pick, drawn_want: &[u32]) -> u32 {
        let mut ops = vec![];
        let sketched = match route {
            Some(r) => match self.w.sketch(r.clone(), false) {
                Ok(inv) => {
                    ops.push(r.clone());
                    Some(inv)
                }
                Err(e) => return self.done(Err(e)),
            },
            None => None,
        };
        let (mut nodes, mut edges, mut made) = (vec![], vec![], vec![]);
        let mut failed = None;
        let mut may_loop = route.is_some();
        let mut placed_spans: Vec<(u32, f64, f64)> = vec![];
        let facing = (anchor && route.is_none()).then(|| self.facing_island_partner(planned, st.platform, pick)).flatten();
        let mut partner_faced = false;
        for (e, s, plats) in planned {
            let (e, s) = (*e, *s);
            // T-3740: a new station takes its neighbours' fare zone, in the same edit (one Ctrl+Z)
            let fare = if st.fare != 0 || dry {
                st.fare
            } else if e == u32::MAX {
                let n = s as usize;
                self.neighbour_fare(self.w.net.node_x[n], self.w.net.node_y[n])
            } else {
                let (x, y, _) = geom::pos_at(self.w.net.edge_pieces(e), s);
                self.neighbour_fare(x, y)
            };
            let mut st = StationData { one: 0, fare, ..st.clone() };
            // T-3963: a platform placed over an anchor adds its platforms to that station
            if let Some(m) = (anchor && e != u32::MAX).then(|| self.anchor_joined(e, s, st.platform)).flatten() {
                let want = if !plats.is_empty() {
                    plats.clone()
                } else {
                    match self.pick_plan(e, s, &self.own_lanes(e, s), pick) {
                        Ok(mut v) => v.pop().map_or(vec![], |x| x.2),
                        Err(i) => {
                            failed = Some(i);
                            break;
                        }
                    }
                };
                match self.join_op(m, &want, pick.room) {
                    Ok(op) => {
                        if let Some((me, mm)) = self.w.net.anchor_of(m) {
                            placed_spans.push((me, mm, self.w.net.platform_len(m) as f64));
                        }
                        ops.push(op);
                        made.push(m);
                        continue;
                    }
                    Err(i) => {
                        failed = Some(i);
                        break;
                    }
                }
            }
            if route.is_none() && anchor && e != u32::MAX {
                if let Some(end) = self.bare_end_at(e, s, st.platform) {
                    match self.anchor_clear_of(e, s, end, plats, &st, &ops, pick) {
                        Ok((node, placed, home, home_s, n_plats)) => {
                            may_loop |= may_loop_anchor(&self.w.net, home, n_plats);
                            placed_spans.push((home, home_s, st.platform as f64));
                            nodes.push(node);
                            made.push(node);
                            ops.extend(placed);
                            continue;
                        }
                        Err(i) => { failed = Some(i); break; }
                    }
                }
            }
            // T-5034: level with a station on the tracks beside, in it where it can take them;
            // T-5166: otherwise auto-join a facing side-platform station across a qualifying island gap (no mid snap).
            let mut plats_buf: Option<Vec<PlatformAt>> = None;
            let s = match (anchor && e != u32::MAX).then(|| self.beside_level(e, s, st.platform)).flatten() {
                Some((m, level)) => {
                    st = self.joining(m, &st);
                    level
                }
                None => {
                    if let Some(fj) = facing.filter(|_| e != u32::MAX) {
                        st = self.joining(fj.partner, &st);
                        if fj.our_piece == e && fj.our_face != 0 {
                            let mut v = plats.clone();
                            for p in &mut v {
                                let PlatformAt::On { piece, key, face, .. } = p;
                                if *piece == e && *key == fj.our_key && *face & crate::track::net::FACE_SIDES == 0 {
                                    *face = fj.our_face & crate::track::net::FACE_SIDES;
                                }
                            }
                            plats_buf = Some(v);
                        }
                        if !partner_faced && self.joins_into(fj.partner) {
                            partner_faced = true;
                            if let Some(mut pd) = self.w.net.station_data(fj.partner) {
                                if across::wedge::lay_missing_face(&self.w.net, &mut pd, fj.partner_piece, fj.partner_slot, fj.partner_face, true) {
                                    ops.push(Op::Station { node: fj.partner, data: Some(pd) });
                                }
                            }
                        }
                    }
                    s
                }
            };
            let plats = plats_buf.as_deref().unwrap_or(plats.as_slice());
            if e == u32::MAX {
                // Legacy node-station builder: tests and tools only; nothing in the game calls it.
                let n = s as u32;
                match self.one_for_node(u32::MAX, n as f64, pick) {
                    Ok(one) => st.one = one,
                    Err(i) => {
                        failed = Some(i);
                        break;
                    }
                }
                may_loop |= st.one == 0;
                let p = self.w.net.ports_at(n);
                if p.n == 1 {
                    let (pe, which) = (p.ends()[0] >> 1, p.ends()[0] & 1);
                    let ps = if which == 0 { 0.0 } else { self.w.net.edge_len[pe as usize] };
                    if let Some((more, _)) = self.w.unjoin_near_after(pe, ps, st.platform as f64 + 2.0, &ops) {
                        ops.extend(more);
                    }
                }
                ops.push(Op::Station { node: n, data: Some(st) });
                made.push(n);
                continue;
            }
            if !anchor {
                // Legacy split-station builder: tests and tools only; nothing in the game calls it.
                match self.one_for_node(e, s, pick) {
                    Ok(one) => st.one = one,
                    Err(i) => {
                        failed = Some(i);
                        break;
                    }
                }
                may_loop |= st.one == 0 && self.w.net.edge_recs[e as usize].n() == 1 && !matches!(self.w.net.edge_way(e), 1 | 2);
                let (node, new_edge) = (self.w.net.alloc_node(), self.w.net.alloc_edge());
                nodes.push(node);
                edges.push(new_edge);
                ops.extend([Op::Split { edge: e, s, node, new_edge }, Op::Station { node, data: Some(st) }]);
                made.push(node);
                continue;
            }
            let want = (!plats.is_empty()).then_some(plats);
            may_loop |= may_loop_anchor(&self.w.net, e, plats.len());
            match self.anchor_ops(e, s, &st, &ops, pick, want) {
                Ok((node, placed)) => {
                    placed_spans.push((e, s, st.platform as f64));
                    nodes.push(node);
                    made.push(node);
                    ops.extend(placed);
                }
                Err(i) => {
                    failed = Some(i);
                    break;
                }
            }
        }
        // T-5226: auto-upgrade any adjacent overlapping unfaced stations so the new station spreads cleanly with them.
        if failed.is_none() && pick.room && anchor && !placed_spans.is_empty() {
            for lm in self.w.net.legacy_cluster_around_spans(&placed_spans) {
                if ops.iter().any(|o| matches!(o, Op::Station { node, .. } if *node == lm)) {
                    continue;
                }
                if let Some(d) = self.w.net.legacy_upgrade_data(lm) {
                    ops.push(Op::Station { node: lm, data: Some(d) });
                }
            }
        }
        if let Some(inv) = sketched {
            self.w.unsketch(inv);
        }
        let mut looped = false;
        let r = match failed {
            Some(i) => self.done(Err(vec![i])),
            None => {
                // Only two-way single-track stations with platforms both ways can trigger a passing loop;
                // skip the extra sketch+unsketch round-trip on multi-track, one-way, or single-platform placements.
                let ops = if may_loop {
                    let (ops, fresh) = self.with_loops(ops, &made);
                    looped = !fresh.0.is_empty();
                    nodes.extend(fresh.0);
                    edges.extend(fresh.1);
                    ops
                } else {
                    ops
                };
                let laid = if !dry && self.turnbacks_enabled() {
                    let mut touched = vec![];
                    for &(e, s, _) in planned {
                        if e == u32::MAX {
                            let n = s as u32;
                            if self.w.net.node_ok(n) {
                                touched.extend(self.w.net.node_ports[n as usize].ends().iter().map(|&p| p >> 1));
                            }
                        } else {
                            touched.push(e);
                        }
                    }
                    touched.sort_unstable();
                    touched.dedup();
                    self.relay_station_ops(&ops, &touched)
                } else {
                    Laid::default()
                };
                let mut want = drawn_want.to_vec();
                if !want.is_empty() {
                    want.extend_from_slice(&edges);
                }
                // R36 / Track 9: if the commit check refuses a re-laid crossover, fall back to the station alone.
                if !laid.ops.is_empty() {
                    let mut all = ops.clone();
                    all.extend(laid.ops);
                    if self.attempt_with(Op::Batch(all), dry, fast_check, &want) == 0 {
                        self.placed_turnbacks.extend(laid.placed);
                        0
                    } else {
                        self.release(&laid.nodes, &laid.edges);
                        self.attempt_with(Op::Batch(ops), dry, fast_check, &want)
                    }
                } else {
                    self.release(&laid.nodes, &laid.edges);
                    self.attempt_with(Op::Batch(ops), dry, fast_check, &want)
                }
            }
        };
        if r != 0 || dry {
            self.release(&nodes, &edges);
        }
        if !dry {
            self.last_stations = if r == 0 { made } else { vec![] };
        }
        // T-6067: a passing loop laid for the station moves with it, so room is measured on the track that is there: the
        // one planned platform's walk without the loop, a station on a node walked from that end of a piece there (-1
        // where it is free there, or there is no one piece to walk)
        if r != 0 && looped {
            let net = &self.w.net;
            let clear = crate::track::net::Network::platform_clear(st.platform);
            let at_node = |n: u32| {
                let c = *net.node_ports.get(n as usize)?.ends().first()?;
                let e = c >> 1;
                Some((e, if c & 1 == 0 { 0.0 } else { net.edge_len[e as usize] }))
            };
            let on = match planned {
                [(e, mid, at)] if net.edge_ok(*e) => Some((*e, *mid, at.as_slice())),
                // (all the piece's tracks: a node station's platforms may be on its other piece)
                [(e, n, _)] if *e == u32::MAX && net.node_ok(*n as u32) => at_node(*n as u32).map(|(e, mid)| (e, mid, &[][..])),
                _ => None,
            };
            let room = on.map_or(-1.0, |(e, mid, at)| {
                let mut keys: Vec<u8> = at.iter().map(|&PlatformAt::On { key, .. }| key).collect();
                keys.sort_unstable();
                keys.dedup();
                if keys.is_empty() {
                    keys = net.edge_recs[e as usize].recs().iter().map(|t| t.key).collect();
                }
                let sides = net.platform_walk_from(e, mid, &keys, clear);
                match sides.and_then(|s| net.room_issue(u32::MAX, e, mid, &keys, &s, clear)) {
                    Some(Issue::PlatformRoom { room, .. }) => room,
                    _ => -1.0,
                }
            });
            for i in &mut self.issues {
                if let Issue::PlatformRoom { room: x, .. } = i {
                    *x = room;
                }
            }
        }
        // a split refused on a ramp is the platform's ramp, said as such (T-1964)
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::SplitPoint { .. })) {
            let net = &self.w.net;
            let ramp = planned.iter().any(|&(e, s, _)| e != u32::MAX && net.edge_ok(e) && geom::on_ramp(net.edge_vert(e), s - 3.0, s + 3.0));
            if ramp {
                self.issues.retain(|i| !matches!(i, Issue::SplitPoint { .. } | Issue::PlatformNotLevel { .. }));
                self.issues.push(Issue::PlatformNotLevel { node: u32::MAX });
            }
        }
        // a platform on a ramp is the reason; the shape a join under it gives that ramp is not
        // something the player drew (T-1917)
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::PlatformNotLevel { .. })) {
            self.issues.retain(|i| !matches!(i, Issue::Geom { .. } | Issue::NodeHeading { .. }));
        }
        // a station on a busway is refused for the busway; its ramp or length is not what the player must fix
        if r != 0 && self.issues.iter().any(|i| matches!(i, Issue::BuswayStation { .. })) {
            self.issues.retain(|i| !matches!(i, Issue::PlatformNotLevel { .. } | Issue::PlatformRoom { .. } | Issue::PlatformCrossing { .. }));
        }
        r
    }

    /// T-3971: `ops`, an edit leaving stations `made`, with the passing loops it calls for laid in it (`track::loops`):
    /// each of `made` left on two-way single track with a platform each way stands on double track along its platform.
    /// Also the node and edge ids the loops' splits take, for the caller to give back where the edit is not made.
    pub(super) fn with_loops(&mut self, mut ops: Vec<Op>, made: &[u32]) -> (Vec<Op>, (Vec<u32>, Vec<u32>)) {
        let none = (vec![], vec![]);
        let Ok(inv) = self.w.sketch(Op::Batch(ops.clone()), false) else { return (ops, none) };
        let want: Vec<u32> = made.iter().copied().filter(|&n| crate::track::loops::wants_loop(&self.w.net, n)).collect();
        let plans = crate::track::loops::loop_plans(&self.w.net, &want);
        let (mut splits, mut parts, mut fresh) = (vec![], vec![], (vec![], vec![]));
        for p in &plans {
            let (s, q, f) = self.w.loop_splits(p);
            splits.extend(s);
            parts.extend(q);
            fresh.0.extend(f.0);
            fresh.1.extend(f.1);
        }
        let edges = match parts.is_empty() {
            true => vec![],
            false => match self.w.sketch(Op::Batch(splits.clone()), false) {
                Ok(inv2) => {
                    let mut e = self.w.loop_edges(&parts, &|_, _| false);
                    // T-4932: join the loop's ends with explicit track end ids and node pairs
                    if let Ok(inv3) = self.w.sketch(Op::Batch(e.clone()), false) {
                        let nodes: Vec<u32> = parts.iter().flat_map(|&p| [self.w.net.edge_a[p as usize], self.w.net.edge_b[p as usize]]).collect();
                        let links = crate::track::loops::loop_link_ops(&self.w.net, &nodes, &parts);
                        self.w.unsketch(inv3);
                        for op in links {
                            match op {
                                Op::Edge { id, data } => {
                                    if let Some(slot) = e.iter_mut().find(|o| matches!(o, Op::Edge { id: i, .. } if *i == id)) {
                                        *slot = Op::Edge { id, data };
                                    } else {
                                        e.push(Op::Edge { id, data });
                                    }
                                }
                                other => e.push(other),
                            }
                        }
                    }
                    self.w.unsketch(inv2);
                    e
                }
                Err(_) => vec![],
            },
        };
        self.w.unsketch(inv);
        if edges.is_empty() {
            self.release(&fresh.0, &fresh.1);
            return (ops, none);
        }
        ops.extend(splits);
        ops.extend(edges);
        (ops, fresh)
    }

    /// Walk from `(e, s)` (`dist` m from a loose end in direction `at_b`) along `keys` to `end_mid`, crossing joints.
    pub(super) fn end_slide(&self, e: u32, s: f64, at_b: bool, dist: f64, keys: &[u8], platform: u16) -> Option<EndSlide> {
        let net = &self.w.net;
        let reach = platform as f64 + 2.0 * END_PAD;
        let [walk_a, walk_b] = net.platform_walk_from(e, s, keys, reach)?;
        let (away, toward) = if at_b { (&walk_a, &walk_b) } else { (&walk_b, &walk_a) };
        let delta = end_mid(away.stop.map_or(reach, |st| dist + st.covered), platform) - dist;
        let (dir_b, walk) = if delta >= 0.0 { (!at_b, away) } else { (at_b, toward) };
        let shift = delta.abs();
        let in_piece = if dir_b { s + shift } else { s - shift };
        let away_stop = away.stop.map(|st| (st.piece, st.end, st.covered, st.meets));
        if (0.0..=net.edge_len[e as usize]).contains(&in_piece) {
            return Some(EndSlide { home: e, s: in_piece, hop: None, away_stop });
        }
        let hop = walk.hops.iter().rev().find(|h| h.covered <= shift)?;
        let home_s = from_end(net.edge_len[hop.piece as usize], hop.end == 1, shift - hop.covered);
        Some(EndSlide { home: hop.piece, s: home_s, hop: Some((hop.piece, hop.keys.clone(), hop.flip)), away_stop })
    }

    /// Slide `plats` on `(e, s)` to `end_mid` from `end_node`, carrying keys and faces across joints without re-picking.
    #[allow(clippy::too_many_arguments)]
    fn anchor_clear_of(&mut self, e: u32, s: f64, (at_b, end_node, dist): (bool, u32, f64), plats: &[PlatformAt], st: &StationData, prior: &[Op], pick: Pick) -> Result<(u32, Vec<Op>, u32, f64, usize), Issue> {
        let net = &self.w.net;
        let mut keys: Vec<u8> = plats.iter().map(|&PlatformAt::On { key, .. }| key).collect();
        if keys.is_empty() { keys = net.edge_recs[e as usize].recs().iter().map(|t| t.key).collect(); } else { keys.sort_unstable(); keys.dedup(); }
        let slid = self.end_slide(e, s, at_b, dist, &keys, st.platform).ok_or(Issue::NoSuchEdge { edge: e })?;
        if net.move_plan.touches_edge(net, slid.home) { return Err(Issue::PendingMove); }
        if let Some((piece, end, covered, meets)) = slid.away_stop {
            if dist + covered < st.platform as f64 + 2.0 {
                let at = net.end_node(piece, end);
                return Err(Issue::PlatformRoom { node: end_node, meets, at, room: (dist + covered - 2.0 - net.platform_reach(at)).max(0.0) as f32 });
            }
        }
        let mut carried = plats.to_vec();
        if let Some((hp, hk, hf)) = &slid.hop { carry_platforms(&keys, *hp, hk, *hf, &mut carried); }
        let (node, placed) = self.anchor_ops(slid.home, slid.s, st, prior, pick, (!carried.is_empty()).then_some(carried.as_slice()))?;
        Ok((node, placed, slid.home, slid.s, carried.len()))
    }

    /// A new anchor cuts the lines over the piece into parts while leaving the track whole.
    fn anchor_ops(&mut self, e: u32, s: f64, st: &StationData, prior: &[Op], pick: Pick, want: Option<&[PlatformAt]>) -> Result<(u32, Vec<Op>), Issue> {
        let (nd, data, line_ops) = self.anchor_plan(e, s, st, prior, pick, want)?;
        let node = self.w.net.alloc_node();
        let mut ops = vec![Op::Node { id: node, data: Some(nd) }, Op::Station { node, data: Some(data) }];
        ops.extend(line_ops);
        Ok((node, ops))
    }

    /// `anchor_ops`' node, station and lines. The node sits at the clicked chainage `s` (rounded to 1 mm, no boundary
    /// snap, T-5787; `check_anchor` validates clearance, joints, junctions and ramps). Its platforms are `want`
    /// (from `pick_plan`, updated to `mid`), or planned on `e` via `pick_plan` where `want` is None (`free_station`).
    fn anchor_plan(&self, e: u32, s: f64, st: &StationData, prior: &[Op], pick: Pick, want: Option<&[PlatformAt]>) -> Result<(NodeData, StationData, Vec<Op>), Issue> {
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return Err(Issue::NoSuchEdge { edge: e });
        }
        let mid = anchor_mid(s, net.edge_len[e as usize]);
        let (x, y, _) = geom::pos_at(net.edge_pieces(e), mid);
        let level = crate::track::cost::level_of(geom::height_at(net.edge_vert(e), mid));
        let nd = NodeData { x: crate::track::params::quant(x), y: crate::track::params::quant(y), level, flying: false };
        let plats = match want {
            Some(plats) => plats.iter().map(|p| p.at_mid(mid)).collect(),
            None => {
                let mut v = self.pick_plan(e, mid, &self.own_lanes(e, mid), pick)?;
                v.pop().map_or(vec![], |x| x.2)
            }
        };
        let data = StationData { at: PlatformsAt(plats), one: 0, ..st.clone() };
        let mut line_ops: Vec<Op> = vec![];
        carry_lines(net, &mut line_ops, prior, &[TrackRemap::anchor(net, e, anchor_cut(net, e, mid), mid)]);
        Ok((nd, data, line_ops))
    }

    /// T-3332: the next station placed has its platform on one track, the one nearer `p` (x, y) on
    /// double track; empty `p` for platforms on both tracks, as before.
    pub fn set_station_one(&mut self, p: &[f64]) {
        self.station_one = (p.len() >= 2).then(|| [p[0], p[1]]);
    }

    /// `StationData::one` for a legacy by-axis one-track node or split station (`e` MAX: on node `s`) whose platform
    /// is on the track nearer `pt`; None where one cannot go (`one_fits`).
    pub(super) fn one_at(&self, e: u32, s: f64, pt: [f64; 2]) -> Option<u8> {
        let net = &self.w.net;
        let (x, y, th, tracks) = if e == u32::MAX {
            let n = s as u32;
            if !self.one_fits(n) {
                return None;
            }
            (net.node_x[n as usize], net.node_y[n as usize], net.node_heading[n as usize], net.node_tracks(n))
        } else {
            let t = net.edge_tracks[e as usize];
            let (x, y, th) = geom::pos_at(net.edge_pieces(e), s);
            (x, y, th, t)
        };
        if tracks == 1 {
            return Some(if e == u32::MAX { 1 } else { self.single_one(e, s) });
        }
        // the lane left of the heading carries trains against it on right-hand track
        Some(self.lane_one_at(th, pt, x, y))
    }

    /// `one_at` by the running side's lanes: the one nearer `pt` (a point (x, y) of heading `th` on the piece).
    fn lane_one_at(&self, th: f64, pt: [f64; 2], x: f64, y: f64) -> u8 {
        let left = th.cos() * (pt[1] - y) - th.sin() * (pt[0] - x) > 0.0;
        let along = left != self.w.net.right_hand;
        crate::track::net::one_for_travel(if along { th } else { th + std::f64::consts::PI })
    }

    /// The slot of piece `e`'s tracks `pt` is over at chainage `s`, fractional: slots run from the left looking a to b,
    /// TRACK_PITCH_M apart about the centre line. T-5034 / T-5168: as they are drawn there (`slot_offs_at`, base +
    /// end easing + smooth station spread), so the pointer picks the track it is over anywhere along the rail.
    #[cfg(test)]
    pub(super) fn pointer_slot(&self, e: u32, s: f64, pt: [f64; 2]) -> f64 {
        let net = &self.w.net;
        let s = s.clamp(0.0, net.edge_len[e as usize]);
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), s);
        let left = (crate::track::frame::wrap_dx(pt[0] - x) * -th.sin() + (pt[1] - y) * th.cos()) / net.k_at(y);
        let offs = net.slot_offs_at(e, s);
        across::slot_at(&offs, left, crate::track::params::TRACK_PITCH_M)
    }

    /// T-5034 / T-5168: how far the stations' spreads push track `key` of piece `e` aside at chainage `s` (ground m,
    /// left of `e` looking a to b), following each S-curve smoothly (`spread_push_at`).
    #[cfg(test)]
    pub(super) fn pushed_at(&self, e: u32, key: u8, s: f64) -> f64 {
        self.pushed_at_excluding(e, key, s, &[])
    }

    pub(super) fn pushed_at_excluding(&self, e: u32, key: u8, s: f64, exclude: &[u32]) -> f64 {
        self.w.net.spread_push_at(e, key, s, exclude)
    }

    pub(super) fn bare_end_at(&self, e: u32, s: f64, platform: u16) -> Option<(bool, u32, f64)> {
        let net = &self.w.net;
        let keys: Vec<_> = net.edge_recs[e as usize].recs().iter().map(|t| t.key).collect();
        net.loose_end_reached(e, s, &keys, Network::platform_clear(platform))
    }

    /// The track beside edge `e` at chainage `s` (T-255, T-3949): `piece_beside`.
    pub(super) fn pair_beside(&self, e: u32, s: f64) -> Option<(u32, f64)> {
        piece_beside(&self.w.net, e, s)
    }

    /// The pick `add_station` and `preview_station` take: one track where `set_station_one` set a point, else side
    /// platforms with no pointer (on 3 or more tracks the outer two).
    fn old_pick(&self) -> Pick {
        Pick { template: if self.station_one.is_some() { TEMPLATE_SINGLE } else { TEMPLATE_SIDE }, count: 2, pt: self.station_one, room: false }
    }

    /// T-3963, T-5062: `StationData::one` for a legacy by-axis node or split station (empty `at`; anchors store
    /// platforms directly on tracks via `pick_plan` and derive `station_one` from `node_platforms`).
    pub(super) fn one_for_node(&self, e: u32, s: f64, pick: Pick) -> Result<u8, Issue> {
        let net = &self.w.net;
        let node = if e == u32::MAX { s as u32 } else { u32::MAX };
        let tracks = if e == u32::MAX { net.node_tracks(node) } else { net.edge_tracks[e as usize] };
        if pick.template == TEMPLATE_ISLAND && tracks == 1 {
            return Err(Issue::IslandHere { node });
        }
        if pick.template == TEMPLATE_SINGLE {
            if let Some(pt) = pick.pt {
                return self.one_at(e, s, pt).ok_or(Issue::OneTrackHere { node });
            }
        }
        let one_way = |e: u32| net.edge_tracks[e as usize] == 1 && matches!(net.edge_way(e), 1 | 2);
        Ok(if e != u32::MAX {
            if one_way(e) { self.single_one(e, s) } else { 0 }
        } else {
            let p = &net.node_ports[node as usize];
            let ends = p.ends();
            if !ends.is_empty() && ends.iter().all(|&c| one_way(c >> 1)) { 1 } else { 0 }
        })
    }

    /// `StationData::one` for a one-platform stop at chainage `s` of single track `e`: on one-way track the way its
    /// trains run (so `anchor_followed` finds its platform on a track running its way), else 1.
    pub(super) fn single_one(&self, e: u32, s: f64) -> u8 {
        let net = &self.w.net;
        let th = geom::pos_at(net.edge_pieces(e), s.clamp(0.0, net.edge_len[e as usize])).2;
        let along = crate::track::net::one_for_travel(th);
        match net.edge_way(e) {
            1 => along,
            2 => 3 - along,
            _ => 1,
        }
    }

    /// T-3963, T-5067: the anchor on piece `e` aligned within `STATION_MERGE_ALIGN` of platform length of a placement
    /// `platform` m long at `s`, the nearest: the pick's platforms are added to it (`join_op`). T-5034: on any track
    /// count, a double's or a single's too.
    pub(super) fn anchor_joined(&self, e: u32, s: f64, platform: u16) -> Option<u32> {
        let net = &self.w.net;
        // Only stations anchored on `e`: `join_op` appends new-track `PlatformAt::On` records on the anchor's piece at its middle.
        net.platforms_on(e, 0.0)
            .into_iter()
            .filter(|p| net.anchor_of(p.node).is_some_and(|(pe, _)| pe == e))
            .map(|p| (p.node, (p.mid - s).abs()))
            .filter(|&(m, d)| merge_aligned(d, platform, net.platform_len(m)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
    }

    /// T-5034, T-5067: a station on a piece beside `e`, among the tracks side by side at chainage `s` (`lanes_around`),
    /// aligned within `STATION_MERGE_ALIGN` of platform length of `s`, the nearest: its anchor there and the chainage
    /// of `e` level with its middle, where the pick's platforms go (in that station, `joining`). None where `e` has one
    /// itself (`anchor_joined`).
    pub(super) fn beside_level(&self, e: u32, s: f64, platform: u16) -> Option<(u32, f64)> {
        let net = &self.w.net;
        if !net.edge_ok(e) || self.anchor_joined(e, s, platform).is_some() {
            return None;
        }
        let lanes = net.lanes_around(e, s, platform as f64).0;
        let mut seen: Vec<u32> = vec![];
        let mut best: Option<(u32, f64)> = None;
        for l in lanes.iter().filter(|l| l.piece != e) {
            if seen.contains(&l.piece) {
                continue;
            }
            seen.push(l.piece);
            for p in net.platforms_on(l.piece, 0.0) {
                let d = (p.mid - l.chain).abs();
                if merge_aligned(d, platform, net.platform_len(p.node)) && best.is_none_or(|b| d < b.1) {
                    best = Some((p.node, d));
                }
            }
        }
        let (m, _) = best?;
        let i = m as usize;
        Some((m, net.project(e, net.node_x[i], net.node_y[i]).0))
    }

    /// T-3963, T-5062: anchor `m` with the platforms of `want` on tracks it lacks appended at `m`'s middle; refused
    /// where `m` already has a platform on every one of those tracks (`PlatformsThere`). On a constructed station
    /// (T-5066) added platforms land as priced blueprints (`FACE_BLUEPRINT` + planned sides, paid at Construct).
    fn join_op(&self, m: u32, want: &[PlatformAt], room: bool) -> Result<Op, Issue> {
        let net = &self.w.net;
        let (Some(old), Some((_, mid))) = (net.station_data(m), net.anchor_of(m)) else { return Err(Issue::NoSuchNode { node: m }) };
        let old = if room && net.is_unfaced_station(m) { net.legacy_upgrade_data(m).unwrap_or(old) } else { old };
        let have: Vec<u8> = old.at.all().filter_map(across::key_of).collect();
        let mut new: Vec<PlatformAt> = want
            .iter()
            .copied()
            .filter(|p| across::key_of(p).is_some_and(|k| !have.contains(&k)))
            .map(|p| p.at_mid(mid))
            .collect();
        if new.is_empty() {
            return Err(Issue::PlatformsThere { node: m });
        }
        // T-5066: platforms added to a constructed station land as blueprint (FACE_BLUEPRINT + planned sides, laid and charged at Construct)
        if old.built {
            for p in &mut new {
                let PlatformAt::On { piece, key, face, .. } = p;
                let sides = *face & crate::track::net::FACE_SIDES;
                let plan = if sides != 0 {
                    sides
                } else if net.edge_ok(*piece) {
                    // A non-room pick (e.g. old_pick) leaves face == 0; give it its track's outer side so face_valid holds.
                    let recs = &net.edge_recs[*piece as usize];
                    match recs.slot_of(*key) {
                        Some(slot) if 2 * (slot as usize) >= recs.recs().len() => crate::track::net::FACE_RIGHT,
                        _ => crate::track::net::FACE_LEFT,
                    }
                } else {
                    crate::track::net::FACE_LEFT
                };
                *face = crate::track::net::with_face_plan(crate::track::net::FACE_BLUEPRINT, plan);
            }
        }
        let mut at = old.at.clone();
        at.extend(new);
        Ok(Op::Station { node: m, data: Some(StationData { at, one: 0, ..old }) })
    }

    // ---- station properties, naming, binding, lengthening and removal

    /// Rename a station or change its platform. A longer platform on a constructed station is
    /// paid for at once (final).
    pub fn set_station_props(&mut self, node: u32, platform: u16, name: String) -> u32 {
        let Some(old) = self.w.net.station_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
        // T-2683: a new name here is the player's (typed, or picked with the cycle button); the same
        // name sent back with a new platform keeps the flag as it was
        let named = old.named || name != old.name;
        let (op, laid, moved) = match self.lengthen_op(node, StationData { platform, name, named, ..old.clone() }, &OnceCell::new()) {
            Ok(edit) => edit,
            Err(i) => return self.refuse(i),
        };
        let r = if moved > 0.0 || old.built && old.platform != platform {
            self.commit(op, EditMode::charged_with(moved))
        } else {
            self.run(op)
        };
        if r == 0 {
            self.placed_turnbacks.extend(laid.placed);
        } else {
            self.release(&laid.nodes, &laid.edges);
        }
        r
    }

    /// T-3288: set a station's name without marking it the player's own, so the stations of its
    /// complex that follow its name follow this one too (the complex's rename).
    pub fn set_station_name(&mut self, node: u32, name: String) -> u32 {
        let Some(old) = self.w.net.station_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
        self.run(Op::Station { node, data: Some(StationData { name, ..old }) })
    }

    /// T-3750: set a station's name as the player's own even when it is the name it has: typed over
    /// the complex's name it shows, its own name stops following.
    pub fn type_station_name(&mut self, node: u32, name: String) -> u32 {
        let Some(old) = self.w.net.station_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
        self.run(Op::Station { node, data: Some(StationData { name, named: true, ..old }) })
    }

    /// T-3759: whether new stations start bound to their complex's name (the game's setting).
    pub fn set_bind_new(&mut self, on: bool) {
        self.bind_new = on;
    }

    /// T-3759: the own name a new station named `name` starts with: none while new stations start bound.
    pub(super) fn new_own(&self, name: &str) -> String {
        if self.bind_new { String::new() } else { name.to_string() }
    }

    /// T-3759: true once after loading a save from before stations could be unbound (`save::OLD_BOUND_NAMES`):
    /// the app then unbinds the typed stations whose names differed from their complex's (`adopt_old_names`).
    pub fn take_old_names(&mut self) -> bool {
        std::mem::take(&mut self.old_names)
    }

    /// T-3759: the stations not bound to their complex's name, by node id.
    pub fn unbound_stations(&self) -> Vec<u32> {
        let net = &self.w.net;
        (0..net.node_count() as u32).filter(|&n| net.node_ok(n) && net.is_station(n) && !net.station_own(n).is_empty()).collect()
    }

    /// T-3759: the name an unbound station shows; "" for a bound one.
    pub fn station_own(&self, node: u32) -> String {
        if (node as usize) < self.w.net.node_count() { self.w.net.station_own(node).to_string() } else { String::new() }
    }

    /// T-3759: bind a station to its complex's name, or unbind it, when it shows its own stored name
    /// again (as a station split off its complex does).
    pub fn set_station_bound(&mut self, node: u32, bound: bool) -> u32 {
        let Some(old) = self.w.net.station_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
        let own = if bound { String::new() } else if old.own.is_empty() { old.name.clone() } else { old.own.clone() };
        self.run(Op::Station { node, data: Some(StationData { own, ..old }) })
    }

    /// T-3759: rename an unbound station (or unbind it with this name). `also_name`: its part in the
    /// complex's name takes the name too, as the player's (a station alone, so a complex it later forms is
    /// called what the player saw).
    pub fn set_station_own(&mut self, node: u32, own: String, also_name: bool) -> u32 {
        let Some(old) = self.w.net.station_data(node) else { return self.refuse(Issue::NoSuchNode { node }) };
        let data = if also_name { StationData { name: own.clone(), named: true, own, ..old } } else { StationData { own, ..old } };
        self.run(Op::Station { node, data: Some(data) })
    }

    /// T-3759: bind these stations to their complexes' names, one undoable edit.
    pub fn bind_stations(&mut self, nodes: &[u32]) -> u32 {
        let ops: Vec<Op> = nodes.iter().filter_map(|&node| self.w.net.station_data(node).filter(|d| !d.own.is_empty()).map(|d| Op::Station { node, data: Some(StationData { own: String::new(), ..d }) })).collect();
        if ops.is_empty() {
            return 0;
        }
        self.run(Op::Batch(ops))
    }

    /// T-3794: unbind these stations, each keeping the name it shows now (`names[i]` for `nodes[i]`), one undoable edit.
    pub fn unbind_stations(&mut self, nodes: &[u32], names: Vec<String>) -> u32 {
        let ops: Vec<Op> = nodes.iter().zip(names).filter(|(_, n)| !n.is_empty()).filter_map(|(&node, own)| self.w.net.station_data(node).filter(|d| d.own.is_empty()).map(|d| Op::Station { node, data: Some(StationData { own, ..d }) })).collect();
        if ops.is_empty() {
            return 0;
        }
        self.run(Op::Batch(ops))
    }

    /// The line panel's Rename stations: several stations renamed as one undoable edit. `kinds[i]` says how
    /// `nodes[i]` takes `names[i]`, as the app's `renameStation` works it out: 0 its own name only (as
    /// `set_station_own`), 1 its own name and its part in the complex's (`set_station_own` with `also_name`),
    /// 2 the name typed as the player's (`type_station_name`, a bound station's complex head). A node met
    /// twice takes both changes (an unbound station that is also its complex's head), the later name winning.
    pub fn rename_stations(&mut self, nodes: &[u32], names: Vec<String>, kinds: &[u8]) -> u32 {
        let mut order: Vec<u32> = vec![];
        let mut data: std::collections::HashMap<u32, StationData> = std::collections::HashMap::new();
        for ((&node, name), &kind) in nodes.iter().zip(names).zip(kinds) {
            if name.is_empty() {
                continue;
            }
            let Some(old) = data.get(&node).cloned().or_else(|| self.w.net.station_data(node)) else { continue };
            let new = match kind {
                0 => StationData { own: name, ..old },
                1 => StationData { name: name.clone(), named: true, own: name, ..old },
                _ => StationData { name, named: true, ..old },
            };
            if !data.contains_key(&node) {
                order.push(node);
            }
            data.insert(node, new);
        }
        if order.is_empty() {
            return 0;
        }
        let ops = order.into_iter().map(|node| Op::Station { node, data: data.remove(&node) }).collect();
        self.run(Op::Batch(ops))
    }

    /// T-3759: after an older save loads (`take_old_names`), these typed stations keep showing their own
    /// names: each is unbound with its stored name. Not an edit the player made, so not on undo.
    pub fn adopt_old_names(&mut self, nodes: &[u32]) -> u32 {
        let ops: Vec<Op> = nodes.iter().filter_map(|&node| self.w.net.station_data(node).filter(|d| d.own.is_empty() && !d.name.is_empty()).map(|d| Op::Station { node, data: Some(StationData { own: d.name.clone(), ..d }) })).collect();
        if ops.is_empty() {
            return 0;
        }
        self.commit(Op::Batch(ops), EditMode::off_history(false))
    }

    fn end_kept_op(&self, node: u32, mut d: StationData, e: u32, mid: f64, shift: f64) -> Result<Op, Issue> {
        use crate::track::net::Meets;
        let net = &self.w.net;
        let distance = shift.abs();
        let room = |gap: f64| (net.platform_len(node) as f64 + 2.0 * gap) as f32;
        // The walk stops at station nodes, but an anchor can also lie inside any piece crossed.
        let check = |piece, start: f64, backwards, covered: f64| {
            let blocked = net.cuts_of(piece).iter().filter(|c| c.2 != node)
                .map(|&(_, m, n)| (n, if backwards { start - m } else { m - start }))
                .filter(|&(_, gap)| (0.0..=distance - covered).contains(&gap))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((n, gap)) = blocked {
                return Err(Issue::PlatformRoom { node, meets: Meets::Station, at: n, room: room(covered + gap) });
            }
            Ok(())
        };
        check(e, mid, shift < 0.0, 0.0)?;
        let mut line_ops = vec![];
        let (home, s) = if (0.0..=net.edge_len[e as usize]).contains(&(mid + shift)) {
            (e, mid + shift)
        } else {
            let keys = net.anchor_keys(node, e);
            let [a, b] = net.platform_walk_from(e, mid, &keys, distance).ok_or(Issue::NoSuchEdge { edge: e })?;
            let walk = if shift < 0.0 { a } else { b };
            for h in &walk.hops {
                let start = from_end(net.edge_len[h.piece as usize], h.end == 1, 0.0);
                check(h.piece, start, h.end == 1, h.covered)?;
            }
            if let Some(stop) = walk.stop {
                let at = net.end_node(stop.piece, stop.end);
                return Err(Issue::PlatformRoom { node, meets: stop.meets, at, room: room(stop.covered) });
            }
            let hop = walk.hops.last().expect("a walk beyond the home piece crossed a joint");
            let mapped = carry_platforms(&keys, hop.piece, &hop.keys, hop.flip, d.at.all_mut());
            let s = from_end(net.edge_len[hop.piece as usize], hop.end == 1, distance - hop.covered);
            let (edge, old) = net.cut_at(node).expect("an anchor cuts its home piece");
            let k = anchor_cut(net, hop.piece, s);
            // Crossover replacement also routes the price trial using these picks.
            carry_lines(net, &mut line_ops, &[], &[
                TrackRemap::Uncut { edge, k: old },
                TrackRemap::anchor(net, hop.piece, k, s),
                TrackRemap::Home { node, flip: hop.flip, keys: mapped },
            ]);
            if d.platform > net.platform_len(node) {
                for op in &mut line_ops {
                    if let Op::Line { data: Some(line), .. } = op {
                        trim_terminus(line, node, hop.piece, k);
                    }
                }
            }
            (hop.piece, s)
        };
        let nd = net.node_data(node).ok_or(Issue::NoSuchNode { node })?;
        let moved = Self::anchor_moved_op(node, nd, d, s, net.edge_pieces(home), net.edge_vert(home));
        if line_ops.is_empty() {
            return Ok(moved);
        }
        line_ops.insert(0, moved);
        Ok(Op::Batch(line_ops))
    }

    fn end_shift(&self, node: u32, platform: u16) -> Option<(u32, f64, f64)> {
        let net = &self.w.net;
        let (e, mid) = net.anchor_of(node)?;
        let old = net.platform_len(node);
        let reach = Network::platform_clear(old) + END_PAD;
        let (at_b, _, _) = net.loose_end_reached(e, mid, &net.anchor_keys(node, e), reach)?;
        let change = (platform as f64 - old as f64) / 2.0;
        Some((e, mid, if at_b { -change } else { change }))
    }

    fn reached_crossovers(&self, node: u32, platform: u16) -> Vec<u32> {
        let net = &self.w.net;
        let mut found = vec![];
        let mut walk = |e: u32, mid: f64, keys: &[u8], reach: f64, shift: f64| {
            let Some(sides) = net.platform_walk_from(e, mid, keys, reach + shift.abs()) else { return };
            for (side, path) in sides.into_iter().enumerate() {
                let Some(stop) = path.stop else { continue };
                let clear = if side == 0 { reach - shift } else { reach + shift };
                if stop.covered >= clear || stop.meets != crate::track::net::Meets::Junction {
                    continue;
                }
                let joint = net.end_node(stop.piece, stop.end);
                for &port in net.ports_at(joint).ends() {
                    let xo = port >> 1;
                    if net.crossover(xo).is_some() && !found.contains(&xo) {
                        found.push(xo);
                    }
                }
            }
        };
        if let Some((e, mid)) = net.anchor_of(node) {
            let shift = self.end_shift(node, platform).map_or(0.0, |x| x.2);
            walk(e, mid, &net.anchor_keys(node, e), Network::platform_clear(platform), shift);
        } else {
            let ports = net.ports_at(node);
            let reach = if ports.n == 1 { platform as f64 + 1.0 } else { Network::platform_clear(platform) };
            for &port in ports.ends() {
                let e = port >> 1;
                let keys: Vec<_> = net.edge_recs[e as usize].recs().iter().map(|t| t.key).collect();
                walk(e, net.port_s(node, port), &keys, reach, 0.0);
            }
        }
        found
    }

    fn lengthen_op(&mut self, node: u32, mut d: StationData, users: &OnceCell<HashMap<u32, Vec<u32>>>) -> Result<(Op, Laid, f64), Issue> {
        let mut laid = Laid::default();
        let mut lines = BTreeMap::new();
        let mut moved = 0.0;
        if d.platform > self.w.net.platform_len(node) && self.turnbacks_enabled() {
            loop {
                let reached = self.reached_crossovers(node, d.platform);
                if reached.is_empty() {
                    break;
                }
                let users = users.get_or_init(|| self.crossover_users());
                let before = laid.ops.len();
                for xo in reached {
                    let built = self.w.net.edge_built[xo as usize];
                    let value = if built { self.w.net.crossover_built_value(xo) } else { 0.0 };
                    let affected: Vec<_> = users.get(&xo).into_iter().flatten().map(|&l| {
                        let (prior, joined) = lines.get(&l).copied().unwrap_or_else(|| (false, self.runs_join(l)));
                        (l, (prior || built, joined))
                    }).collect();
                    let mark = laid.ops.len();
                    self.drop_turnback_ops(xo, &mut laid.sketched, &mut laid.ops);
                    if laid.ops.len() > mark {
                        moved += value;
                        lines.extend(affected);
                    }
                }
                if laid.ops.len() == before {
                    break;
                }
                // Rejoining a crossover's host can change both the home piece and its chainage.
                if let Some(now) = self.w.net.station_data(node) {
                    d.at = now.at;
                }
            }
        }
        let edit = (|| {
            let (op, (nodes, edges)) = self.resize_op(node, d)?;
            laid.nodes = nodes;
            laid.edges = edges;
            if laid.ops.is_empty() {
                return Ok(op);
            }
            let inv = self.w.sketch(op.clone(), false).map_err(|v| v.into_iter().next().unwrap_or(Issue::NoSuchNode { node }))?;
            laid.sketched.push(inv);
            laid.ops.push(op);
            self.relay_broken(lines.into_iter().map(|(l, (built, joined))| (l, built, joined)), Some(node), &mut laid)?;
            Ok(Op::Batch(std::mem::take(&mut laid.ops)))
        })();
        self.unsketch_laid(&mut laid);
        if edit.is_err() {
            self.release(&laid.nodes, &laid.edges);
        }
        edit.map(|op| (op, laid, moved))
    }

    /// `station` (an `Op::Station` on `node`) preceded by any ops a longer platform needs:
    /// - T-4977: on a passing loop (`loops::on_loop`), extends the loop's double track into the
    ///   adjacent two-way single pieces in the same edit, keeping `loop_run_out` past each end of the
    ///   platform.
    /// - Anchors follow their tracks across joints, including when the middle moves.
    /// - Node stations still join pieces with `unjoin_near`.
    /// Also returns any fresh node and edge ids allocated, for the caller to release if the edit fails or is a trial.
    fn resize_op(&mut self, node: u32, d: StationData) -> Result<(Op, (Vec<u32>, Vec<u32>)), Issue> {
        let none = (vec![], vec![]);
        let net = &self.w.net;
        let old = net.platform_len(node);
        if old != d.platform {
            if let Some((e, mid, shift)) = self.end_shift(node, d.platform) {
                return Ok((self.end_kept_op(node, d, e, mid, shift)?, none));
            }
        }
        if d.platform > old && crate::track::loops::on_loop(net, node, false) {
            if let Some(extended) = self.extend_loop_op(node, d.clone()) {
                return Ok(extended);
            }
        }
        let net = &self.w.net;
        if d.platform <= old || net.anchor_of(node).is_some() {
            return Ok((Op::Station { node, data: Some(d) }, none));
        }
        let p = net.ports_at(node);
        let reach = if p.n <= 1 { d.platform as f64 + 2.0 } else { Network::platform_clear(d.platform) };
        let places: Vec<(u32, f64)> = p.ends().iter().map(|&c| (c >> 1, net.port_s(node, c))).collect();
        let (mut seen, mut ops) = (vec![], vec![]);
        for (e, s) in places {
            if seen.contains(&e) {
                continue;
            }
            seen.push(e);
            if let Some((more, _)) = self.w.unjoin_near_after(e, s, reach, &ops) {
                ops.extend(more);
            }
        }
        let station = Op::Station { node, data: Some(d) };
        if ops.is_empty() {
            return Ok((station, none));
        }
        ops.push(station);
        Ok((Op::Batch(ops), none))
    }

    /// T-4977: lengthen a passing-loop station `node` to `d.platform` by splitting and doubling the
    /// adjacent two-way single-track pieces so the loop keeps `loop_run_out` past each end of the
    /// platform, rekeying lines on the doubled stretches, and joining them into the loop piece in
    /// one edit. None when no extension is needed or the single track cannot be split and joined.
    fn extend_loop_op(&mut self, node: u32, mut d: StationData) -> Option<(Op, (Vec<u32>, Vec<u32>))> {
        use crate::track::loops::{self, loop_run_out, LoopPlan, CUT_ROOM_M};
        let net = &self.w.net;
        let mut places: Vec<(u32, f64, f64)> = vec![];
        let mut extends: Vec<(u32, u32, f64)> = vec![];
        let spread_l = |e: u32| {
            let (mut l0, mut l1) = (0.0f64, 0.0f64);
            if let Ok(pushes) = net.station_spread(node) {
                for p in pushes.iter().filter(|p| p.piece == e) {
                    l0 = l0.max(p.l[0]);
                    l1 = l1.max(p.l[1]);
                }
            }
            (l0, l1)
        };
        match net.anchor_of(node) {
            Some((e, mid)) => {
                let len = net.edge_len[e as usize];
                let half = d.platform as f64 / 2.0;
                let (l0, l1) = spread_l(e);
                let run = loop_run_out(net.edge_kind[e as usize]);
                let (want_a, want_b) = (half + l0 + run, half + l1 + run);
                if want_a > mid {
                    extends.push((e, 0, want_a - mid));
                }
                if want_b > len - mid {
                    extends.push((e, 1, want_b - (len - mid)));
                }
                places.push((e, mid, want_a.max(want_b) + 2.0));
            }
            None => {
                let p = net.ports_at(node);
                let reach = if p.n <= 1 { d.platform as f64 } else { d.platform as f64 / 2.0 };
                for &c in p.ends() {
                    let (e, which) = (c >> 1, c & 1);
                    let s = net.port_s(node, c);
                    let len = if which == 0 { net.edge_len[e as usize] - s } else { s };
                    let (l0, l1) = spread_l(e);
                    let far = 1 - which;
                    let want = reach + if far == 0 { l0 } else { l1 } + loop_run_out(net.edge_kind[e as usize]);
                    if want > len {
                        extends.push((e, far, want - len));
                    }
                    places.push((e, s, want + 2.0));
                }
            }
        }
        if extends.is_empty() {
            return None;
        }
        // Walk out along compatible two-way single-track pieces from each loop end that needs room.
        let mut by_piece: Vec<(u32, Vec<(f64, f64)>, crate::track::tracks::Tracks)> = vec![];
        for &(e, side_k, need) in &extends {
            let Some(ed) = net.edge_data(e) else { continue };
            if !ed.thru.is_empty() || ed.tracks.n() != 2 {
                continue;
            }
            let mut cur = e;
            let mut cur_end = side_k as usize;
            let mut cur_node = net.end_node(e, side_k);
            let mut rem = need;
            let mut seen = vec![e];
            while rem > 0.0 {
                let Some((o, which)) = net.plain_joint_other(cur_node, cur) else { break };
                let Some(od) = net.edge_data(o) else { break };
                if seen.contains(&o)
                    || od.tracks.n() != 1
                    || matches!(od.tracks.single_way(), 1 | 2)
                    || loops::crossover(net, o)
                    || od.kind == TrackKind::Busway
                    || od.built != ed.built
                    || od.off != ed.off
                    || od.kind != ed.kind
                    || od.limit != ed.limit
                    || od.ramp != ed.ramp
                    || net.edge_recs[cur as usize].apart_at(cur_end)
                    || od.tracks.apart_at(which as usize)
                {
                    break;
                }
                let flip = (side_k == 0) == (which == 0);
                let target = if flip { ed.tracks.reversed() } else { ed.tracks.clone() };
                let o_len = net.edge_len[o as usize];
                // Do not swallow an anchor station standing on the single piece.
                let max_reach = net
                    .platforms_on(o, 1.0)
                    .into_iter()
                    .map(|p| (if which == 0 { p.mid } else { o_len - p.mid }) - net.platform_len(p.node) as f64 / 2.0 - 1.0)
                    .fold(f64::INFINITY, f64::min);
                if max_reach < CUT_ROOM_M {
                    break;
                }
                let (win, whole) = if rem >= o_len - CUT_ROOM_M && o_len <= max_reach {
                    ((0.0, o_len), true)
                } else {
                    let take = rem.max(CUT_ROOM_M).min(max_reach);
                    if take >= o_len - CUT_ROOM_M && o_len <= max_reach {
                        ((0.0, o_len), true)
                    } else {
                        let w = if which == 0 { (0.0, take) } else { (o_len - take, o_len) };
                        (w, false)
                    }
                };
                if let Some(entry) = by_piece.iter_mut().find(|x| x.0 == o) {
                    entry.1.push(win);
                } else {
                    by_piece.push((o, vec![win], target));
                }
                if !whole {
                    break;
                }
                rem -= o_len;
                seen.push(o);
                cur = o;
                cur_end = 1 - which as usize;
                cur_node = net.end_node(o, 1 - which);
            }
        }
        if by_piece.is_empty() {
            return None;
        }
        let (mut splits, mut parts, mut fresh) = (vec![], vec![], (vec![], vec![]));
        for (o, wins, target) in by_piece {
            let o_len = self.w.net.edge_len[o as usize];
            let plan = LoopPlan::new(o, loops::merge_windows(o_len, wins));
            let (s, q, f) = self.w.loop_splits(&plan);
            splits.extend(s);
            for part in q {
                parts.push((part, target.clone()));
            }
            fresh.0.extend(f.0);
            fresh.1.extend(f.1);
        }
        if parts.is_empty() {
            self.release(&fresh.0, &fresh.1);
            return None;
        }
        let inv1 = if splits.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(splits.clone()), false) {
                Ok(inv) => Some(inv),
                Err(_) => {
                    self.release(&fresh.0, &fresh.1);
                    return None;
                }
            }
        };
        let edges: Vec<Op> = parts
            .iter()
            .filter_map(|(p, target)| {
                let ed = self.w.net.edge_data(*p)?;
                let tracks = loops::extend_tracks(&ed.tracks, target);
                Some(Op::Edge { id: *p, data: Some(EdgeData { tracks, ..ed }) })
            })
            .collect();
        let inv2 = if edges.len() != parts.len() {
            None
        } else {
            self.w.sketch(Op::Batch(edges.clone()), false).ok()
        };
        let Some(inv2) = inv2 else {
            if let Some(i) = inv1 {
                self.w.unsketch(i);
            }
            self.release(&fresh.0, &fresh.1);
            return None;
        };
        let part_ids: Vec<u32> = parts.iter().map(|x| x.0).collect();
        let rekey = self.w.rekey_edges(&part_ids, &part_ids);
        let inv3 = if rekey.is_empty() {
            None
        } else {
            match self.w.sketch(Op::Batch(rekey.clone()), false) {
                Ok(inv) => Some(inv),
                Err(_) => {
                    self.w.unsketch(inv2);
                    if let Some(i) = inv1 {
                        self.w.unsketch(i);
                    }
                    self.release(&fresh.0, &fresh.1);
                    return None;
                }
            }
        };
        let (mut seen, mut joins, mut laid) = (vec![], vec![], LaidEnds::default());
        for (e, s, reach) in places {
            if seen.contains(&e) || !self.w.net.edge_ok(e) {
                continue;
            }
            seen.push(e);
            if let Some((more, at)) = self.w.unjoin_near_after(e, s, reach, &joins) {
                // the doubled stretches it takes in are laid: its ends on their side, and its own ramps where they meet
                let net = &self.w.net;
                let (before, len) = (at - s, net.edge_len[e as usize]);
                let took: f64 = more.iter().filter_map(|o| if let Op::Edge { id, data: None } = o { Some(net.edge_len[*id as usize]) } else { None }).sum();
                let grew = [before, took - before].map(|m| m > 1e-3);
                for k in extends.iter().filter(|x| x.0 == e && grew[x.1 as usize]).map(|x| x.1) {
                    laid.ends.push(e << 1 | k);
                    laid.joints.push((e, if k == 0 { before } else { before + len }, k as usize));
                }
                joins.extend(more);
            }
        }
        if let Some(i) = inv3 {
            self.w.unsketch(i);
        }
        self.w.unsketch(inv2);
        if let Some(i) = inv1 {
            self.w.unsketch(i);
        }
        // Every newly doubled stretch must have joined into the loop piece; otherwise leave the single track untouched.
        let all_joined = part_ids.iter().all(|&p| joins.iter().any(|o| matches!(o, Op::Edge { id, data: None } if *id == p)));
        if !all_joined {
            self.release(&fresh.0, &fresh.1);
            return None;
        }
        if let Some(at) = joins.iter().rev().find_map(|o| match o {
            Op::Station { node: m, data: Some(x) } if *m == node => Some(x.at.clone()),
            _ => None,
        }) {
            d.at = at;
        }
        let mut ops = splits;
        ops.extend(edges);
        ops.extend(rekey);
        ops.extend(joins);
        ops.push(Op::Laid(laid));
        ops.push(Op::Station { node, data: Some(d) });
        Some((Op::Batch(ops), fresh))
    }

    /// T-751: what lengthening these stations' platforms to `platform` m would charge now, US$M,
    /// including any built crossovers displaced even by a blueprint station.
    pub fn platform_cost(&mut self, nodes: &[u32], platform: u16) -> f64 {
        let mut sum = 0.0;
        let users = OnceCell::new();
        for &node in nodes {
            let Some(old) = self.w.net.station_data(node) else { continue };
            if old.platform >= platform {
                continue;
            }
            if !old.built && !(self.turnbacks_enabled() && self.reached_crossovers(node, platform).iter().any(|&xo| self.w.net.edge_built[xo as usize])) {
                continue;
            }
            let Ok((op, laid, moved)) = self.lengthen_op(node, StationData { platform, ..old }, &users) else { continue };
            sum += self.w.trial(op).map_or(0.0, |r| r.replacement_charge(moved));
            self.release(&laid.nodes, &laid.edges);
        }
        sum
    }

    /// Remove a station (and its node if no track is left there), as `delete_pieces` does.
    /// Constructed: final, no refund. Its links (T-197) and separated pairs (T-4048) go with it, inside
    /// the edit, so undoing the removal brings them back.
    pub fn remove_station(&mut self, node: u32) -> u32 {
        if self.w.net.station_data(node).is_none() {
            return self.refuse(Issue::NoSuchNode { node });
        }
        self.delete_pieces(&[], &[node])
    }
}

impl TrackApi {
    /// `station_slots` (`blueprint` false) or `station_planned_slots` (true) before the built check.
    fn slots_held(&self, node: u32, blueprint: bool) -> Vec<u8> {
        let net = &self.w.net;
        let Some((e, _)) = net.slot_place(node) else { return vec![] };
        let mut out: Vec<u8> = net
            .node_platforms(node)
            .filter_map(|(_, p)| {
                let a = p.at()?;
                let held = matches!(a, PlatformAt::On { face, .. } if crate::track::net::face_blueprint(face));
                (held == blueprint).then(|| net.slot_on(node, e, a)).flatten()
            })
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// T-5067: maximum lengthwise offset between station centres (as a share of platform length) that snaps and merges them.
pub(super) const STATION_MERGE_ALIGN: f64 = 0.12;

/// T-5067: whether a placement of length `platform` at distance `d` along the track from a station of length `other`
/// is aligned closely enough to snap and merge with it.
#[inline]
pub(super) fn merge_aligned(d: f64, platform: u16, other: u16) -> bool {
    other > 0 && d <= STATION_MERGE_ALIGN * (platform as f64 + other as f64) / 2.0
}

pub const TEMPLATE_SIDE: u8 = 0;
pub const TEMPLATE_ISLAND: u8 = 1;
pub const TEMPLATE_SINGLE: u8 = 2;
pub const TEMPLATE_OUTER: u8 = 3;

/// A station's template and the pointer that picks its tracks (sim x, y; None: the template's default tracks). T-4774:
/// `count`, the tracks Side platforms, Outer and an island cover (2 to `MAX_TRACKS`, 3 for Outer; 0 is 2).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Pick {
    pub template: u8,
    pub count: u8,
    pub pt: Option<[f64; 2]>,
    /// T-3976: the platforms get the template's faces and so take room: the station tool's and free stations'; not
    /// `add_station`'s (`old_pick`).
    pub room: bool,
}

/// T-3976, T-6316 (notes/T-4758.md W1): the faces `template` gives the `c` tracks of its window, left to right (`FACE_LEFT`
/// toward the first), or `None` for a bare track (only `TEMPLATE_OUTER` leaves middle tracks bare): Side faces the outer
/// two out and pairs those between into islands from the left (an odd one left over facing right); Outer faces the first
/// and last out only; Island pairs from the left (an odd last one facing out). None-faced `Some(0)` on one track; the
/// Single template's one platform faces the pointer's side (`pick_plan`).
pub(super) fn template_faces(template: u8, c: usize) -> Vec<Option<u16>> {
    use crate::track::net::{FACE_LEFT, FACE_RIGHT};
    let island = |j: usize| if j % 2 == 0 { FACE_RIGHT } else { FACE_LEFT };
    match template {
        TEMPLATE_ISLAND if c >= 2 => (0..c).map(|j| Some(island(j))).collect(),
        TEMPLATE_SIDE if c >= 2 => (0..c).map(|j| Some(if j == 0 { FACE_LEFT } else if j == c - 1 { FACE_RIGHT } else { island(j - 1) })).collect(),
        TEMPLATE_OUTER if c >= 2 => (0..c).map(|j| if j == 0 { Some(FACE_LEFT) } else if j == c - 1 { Some(FACE_RIGHT) } else { None }).collect(),
        _ => vec![Some(0); c],
    }
}

#[cfg(test)]
#[path = "template_tests.rs"]
mod template_tests;

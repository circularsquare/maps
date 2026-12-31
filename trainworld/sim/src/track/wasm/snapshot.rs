//! What the last edit changed, and the network for the main thread's snapshot.

use super::*;
use super::touched::Ahead;

/// Packed row strides for `edges_info`, `nodes_info`, and `lines_info` (`app/src/workers/infoRows.ts`).
pub const EDGE_INFO_STRIDE: usize = 11;
pub(super) const NODE_INFO_STRIDE: usize = 10;
pub const LINE_INFO_STRIDE: usize = 27;

#[wasm_bindgen]
impl TrackApi {
    // ---- what the last edit changed
    /// What the last edit paid, US$M: construction plus trains (`last_train_charge`).
    pub fn last_charge(&self) -> f64 {
        self.last.as_ref().map_or(0.0, |r| r.charge + self.last_trains)
    }
    pub fn dirty_edges(&self) -> Vec<u32> {
        self.last.as_ref().map_or(vec![], |r| r.dirty.edges.clone())
    }
    /// Lines whose profiles changed (re-upload their phase tables).
    pub fn dirty_lines(&self) -> Vec<u32> {
        self.last.as_ref().map_or(vec![], |r| r.dirty.service.recomputed.clone())
    }
    /// T-1382: the lines whose rows the state must read again since the last call, ascending, or
    /// `[u32::MAX]` for all of them: a line the service rebuilt, rescheduled or recomputed, or that
    /// the net was changed under (every edit's, undo's, preview's, refused edit's and settle's,
    /// however many calls ago), or all after a load, a reload or a water mask that moved an
    /// edge's price. The caller keeps the other lines' rows. T-4113: a noted line whose stamp (everything the
    /// rows read of it) is as at the last take is left out: a settle notes every line it scheduled, most unmoved.
    pub fn take_changed_lines(&mut self) -> Vec<u32> {
        let mut v = self.w.svc.take_changed();
        if self.w.net.take_repriced() && v.first() != Some(&u32::MAX) {
            v = vec![u32::MAX];
        }
        self.take_stamped(v)
    }
    /// `take_changed_lines` for a state of the rows alone. While answered edits owe their train work, only the lines edits
    /// changed and `also` are taken: what the train work moved stays noted for the next `take_changed_lines`, as a click
    /// often begins that work again.
    pub fn take_edited_lines(&mut self, also: &[u32]) -> Vec<u32> {
        if !self.w.owes() || self.w.net.repriced() {
            return self.take_changed_lines();
        }
        match self.w.svc.take_edited(also) {
            Some(v) => self.take_stamped(v),
            None => self.take_changed_lines(),
        }
    }
    fn take_stamped(&mut self, noted: Vec<u32>) -> Vec<u32> {
        // (T-4299: the kept money first, whose model state the track limits are worked out for once; the state's first read,
        // so with every line's money compared)
        self.kept_with(true);
        let a = self.stamped_kept(noted);
        self.stamped_rows = a.rows;
        self.keep_stamps(a.now);
        a.out
    }
    /// [line, length, line_polylines_of(&[line])..., length, line_run_rows(line)...] for each stamped line returned by the
    /// take, including a whole read.
    pub fn take_stamped_rows(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.stamped_rows)
    }
    /// The edit's map patch compares its own fields against the page, so it needs no line stamps.
    pub fn peek_noted_lines(&self) -> Vec<u32> {
        if self.w.net.repriced() { vec![u32::MAX] } else { self.w.svc.peek_changed() }
    }
    /// Of `peek_noted_lines`, those edits changed, or `[u32::MAX]` when every line is noted.
    pub fn peek_edited_lines(&self) -> Vec<u32> {
        if self.w.net.repriced() { None } else { self.w.svc.peek_edited() }.unwrap_or_else(|| vec![u32::MAX])
    }
    /// Whether `peek_changed_lines` would list noted line `l`.
    pub fn line_moved(&mut self, l: u32) -> bool {
        self.kept_now();
        let mut a = Ahead { noted: vec![l], ..Ahead::default() };
        self.stamped(&mut a, 1);
        !a.out.is_empty()
    }
    /// `take_changed_lines` without taking: what has changed since, for the phase tables to be read
    /// after the trials that pricing a planned line runs (T-1540).
    pub fn peek_changed_lines(&mut self) -> Vec<u32> {
        if self.w.net.repriced() {
            return vec![u32::MAX];
        }
        // (T-4299: with the kept money's track limits, and kept for the take that follows)
        self.kept_now();
        let a = self.stamped_kept(self.w.svc.peek_changed());
        let out = a.out.clone();
        if !self.stamps_off {
            self.ahead = Some(a);
        }
        out
    }

    /// A click may interrupt before the take consumes the change lists. 0 done, 1 refreshed, 2 advanced one line.
    pub fn stamp_ahead(&mut self) -> u8 {
        if self.stamps_off {
            return 0;
        }
        let noted = self.peek_noted_lines();
        if noted.is_empty() || noted[0] == u32::MAX {
            return 0;
        }
        self.kept_now();
        let (mut a, reused) = self.ahead_for(noted);
        let step = if !reused {
            1
        } else if a.now.len() == a.noted.len() {
            0
        } else {
            self.advance_stamps(&mut a, 1);
            2
        };
        self.ahead = Some(a);
        step
    }

    fn ahead_for(&mut self, noted: Vec<u32>) -> (Ahead, bool) {
        let gen = self.kept.gen;
        match self.ahead.take() {
            Some(a) if a.gen == gen && a.noted == noted => (a, true),
            _ => (Ahead { gen, noted, ..Ahead::default() }, false),
        }
    }

    fn stamped_kept(&mut self, noted: Vec<u32>) -> Ahead {
        let (mut a, _) = self.ahead_for(noted);
        self.advance_stamps(&mut a, usize::MAX);
        a
    }

    fn advance_stamps(&mut self, a: &mut Ahead, limit: usize) {
        self.stamped(a, limit);
    }
    /// T-1382: the nodes whose station name was set or cleared since the last call, ascending, or
    /// `[u32::MAX]` when the caller knows none of them (a new network).
    pub fn take_name_changes(&mut self) -> Vec<u32> {
        self.w.net.take_name_changes()
    }
    /// Lines whose service changed for demand (stops, frequency, running, a time moving 5 s); with none, T-4514: the
    /// edit's lines on a shared stretch whose wait moved past `span::gaps::MOVE_S` since `shared_gaps` (a row's Offset,
    /// a re-spacing).
    pub fn dirty_demand_lines(&self) -> Vec<u32> {
        let Some(r) = self.last.as_ref() else { return vec![] };
        if !r.dirty.service.demand.is_empty() {
            return r.dirty.service.demand.clone();
        }
        if !self.w.gap_on {
            return vec![];
        }
        self.gaps.moved(&self.w.net, &self.w.svc, &r.dirty.lines)
    }
    /// T-5417: lines affected by the last committed edit, as flat `[line, kind, at]` triples.
    pub fn edit_impact(&self) -> Vec<f64> {
        crate::track::world::impact_triples(&self.impact)
    }

    /// T-4514: of `lines`, those on a shared stretch whose wait moved past `span::gaps::MOVE_S` since `shared_gaps`:
    /// for services worked out after their edit's answer (`take_settled_demand`'s).
    pub fn gaps_moved(&self, lines: &[u32]) -> Vec<u32> {
        if !self.w.gap_on {
            return vec![];
        }
        self.gaps.moved(&self.w.net, &self.w.svc, lines)
    }

    // ---- the network, for the main thread's snapshot
    /// Per live edge, `EDGE_INFO_STRIDE` numbers: id, a, b, tracks, constructed (1/0), length m, cost US$M,
    /// lowest speed limit km/h, lowest and highest level, whether a ramp sets that limit (1/0).
    pub fn edges_info(&self) -> Vec<f64> {
        let mut out = vec![];
        for e in 0..self.w.net.edge_count() as u32 {
            self.edge_info_into(e, &mut out);
        }
        out
    }
    /// T-4214: `edges_info`'s numbers for the live edges among `ids` (a gone one has none).
    pub fn edges_info_of(&self, ids: &[u32]) -> Vec<f64> {
        let mut out = vec![];
        for &e in ids {
            self.edge_info_into(e, &mut out);
        }
        out
    }
    /// T-3955: how many live tracks, then per live track 7 numbers: track id, piece (edge id), way (1 a to b, 2 b to
    /// a, 3 both), offset from the piece's centre line (m, left looking from a to b), partner's track id (-1 none), and
    /// the offset it is drawn at where it meets the node at the piece's end a and end b; then the single-lead links to
    /// draw, 6 numbers each: node, the piece it runs along, its end there (0 a, 1 b), the offsets (m, as the tracks')
    /// of the track it leaves at the node and the one it reaches, and the single track's piece (`Network::leads_at`).
    pub fn track_rows(&self) -> Vec<f32> {
        let n = &self.w.net;
        let live: Vec<u32> = (0..n.edge_count() as u32).filter(|&e| n.edge_ok(e)).collect();
        let leads = n.leads_at(&live);
        let mut out = self.track_rows_of(&live);
        out.extend(leads.iter().flat_map(|l| [l.node as f32, l.piece as f32, l.end as f32, l.from.own_line_m() as f32, l.to.own_line_m() as f32, l.single as f32]));
        out
    }

    /// Count and tracks only. Single-lead links belong to the whole drawing.
    pub fn track_rows_of(&self, ids: &[u32]) -> Vec<f32> {
        self.track_rows_from(ids.iter().copied())
    }

    /// Missing pairs where rails of 2+ track pieces meet within `LEAD_M` at a node: flat `[node, a, b]` triples.
    pub fn unjoined_meets(&self) -> Vec<u32> {
        let n = &self.w.net;
        let nodes: Vec<u32> = (0..n.node_count() as u32)
            .filter(|&k| n.node_ok(k) && n.port_count(k) >= 2)
            .collect();
        n.meet_pairs(&nodes).pairs.into_iter().flat_map(|(node, (a, b))| [node, a, b]).collect()
    }

    /// T-4067: the track ends that connect to nothing across their node (`Join::Loose`, or a link no end across holds,
    /// `Join::Link`), which the track tool connects a single to: 3 numbers each, the piece, the track's index in id
    /// order (`track_rows`' order) and its end (0 a, 1 b).
    pub fn loose_track_ends(&self) -> Vec<u32> {
        self.loose_track_ends_from(0..self.w.net.edge_count() as u32)
    }

    pub fn loose_track_ends_of(&self, ids: &[u32]) -> Vec<u32> {
        self.loose_track_ends_from(ids.iter().copied())
    }

    /// An edge's centre line for drawing: x, y, height (m) triples.
    /// Curve-limited km/h for every consecutive segment in edge_render's point triples.
    pub fn edge_render_speeds(&self, e: u32) -> Vec<f32> {
        let n = &self.w.net;
        if !n.edge_ok(e) { return vec![]; }
        render_speeds(n.edge_pieces(e), n.edge_vert(e), n.v_cap(e), n.edge_ramp[e as usize] == 0)
    }

    pub fn edge_render(&self, e: u32) -> Vec<f64> {
        let mut out = vec![];
        if self.w.net.edge_ok(e) {
            render_samples(self.w.net.edge_pieces(e), self.w.net.edge_vert(e), &mut out);
        }
        out
    }
    /// An edge as a polyline (x, y pairs, local metres), `lateral` metres to the left.
    pub fn edge_polyline(&self, e: u32, lateral: f64) -> Vec<f64> {
        let mut pts = vec![];
        geom::sample(self.w.net.edge_pieces(e), 50.0, 0.05, lateral, &mut pts);
        pts.iter().flat_map(|p| [p[0], p[1]]).collect()
    }
    /// Per live node, 10 numbers: id, x, y, level, edge ends, constructed edge ends, flags (1
    /// flying, 2 moves through it can cross, T-3103; 4 one-way track runs in with no way on, 8 one-way
    /// track runs out with no way in, T-3164), platform length (0 = no station), station
    /// constructed, heading (rad).
    pub fn nodes_info(&self) -> Vec<f64> {
        let mut out = vec![];
        let busy = crate::track::capacity::conflict_nodes(&self.w.net, &self.w.svc.lines);
        for k in 0..self.w.net.node_count() as u32 {
            self.node_info_into(k, &mut |k| busy.binary_search(&k).is_ok(), &mut out);
        }
        out
    }
    /// T-8401: where the mark of track no train can use stands at a station, [x, y]; empty without one.
    pub fn unusable_at(&self, node: u32) -> Vec<f64> {
        self.w.net.unusable_at(node).map_or(vec![], |p| p.to_vec())
    }

    /// T-4214: `nodes_info`'s numbers for the live nodes among `ids` (a gone one has none); the lines' conflict nodes
    /// are worked out only for a built junction among them.
    pub fn nodes_info_of(&mut self, ids: &[u32]) -> Vec<f64> {
        // (T-4299: a junction's crossing moves from the pairs kept per node)
        self.kept_now();
        let mut out = vec![];
        for &k in ids {
            self.node_info_into(k, &mut |k| self.kept.busy(k), &mut out);
        }
        out
    }
    /// Per crossing of two edges at one height, 6 numbers: x, y, kind (0 flat, 1 bad, 2 flat with a line on one edge only), level (a
    /// flat crossing's, else 0), built (1 when both its edges are constructed), tram tracks
    /// (`Network::crossing_trams`, T-3062). For the map's marks (T-629).
    pub fn crossings_info(&mut self) -> Vec<f64> {
        // (T-4299: the edges in use kept per line, `wasm/kept.rs`)
        self.kept_now();
        self.kept.crossings(&self.w)
    }
    /// T-5245: inactive/blueprint flat crossings (`[x, y, kind=0, level, built, trams]`), shown while placing track.
    pub fn inactive_crossings_info(&mut self) -> Vec<f64> {
        self.kept_now();
        self.kept.inactive_crossings(&self.w)
    }
    /// Per cable tower: x, y, heading along the cable (rad), built (1/0), level, half the turn of the bend it stands in (rad, + to
    /// the left along that heading; 0 for none) and that bend's radius (m).
    pub fn cable_towers(&self) -> Vec<f64> {
        let n = &self.w.net;
        let mut out = vec![];
        let mut near = std::collections::HashMap::new();
        // Cable that waits to move isn't drawn where the network has it.
        let cables = (0..n.edge_count() as u32).filter(|&e| n.edge_kind[e as usize] == TrackKind::Cable && n.edge_ok(e) && !n.waits_to_move(&n.move_plan, e));
        let cables: Vec<(u32, Vec<Turn>)> = cables.map(|e| (e, turns_of(n.edge_pieces(e)))).collect();
        let joints = turned_joints(n, &cables);
        let cables = cables.into_iter().map(|(e, turns)| {
            let i = e as usize;
            let len = n.edge_len[i];
            let mut bends: Vec<(f64, f64, f64)> = vec![];
            for t in turns {
                let mut bend = Some(((t.s0 + t.s1) / 2.0, t.angle / 2.0, t.r));
                // A turn at a click already carries that node's tower.
                for (node, end, at) in [(n.edge_a[i], 0.0, t.at_ends(len)[0]), (n.edge_b[i], len, t.at_ends(len)[1])] {
                    if at && n.port_count(node) > 1 {
                        if let Some(&(on, tower)) = joints.get(&node) {
                            bend = (on == e).then_some(tower);
                        }
                        if let Some((s, ..)) = bend {
                            near.insert(node, (e, (s - end).abs()));
                        }
                    }
                }
                bends.extend(bend);
            }
            (e, bends)
        });
        let cables: Vec<_> = cables.collect();
        let mut placed = std::collections::HashSet::new();
        for (e, bends) in cables {
            let i = e as usize;
            let (len, pieces, vert) = (n.edge_len[i], n.edge_pieces(e), n.edge_vert(e));
            // Measure through a shared end to the neighbouring bend, so the gap across the join counts too.
            let mut anchors: Vec<f64> = bends.iter().map(|b| b.0).collect();
            let mut at = bends;
            for (node, end, sign) in [(n.edge_a[i], 0.0, -1.0), (n.edge_b[i], len, 1.0)] {
                let index = if end == 0.0 { 0 } else { anchors.len() };
                match near.get(&node) {
                    Some(&(other, offset)) if other != e => anchors.insert(index, end + sign * offset),
                    Some(_) => (),
                    None => {
                        anchors.insert(index, end);
                        if placed.insert(node) {
                            at.push((end, 0.0, 0.0));
                        }
                    }
                }
            }
            for w in anchors.windows(2) {
                let k = ((w[1] - w[0]) / TOWER_GAP_M).ceil() as u32;
                at.extend((1..k).map(|j| w[0] + (w[1] - w[0]) * j as f64 / k as f64).map(|s| (s, 0.0, 0.0)));
            }
            // a train at the end of a line stands half a platform in
            let stand = |k: u32| n.is_station(k).then(|| if n.port_count(k) == 1 { n.platform_len(k) as f64 / 2.0 } else { 0.0 });
            let mut stops: Vec<f64> = n.cuts_of(e).iter().map(|c| c.1).collect();
            stops.extend(stand(n.edge_a[i]));
            stops.extend(stand(n.edge_b[i]).map(|d| len - d));
            for (s, half, r) in at {
                if stops.iter().all(|p| (p - s).abs() > TOWER_STATION_M) {
                    let (x, y, th) = geom::pos_at(pieces, s);
                    out.extend([x, y, th, n.edge_built[i] as u8 as f64, crate::track::cost::level_of(geom::height_at(vert, s)).levels(), half, r]);
                }
            }
        }
        out
    }
    /// Where the last route, edge or node-move preview makes a crossing or a flat junction:
    /// x, y, kind (0 crossing, 1 junction), tram tracks of a crossing (`Network::crossing_trams`,
    /// T-3535) per mark (T-629).
    pub fn preview_marks(&self) -> Vec<f64> {
        self.preview_marks.clone()
    }
    /// Per rendered segment of the last route or edge preview polyline (the segments `preview_render_speeds` has), its
    /// track: 0 single, 255 double (T-3134).
    pub fn preview_render_lanes(&self) -> Vec<u8> {
        self.preview_lanes.clone()
    }
    /// T-5171: whether the last route preview drew individual tracks of a 3+ track or wide/spread double piece
    /// (`F_MEMBER`, matching `network.ts`).
    pub fn preview_member(&self) -> bool {
        self.preview_member
    }
    /// A rail end still differs after applying the start ramps the page can draw.
    pub fn preview_off_line(&self) -> bool {
        self.preview_off_line
    }
    /// For the page's tangent ghost, centre-line shift then each slot's own offset and ramp (amplitude, position, length in m, shape).
    pub fn preview_start_rows(&self) -> Vec<f64> {
        self.preview_start_rows.clone()
    }
    /// T-5171, T-7156: shared rail-drawing geometry constants from `params.rs`: `[TRACK_PITCH_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M, PAIR_COVER_M]`.
    pub fn draw_params() -> Vec<f64> {
        vec![TRACK_PITCH_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M, PAIR_COVER_M]
    }
    pub fn node_name(&self, id: u32) -> String {
        if (id as usize) < self.w.net.node_count() { self.w.net.station_name(id).to_string() } else { String::new() }
    }
    /// Per live line, `LINE_INFO_STRIDE` numbers: id, colour (0xRRGGBB), ok, running, broken, tph high, medium,
    /// low, cars, path length m, round trip s x3, trains needed x3, delay s x3, dwell s,
    /// turnaround s, cars that fit, lap m, turning ends, total stop dwell s, built, running cost saving.
    pub fn lines_info(&self) -> Vec<f64> {
        self.line_rows_for(0..self.w.net.line_count() as u32)
    }
    pub fn lines_info_of(&self, ids: &[u32]) -> Vec<f64> {
        self.line_rows_for(ids.iter().copied())
    }
}

impl TrackApi {
    fn line_rows_for(&self, ids: impl Iterator<Item = u32>) -> Vec<f64> {
        let n = &self.w.net;
        let mut out = vec![];
        for l in ids {
            if !n.line_ok(l) {
                continue;
            }
            let start = out.len();
            let i = l as usize;
            let svc = self.w.svc_any(l);
            let ok = svc.map_or(false, |s| s.ok);
            let running = svc.map_or(false, |s| s.running);
            out.extend([l as f64, n.line_colour[i] as f64, ok as u8 as f64, running as u8 as f64, n.line_broken[i] as u8 as f64]);
            // per row (high, medium, low), each from its slot (or its own rate when hours mix slots)
            out.extend(self.line_tph_now(i).iter().map(|&t| t as f64));
            out.push(n.line_cars[i] as f64);
            match svc.filter(|s| s.ok) {
                Some(s) => {
                    out.push(s.runs[0].len);
                    out.extend(n.rows_of(s.round_trip));
                    out.extend(self.line_trains_now(i).map(|t| t as f64));
                    out.extend(n.rows_of(s.delay));
                    out.extend([s.stand.dwell_s, s.stand.terminus_s, s.cars as f64]);
                    out.extend([s.lap_m(), s.carries_on[..s.live_runs()].iter().filter(|&&on| !on).count() as f64]);
                    out.push(self.stop_seconds(i));
                }
                None => {
                    out.extend([0.0; 4]);
                    out.extend(self.line_trains_now(i).map(|t| t as f64));
                    out.extend([0.0; 3]);
                    let (dwell, turn) = n.line_stand_s(l);
                    out.extend([dwell as f64, turn as f64, 0.0, 0.0, 0.0, 0.0]);
                }
            }
            out.push(svc.is_some_and(|s| s.built) as u8 as f64);
            out.push(svc.filter(|s| s.ok).map_or(0.0, |s| s.saving()));
            debug_assert_eq!(out.len() - start, LINE_INFO_STRIDE);
        }
        out
    }
}

#[wasm_bindgen]
impl TrackApi {
    /// T-4194: settle rounds (service updates) this thread has run so far; the clock reads the
    /// difference around an edit to log how many it took.
    pub fn settle_rounds(&self) -> u32 {
        crate::track::world::SETTLE_UPDATES.with(|c| c.get())
    }
    pub fn line_exists(&self, id: u32) -> bool {
        self.w.net.line_ok(id)
    }
    pub fn live_lines_of(&self, ids: &[u32]) -> Vec<u32> {
        ids.iter().copied().filter(|&id| self.w.net.line_ok(id)).collect()
    }
    /// The fallback for an empty symbol is language-dependent, so the worker resolves it.
    pub fn line_badges(&self, excluded: &[u32]) -> Vec<String> {
        let excluded: HashSet<u32> = excluded.iter().copied().collect();
        let n = &self.w.net;
        let mut out = vec![];
        for i in 0..n.line_count() {
            if n.line_alive[i] && !excluded.contains(&(i as u32)) {
                out.push(n.line_name[i].clone());
                out.push(n.line_symbol[i].clone());
            }
        }
        out
    }
    pub fn line_colour(&self, id: u32) -> u32 {
        self.w.net.line_colour.get(id as usize).copied().unwrap_or_default()
    }
    pub fn line_name(&self, id: u32) -> String {
        self.w.net.line_name.get(id as usize).cloned().unwrap_or_default()
    }
    pub fn line_symbol(&self, id: u32) -> String {
        self.w.net.line_symbol.get(id as usize).cloned().unwrap_or_default()
    }

    /// A line's stops; a bus line's as its service places them (T-1464, `bus::plan`), empty while
    /// it has none.
    pub fn line_stops(&self, id: u32) -> Vec<u32> {
        if self.w.net.is_bus(id) {
            return self.w.svc.lines.get(id as usize).map_or(vec![], |l| l.stops.clone());
        }
        if self.w.net.line_ok(id) {
            self.w.net.line_stops(id).to_vec()
        } else {
            vec![]
        }
    }
    /// T-4272: whether line `id` is broken on the track as it is now (`lines_info`'s flag, read alone).
    pub fn line_broken(&self, id: u32) -> bool {
        self.w.line_broken(id)
    }
    /// The `Issue` variant name when line `id` fails `check_line` (e.g. `"NoWayBack"`), or empty if it runs.
    pub fn line_issue(&self, id: u32) -> String {
        if !self.w.net.line_ok(id) {
            return String::new();
        }
        match self.w.net.check_line(id) {
            Ok(_) => String::new(),
            Err(i) => issue_kind(&self.w.net, &i),
        }
    }
    /// The line's path, `edge << 1 | direction` (`net::app_entry`), first stop to last.
    pub fn line_path(&self, id: u32) -> Vec<u32> {
        if self.w.net.line_ok(id) {
            app_path(self.w.net.line_path(id))
        } else {
            vec![]
        }
    }
    /// T-4037: per entry of `line_path`, the window of its piece it runs over, `[from, to]` as fractions of the
    /// piece's length from its end a (`[0, 1]` for a whole piece): the parts it stands for (`app_groups`) together.
    pub fn line_path_windows(&self, id: u32) -> Vec<f64> {
        let n = &self.w.net;
        if !n.line_ok(id) {
            return vec![];
        }
        let path = n.line_path(id);
        let wins = n.line_windows(id, 0, path);
        crate::track::net::app_groups(path)
            .into_iter()
            .flat_map(|r| {
                let len = n.edge_len.get(path_edge(path[r.start]) as usize).copied().unwrap_or(0.0).max(1e-9);
                let (a, b) = wins[r].iter().map(|w| w.unwrap_or((0.0, len))).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), w| (a.min(w.0), b.max(w.1)));
                [(a / len).clamp(0.0, 1.0), (b / len).clamp(0.0, 1.0)]
            })
            .collect()
    }
    /// T-3117: the path of the line's return run, last stop to first, as `line_path`'s entries; empty where it mirrors
    /// the path (`runrows::mirrors`). Read from the network, so while services are owed it is already the pieces of the
    /// return rows `line_run_rows` sends once they settle.
    pub fn line_back_path(&self, id: u32) -> Vec<u32> {
        let n = &self.w.net;
        let rail = n.line_bus.get(id as usize).map_or(true, |b| b.is_none()) && n.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        if !n.line_ok(id) || !rail || n.line_runs_once(id) {
            return vec![];
        }
        let back = n.back_path(id).unwrap_or_default();
        if super::runrows::mirrors(n, n.line_path(id), &back) { vec![] } else { app_path(&back) }
    }
    /// T-4038, T-6108: the pieces of two or more tracks running ways other than the running side's (`Tracks::own_ways`),
    /// drawn track by track, each as its edge id, its track count and each slot's way (`WAY_*`, slots from the left looking a to b).
    pub fn own_way_pieces(&self) -> Vec<u32> {
        self.own_way_pieces_from(0..self.w.net.edge_count() as u32)
    }

    pub fn own_way_pieces_of(&self, ids: &[u32]) -> Vec<u32> {
        self.own_way_pieces_from(ids.iter().copied())
    }

    /// Directions alone cannot distinguish a widened double from a quad drawn with alternating directions.
    pub fn own_way_sides(&self) -> Vec<u32> {
        self.own_way_sides_from(0..self.w.net.edge_count() as u32)
    }

    pub fn own_way_sides_of(&self, ids: &[u32]) -> Vec<u32> {
        self.own_way_sides_from(ids.iter().copied())
    }
    /// T-4775, T-6082, T-6080: the tracks of 2+ whose way the player set (`TrackRec::set`), as pairs: edge, slot
    /// (from the left looking a to b).
    pub fn set_way_tracks(&self) -> Vec<u32> {
        self.set_way_tracks_from(0..self.w.net.edge_count() as u32)
    }

    pub fn set_way_tracks_of(&self, ids: &[u32]) -> Vec<u32> {
        self.set_way_tracks_from(ids.iter().copied())
    }
    /// Edge id and the platform walk at each end. Omit rows with two default stops.
    pub fn platform_continues(&self) -> Vec<i32> {
        self.platform_continues_from(0..self.w.net.edge_count() as u32)
    }

    pub fn platform_continues_of(&self, ids: &[u32]) -> Vec<i32> {
        self.platform_continues_from(ids.iter().copied())
    }

    pub fn planned_joints(&self) -> Vec<u32> {
        self.planned_joints_from(0..self.w.net.edge_count() as u32)
    }

    pub fn planned_joints_of(&self, ids: &[u32]) -> Vec<u32> {
        self.planned_joints_from(ids.iter().copied())
    }

    /// T-4085: the tracks still in the blueprint on constructed pieces (`TrackRec::planned`), as threes: edge, the
    /// track's index among its piece's tracks (`track_rows`' order), its slot (from the left looking a to b).
    pub fn planned_tracks(&self) -> Vec<u32> {
        self.planned_tracks_from(0..self.w.net.edge_count() as u32)
    }

    pub fn planned_tracks_of(&self, ids: &[u32]) -> Vec<u32> {
        self.planned_tracks_from(ids.iter().copied())
    }
    /// T-3348: the stations the return run stops at, first stop to last (the order of `line_stops`),
    /// where one is not the line's own stop (a platform on its own track beside it); else empty.
    pub fn line_back_stops(&self, id: u32) -> Vec<u32> {
        let Some(ls) = self.svc_line(id).filter(|l| !l.is_bus() && !l.asymmetric) else { return vec![] };
        let n = ls.runs[1].stop_idx.len();
        let back: Vec<u32> = (0..n).rev().filter_map(|k| ls.stop_node(1, k)).collect();
        if back.len() != ls.stops.len() || back == ls.stops { vec![] } else { back }
    }
    /// T-4897: whether exact rail line `id` has two runs with no common stop order (`LineSvc::asymmetric`),
    /// packed for demand as two one-way lines.
    pub fn line_exact_asymmetric(&self, id: u32) -> bool {
        self.svc_line(id).map_or_else(|| self.w.net.exact_asymmetric(id), |ls| ls.asymmetric)
    }
    /// T-4897: run 1's stop stations in run 1's travel order (`LineSvc::stop_node`), for asymmetric exact lines;
    /// empty for a bus, ferry or one-way line.
    pub fn line_back_run_stops(&self, id: u32) -> Vec<u32> {
        let Some(ls) = self.svc_line(id).filter(|l| !l.is_bus() && !l.one_way) else { return vec![] };
        (0..ls.runs[1].stop_idx.len()).filter_map(|k| ls.stop_node(1, k)).collect()
    }
    /// T-3960: the stations the forward run stops at, first stop to last, where one is not the line's own stop (a
    /// stored pick: the other leg of a split, or the station beside a one-track station, T-3348); else empty. As
    /// `line_back_stops`, for demand.
    pub fn line_fwd_stops(&self, id: u32) -> Vec<u32> {
        let Some(ls) = self.svc_line(id).filter(|l| !l.is_bus()) else { return vec![] };
        let fwd: Vec<u32> = (0..ls.runs[0].stop_idx.len().min(ls.stops.len())).filter_map(|k| ls.stop_node(0, k)).collect();
        if fwd.len() != ls.stops.len() || fwd == ls.stops { vec![] } else { fwd }
    }
    /// Where each stop is along a run's path, m (the train's middle when standing).
    pub fn line_stop_s(&self, line: u32, run: usize) -> Vec<f64> {
        self.svc_line(line).map_or(vec![], |l| l.runs[run].stop_s.clone())
    }
    /// T-3758: per hop of a run (stop to stop in its order, as `line_stop_s`), the fare zone codes
    /// (`StationData::fare`) of the stations its trains pass on the way without stopping there:
    /// a count, then the codes. Empty for no such line; a bus or ferry passes none.
    pub fn line_pass_fares(&self, line: u32, run: usize) -> Vec<u32> {
        let Some(l) = self.svc_line(line) else { return vec![] };
        let (net, r) = (&self.w.net, &l.runs[run]);
        let mut out = vec![];
        for w in r.stop_idx.windows(2) {
            let (a, b) = (w[0] as usize + 1, w[1] as usize);
            let at = out.len();
            out.push(0);
            if a < b && b <= r.nodes.len() {
                for &n in &r.nodes[a..b] {
                    if net.is_station(n) && net.station_fare(n) != 0 {
                        out.push(net.station_fare(n));
                    }
                }
            }
            out[at] = (out.len() - at - 1) as u32;
        }
        out
    }

}

impl TrackApi {
    /// Line `i`'s trains at each level as the service runs them, else as set (`lines_info`'s).
    /// Where the line's hours mix a slot or move a row out of its default slot, each row reads
    /// its own allocated trains rather than the mixed slot's max.
    pub(super) fn line_trains_now(&self, i: usize) -> [u32; 3] {
        let n = &self.w.net;
        match self.w.svc_any(i as u32).filter(|s| s.ok) {
            Some(s) => std::array::from_fn(|r| {
                let slot = n.row_slot(i, r);
                match n.line_trains[i] {
                    Some(t) if n.mixed(i, slot).is_some() || n.place(i, slot) != r => t[r],
                    _ => s.trains[slot],
                }
            }),
            None => n.line_trains[i].unwrap_or([0; 3]),
        }
    }

    /// Line `i`'s weekday trains an hour at high, medium and low (`lines_info`).
    /// Where the line's hours mix slots, each row reads its own rate across the slots it covers
    /// (`Network::place_tph`).
    pub(super) fn line_tph_now(&self, i: usize) -> [f32; 3] {
        let n = &self.w.net;
        if n.mix(i).is_none() {
            return n.rows_of(n.line_tph[i]);
        }
        let svc = self.w.svc_any(i as u32).filter(|s| s.ok);
        std::array::from_fn(|r| {
            let mut best = f32::INFINITY;
            for s in n.slots().filter(|&s| n.place_in(i, s, r)) {
                let trip = svc.map_or(0.0, |ls| ls.round_trip[s]);
                best = best.min(n.place_tph(i, s, r, n.line_tph[i][s], trip));
            }
            if best.is_finite() { best } else { 0.0 }
        })
    }
}

#[cfg(test)]
mod drawn_tests {
    //! T-3955: where each track is drawn at its ends (`track_rows`, stored when laid: `ends.rs`), both running sides.
    use super::*;

    fn api(right_hand: bool) -> TrackApi {
        let mut a = TrackApi::new(-73.985, 40.758, right_hand);
        a.set_auto_crossovers(false);
        a.set_cash(1e9);
        a
    }
    fn free(x: f64, y: f64) -> [f64; 5] {
        [0.0, 0.0, x, y, 0.0]
    }
    fn ends(a: [f64; 5], b: [f64; 5]) -> Vec<f64> {
        a.iter().chain(b.iter()).copied().collect()
    }
    fn node_near(a: &TrackApi, x: f64, y: f64) -> u32 {
        let n = &a.w.net;
        let d = |k: u32| (n.node_x[k as usize] - x).hypot(n.node_y[k as usize] - y);
        (0..n.node_count() as u32).filter(|&k| n.node_ok(k)).min_by(|&p, &q| d(p).total_cmp(&d(q))).unwrap()
    }
    fn on_edge(a: &TrackApi, x: f64, y: f64) -> [f64; 5] {
        let n = &a.w.net;
        let e = (0..n.edge_count() as u32).find(|&e| n.edge_ok(e) && n.project(e, x, y).1 < 1.0).unwrap();
        [2.0, e as f64, x, y, 0.0]
    }
    /// The rows of piece `e`: (offset, drawn at a, drawn at b) per track.
    fn rows(a: &TrackApi, e: u32) -> Vec<(f32, f32, f32)> {
        let v = a.track_rows();
        v[1..1 + 7 * v[0] as usize].chunks(7).filter(|r| r[1] as u32 == e).map(|r| (r[3], r[5], r[6])).collect()
    }
    fn single(a: &TrackApi) -> u32 {
        (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1).unwrap()
    }
    fn end_at(a: &TrackApi, e: u32, n: u32) -> usize {
        (0..2u32).find(|&k| a.w.net.end_node(e, k) == n).unwrap() as usize
    }

    /// One-way legs at a flyover's junction, laid without joins (before T-3137): each meets a track of the main, and
    /// setting its way leaves it there (T-5474, R12), on either running side.
    #[test]
    fn t3955_one_way_legs_keep_their_track() {
        for right_hand in [true, false] {
            let mut a = api(right_hand);
            assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
            assert_eq!(a.add_route(&ends(on_edge(&a, 3000.0, 0.0), free(4500.0, 1500.0)), &[], 1, false), 0, "{}", a.issues());
            let s = single(&a);
            for e in 0..a.w.net.edge_count() as u32 {
                if a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 1 {
                    let d = a.w.net.edge_data(e).unwrap();
                    a.w.apply(Op::Edge { id: e, data: Some(EdgeData { tracks: d.tracks.cleared_at(0).cleared_at(1), ..d }) }).unwrap();
                }
            }
            let j = node_near(&a, 3000.0, 0.0);
            let k = end_at(&a, s, j);
            let at_j = |a: &TrackApi| {
                let net = &a.w.net;
                let (x, y, _) = net.track_pos_at(s, net.edge_recs[s as usize].recs()[0].key, if k == 0 { 0.0 } else { net.edge_len[s as usize] });
                (x, y)
            };
            let laid = at_j(&a);
            let net = &a.w.net;
            let off = (laid.0 - net.node_x[j as usize]).hypot(laid.1 - net.node_y[j as usize]) / net.k_at(laid.1);
            assert!((off - 2.0).abs() < 1e-3, "drawn on a track of the main: {off} m off its node");
            for way in [1u8, 2] {
                assert_eq!(a.set_edges_oneway(&[s], &[way]), 0, "{}", a.issues());
                assert_eq!(at_j(&a), laid,"right_hand {right_hand} way {way}: the leg stays where it was laid");
            }
        }
    }

}

impl TrackApi {
    /// `edges_info`'s numbers for edge `e`, if it is live.
    fn edge_info_into(&self, e: u32, out: &mut Vec<f64>) {
        let n = &self.w.net;
        if (e as usize) >= n.edge_count() || !n.edge_ok(e) {
            return;
        }
        let i = e as usize;
        // the track's own: the player's limit on it (T-3405) is not a curve
        // a ramp is named only where it is slower than every curve
        let cap = n.v_kind_cap(e, n.edge_kind[i]);
        let (vmin, slow_ramp) = n.edge_limits(e, cap).iter().fold((cap, false), |(v, ramp), l| if l.v < v || (l.v == v && !l.ramp) { (l.v, l.ramp) } else { (v, ramp) });
        let zs = n.edge_vert(e).iter().map(|v| v[1]);
        let (lo, hi) = zs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
        let row: [f64; EDGE_INFO_STRIDE] = [e as f64, n.edge_a[i] as f64, n.edge_b[i] as f64, n.edge_tracks[i] as f64, n.edge_built[i] as u8 as f64, n.edge_len[i], n.edge_cost[i], vmin * 3.6, crate::track::cost::level_of(lo).levels(), crate::track::cost::level_of(hi).levels(), slow_ramp as u8 as f64];
        out.extend(row);
    }

    /// `nodes_info`'s 10 numbers for node `k`, if it is live; `busy`: whether a line's moves conflict there.
    fn node_info_into(&self, k: u32, busy: &mut dyn FnMut(u32) -> bool, out: &mut Vec<f64>) {
        let n = &self.w.net;
        if (k as usize) >= n.node_count() || !n.node_ok(k) {
            return;
        }
        let i = k as usize;
        let geom_crosses = crate::track::capacity::junction_crosses(n, k);
        // T-5204: a flat junction shows always only where active running lines have crossing moves through it;
        // T-5245: bit 4 carries the geometric flat-junction flag so the map can also show inactive ones while placing track
        let crosses = geom_crosses && busy(k);
        let flags = n.node_flying[i] as u8 | (crosses as u8) << 1 | n.node_unusable(k) << 2 | (geom_crosses as u8) << 4;
        let row: [f64; NODE_INFO_STRIDE] = [k as f64, n.node_x[i], n.node_y[i], n.node_level[i].levels(), n.port_count(k) as f64, n.built_ports(k) as f64, flags as f64, n.platform_len(k) as f64, n.station_built(k) as u8 as f64, n.node_heading[i]];
        out.extend(row);
    }
}

impl TrackApi {
    fn track_rows_from(&self, ids: impl Iterator<Item = u32>) -> Vec<f32> {
        let n = &self.w.net;
        let mut out = vec![0.0];
        for e in ids.filter(|&e| n.edge_ok(e)) {
            for t in n.piece_tracks(e) {
                let tr = n.track(t);
                let d = n.track_end_offs(t).map_or([f32::NAN; 2], |d| d.map(|v| v.own_line_m() as f32));
                out.extend([t.0 as f32, e as f32, tr.way as f32, tr.off.own_line_m() as f32, tr.partner.map_or(-1.0, |p| p.0 as f32), d[0], d[1]]);
            }
        }
        out[0] = ((out.len() - 1) / 7) as f32;
        out
    }

    fn loose_track_ends_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let n = &self.w.net;
        let mut out = vec![];
        for e in ids {
            if !n.edge_ok(e) || !n.edge_recs[e as usize].recs().iter().any(|t| t.join.iter().any(|j| j.apart())) {
                continue;
            }
            for (i, t) in n.piece_tracks(e).enumerate() {
                let tr = n.track(t);
                for end in 0..2u32 {
                    let free = tr.loose[end as usize] || tr.linked[end as usize] && n.edge_recs[e as usize].slot_of(tr.key).map_or(true, |s| n.linked_ends(e << 1 | end, s as usize).is_empty());
                    if free {
                        out.extend([e, i as u32, end]);
                    }
                }
            }
        }
        out
    }

    fn own_way_pieces_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let n = &self.w.net;
        ids
            .filter(|&e| n.edge_ok(e) && n.piece_own_ways(e))
            .flat_map(|e| {
                let ways = n.slot_ways(e);
                [e, ways.len() as u32].into_iter().chain(ways.into_iter().map(u32::from)).collect::<Vec<_>>()
            })
            .collect()
    }

    fn own_way_sides_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let n = &self.w.net;
        ids.filter(|&e| n.edge_ok(e) && n.piece_own_ways(e))
            .filter_map(|e| n.edge_recs[e as usize].laid_side(n.right_hand).map(|right| [e, if right { 1 } else { 2 }]))
            .flatten()
            .collect()
    }

    fn set_way_tracks_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let n = &self.w.net;
        ids
            .filter(|&e| n.edge_ok(e) && n.edge_recs[e as usize].n() >= 2)
            .flat_map(|e| {
                n.edge_recs[e as usize]
                    .recs()
                    .iter()
                    .enumerate()
                    .filter(|&(_, r)| r.set)
                    .map(move |(s, _)| [e, s as u32])
                    .collect::<Vec<_>>()
            })
            .flatten()
            .collect()
    }

    fn platform_continues_from(&self, ids: impl Iterator<Item = u32>) -> Vec<i32> {
        let n = &self.w.net;
        let mut out = vec![];
        for e in ids {
            if !n.edge_ok(e) {
                continue;
            }
            use crate::track::net::Meets;
            let next = |end| match n.platform_continues_across(e, end) {
                Ok(peer) => peer as i32,
                Err(Meets::End | Meets::Station) => -1,
                Err(Meets::Joint) => -4,
                Err(Meets::Junction) => -2,
                Err(Meets::Family) => -3,
            };
            let (a, b) = (next(0), next(1));
            if a != -1 || b != -1 {
                out.extend([e as i32, a, b]);
            }
        }
        out
    }

    fn planned_joints_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let net = &self.w.net;
        let mut out = vec![];
        for e in ids.filter(|&e| net.edge_ok(e)) {
            for n in net.joints_on(e) {
                out.extend([e, n]);
            }
        }
        out
    }

    fn planned_tracks_from(&self, ids: impl Iterator<Item = u32>) -> Vec<u32> {
        let n = &self.w.net;
        let mut out = vec![];
        for e in ids.filter(|&e| n.edge_planned(e)) {
            let recs = n.edge_recs[e as usize].recs();
            for (k, t) in n.piece_tracks(e).enumerate() {
                let key = n.track(t).key;
                if let Some(s) = recs.iter().position(|r| r.key == key && r.planned) {
                    out.extend([e, k as u32, s as u32]);
                }
            }
        }
        out
    }
}

/// Curves of one piece that follow each other the same way round, as one turn: from `s0` to `s1` along it, m, its angle (rad, + to
/// the left) and its radius, m.
struct Turn {
    s0: f64,
    s1: f64,
    angle: f64,
    r: f64,
}

impl Turn {
    /// Whether it turns at the start and at the end of its piece, `len` m long.
    fn at_ends(&self, len: f64) -> [bool; 2] {
        [self.s0 < TURN_GAP_M, len - self.s1 < TURN_GAP_M]
    }
}

/// Curves this near each other, or a joint, are one turn, m: a slight one starts at the shortest lead-in.
const TURN_GAP_M: f64 = 1.0;

fn turns_of(pieces: &[geom::Piece]) -> Vec<Turn> {
    let mut turns: Vec<Turn> = vec![];
    let mut s0 = 0.0;
    for p in pieces {
        let (s1, angle) = (s0 + p.len, p.k * p.plen);
        match turns.last_mut().filter(|t| s0 - t.s1 < TURN_GAP_M && t.angle * angle > 0.0) {
            Some(t) => (t.s1, t.angle) = (s1, t.angle + angle),
            None if angle != 0.0 => turns.push(Turn { s0, s1, angle, r: p.len / angle.abs() }),
            None => (),
        }
        s0 = s1;
    }
    turns
}

/// The one tower of each joint both of whose pieces turn there (a dragged one): the piece it stands on, and how far along, half
/// the turn of the two together and its radius (`TrackApi::cable_towers`). It stands at the middle of the two, on the longer one.
fn turned_joints(n: &Network, cables: &[(u32, Vec<Turn>)]) -> std::collections::HashMap<u32, (u32, (f64, f64, f64))> {
    // Per node: the piece, +1 where it leaves the node along itself (-1 where it arrives), and its turn there.
    let mut at: std::collections::HashMap<u32, Vec<(u32, f64, &Turn)>> = Default::default();
    for &(e, ref ts) in cables {
        let i = e as usize;
        if let Some(t) = ts.first().filter(|t| t.at_ends(n.edge_len[i])[0]) {
            at.entry(n.edge_a[i]).or_default().push((e, 1.0, t));
        }
        if let Some(t) = ts.last().filter(|t| t.at_ends(n.edge_len[i])[1]) {
            at.entry(n.edge_b[i]).or_default().push((e, -1.0, t));
        }
    }
    let pairs = at.into_iter().filter(|(_, sides)| sides.len() == 2);
    pairs
        .map(|(node, mut sides)| {
            sides.sort_by(|x, y| y.2.angle.abs().total_cmp(&x.2.angle.abs()).then(x.0.cmp(&y.0)));
            let ((e, way, long), (_, other, short)) = (sides[0], sides[1]);
            let near = if way > 0.0 { long.s0 } else { long.s1 };
            // Read leaving the joint, the two angles of one bend through it are opposite; two of the same sign take from each other.
            let (l, s) = (long.angle.abs(), short.angle.abs());
            let half = if long.angle * way * short.angle * other < 0.0 { l + s } else { l - s } / 2.0;
            let tower = (near + way * (l - half) * long.r, half.copysign(long.angle), long.r);
            (node, (e, tower))
        })
        .collect()
}

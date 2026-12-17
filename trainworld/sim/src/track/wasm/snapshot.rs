//! What the last edit changed, and the network for the main thread's snapshot.

use crate::track::net::PathEntry;
use super::*;
use super::touched::Ahead;

/// Packed row strides for `edges_info`, `nodes_info`, and `lines_info` (`app/src/workers/infoRows.ts`).
pub(super) const EDGE_INFO_STRIDE: usize = 10;
pub(super) const NODE_INFO_STRIDE: usize = 10;
pub const LINE_INFO_STRIDE: usize = 25;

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
    /// however many calls ago), or all after a load, a reload or edge prices worked out again for
    /// water or terrain. The caller keeps the other lines' rows. T-4113: a noted line whose stamp (everything the
    /// rows read of it) is as at the last take is left out: a settle notes every line it scheduled, most unmoved.
    pub fn take_changed_lines(&mut self) -> Vec<u32> {
        let mut v = self.w.svc.take_changed();
        if self.w.net.take_repriced() && v.first() != Some(&u32::MAX) {
            v = vec![u32::MAX];
        }
        // (T-4299: the kept money first, whose model state the track limits are worked out for once; the state's first read,
        // so with every line's money compared)
        self.kept_with(true);
        let a = self.stamped_kept(v);
        self.stamped_rows = a.rows;
        self.keep_stamps(a.now);
        a.out
    }
    /// For the read that just took changed lines: [line, length, line_polylines_of(&[line])...] per listed line stamped then.
    pub fn take_stamped_rows(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.stamped_rows)
    }
    /// The edit's map patch compares its own fields against the page, so it needs no line stamps.
    pub fn peek_noted_lines(&self) -> Vec<u32> {
        if self.w.net.repriced() { vec![u32::MAX] } else { self.w.svc.peek_changed() }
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
        let mut most = self.kept.take_limits();
        self.stamped(a, &mut most, limit);
        self.kept.put_limits(most);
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
    /// Per live edge, 10 numbers: id, a, b, tracks, constructed (1/0), length m, cost US$M,
    /// lowest speed limit km/h, lowest and highest level.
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
        out.extend(leads.iter().flat_map(|l| [l.node as f32, l.piece as f32, l.end as f32, l.from, l.to, l.single as f32]));
        out
    }

    /// Count and tracks only. Single-lead links belong to the whole drawing.
    pub fn track_rows_of(&self, ids: &[u32]) -> Vec<f32> {
        self.track_rows_from(ids.iter().copied())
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
    /// The network moved a rail end off its line, so the page's tangent ghost cannot match this route.
    pub fn preview_off_line(&self) -> bool {
        self.preview_off_line
    }
    /// T-5171: shared rail-drawing geometry constants from `params.rs`: `[TRACK_PITCH_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M]`.
    pub fn draw_params() -> Vec<f64> {
        vec![TRACK_PITCH_M, EASE_M, TAPER_M, OFFSET_STEP_M, LEG_REACH_M]
    }
    pub fn node_name(&self, id: u32) -> String {
        if (id as usize) < self.w.net.node_count() { self.w.net.station_name(id).to_string() } else { String::new() }
    }
    /// Per live line, `LINE_INFO_STRIDE` numbers: id, colour (0xRRGGBB), ok, running, broken, tph high, medium,
    /// low, cars, path length m, round trip s x3, trains needed x3, delay s x3, dwell s,
    /// turnaround s, cars that fit, lap m, turning ends, total stop dwell s.
    pub fn lines_info(&self) -> Vec<f64> {
        let n = &self.w.net;
        let mut out = vec![];
        for l in 0..n.line_count() as u32 {
            if !n.line_ok(l) {
                continue;
            }
            let start = out.len();
            let i = l as usize;
            let svc = self.w.svc.lines.get(i);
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
                    out.extend([n.line_dwell[i] as f64, n.line_turn[i] as f64, s.cars as f64]);
                    out.extend([s.lap_m(), s.carries_on[..s.live_runs()].iter().filter(|&&on| !on).count() as f64]);
                    out.push(self.stop_seconds(i));
                }
                None => {
                    out.extend([0.0; 4]);
                    out.extend(self.line_trains_now(i).map(|t| t as f64));
                    out.extend([0.0; 3]);
                    out.extend([n.line_dwell[i] as f64, n.line_turn[i] as f64, 0.0, 0.0, 0.0, 0.0]);
                }
            }
            debug_assert_eq!(out.len() - start, LINE_INFO_STRIDE);
        }
        out
    }
    /// T-4194: settle rounds (service updates) this thread has run so far; the clock reads the
    /// difference around an edit to log how many it took.
    pub fn settle_rounds(&self) -> u32 {
        crate::track::world::SETTLE_UPDATES.with(|c| c.get())
    }
    pub fn line_name(&self, id: u32) -> String {
        self.w.net.line_name.get(id as usize).cloned().unwrap_or_default()
    }
    pub fn line_symbol(&self, id: u32) -> String {
        self.w.net.line_symbol.get(id as usize).cloned().unwrap_or_default()
    }
    pub fn line_legacy_ends(&self, id: u32) -> Vec<u32> {
        self.w.net.line_legacy_ends(id).to_vec()
    }

    pub fn load_retries(&self) -> Vec<u32> {
        self.mend.retries.iter().copied().collect()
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
        self.w.net.line_ok(id) && self.w.net.line_broken[id as usize]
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
        let wins = n.line_windows(id, n.line_stops(id), path);
        crate::track::net::app_groups(path)
            .into_iter()
            .flat_map(|r| {
                let len = n.edge_len.get(path_edge(path[r.start]) as usize).copied().unwrap_or(0.0).max(1e-9);
                let (a, b) = wins[r].iter().map(|w| w.unwrap_or((0.0, len))).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), w| (a.min(w.0), b.max(w.1)));
                [(a / len).clamp(0.0, 1.0), (b / len).clamp(0.0, 1.0)]
            })
            .collect()
    }
    /// T-3117: the path of the line's return run, last stop to first, where it is not its path run
    /// backward (round one-way track, T-3094); else empty. As `line_path`, the app's entries:
    /// "backward" is each piece the other way, on whatever track.
    pub fn line_back_path(&self, id: u32) -> Vec<u32> {
        // (T-3966: the app's entries backward, so a piece the path runs in two parts, as at a station placed on it, is one entry
        // both ways and the return is not sent as a way of its own)
        let backward = |fwd: &[PathEntry]| app_path(fwd).into_iter().rev().map(|p| p ^ 1).collect::<Vec<_>>();
        let n = &self.w.net;
        let rail = n.line_bus.get(id as usize).map_or(true, |b| b.is_none()) && n.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        if !n.line_ok(id) || !rail || n.line_runs_once(id) {
            return vec![];
        }
        let back = app_path(&n.back_path(id).unwrap_or_default());
        // T-3348: a return run to a one-track station beside may leave the path on two-way track too
        if back == backward(n.line_path(id)) { vec![] } else { back }
    }
    /// T-4038, T-6108: the pieces of two or more tracks running ways other than the running side's (`Tracks::own_ways`),
    /// drawn track by track, each as its edge id, its track count and each slot's way (`WAY_*`, slots from the left looking a to b).
    pub fn own_way_pieces(&self) -> Vec<u32> {
        self.own_way_pieces_from(0..self.w.net.edge_count() as u32)
    }

    pub fn own_way_pieces_of(&self, ids: &[u32]) -> Vec<u32> {
        self.own_way_pieces_from(ids.iter().copied())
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

    /// T-4085: the tracks still in the blueprint on constructed pieces (`TrackRec::planned`), as threes: edge, the
    /// track's index among its piece's tracks (`track_rows`' order), its slot (from the left looking a to b).
    pub fn planned_tracks(&self) -> Vec<u32> {
        self.planned_tracks_from(0..self.w.net.edge_count() as u32)
    }

    pub fn planned_tracks_of(&self, ids: &[u32]) -> Vec<u32> {
        self.planned_tracks_from(ids.iter().copied())
    }
    /// T-4034: per entry of `line_path`, the track it runs on as its index among its piece's tracks (`track_rows`'
    /// order); empty where no piece on it is drawn track by track (`Network::drawn_by_track`: a train there keeps to its
    /// side of its piece).
    pub fn line_path_tracks(&self, id: u32) -> Vec<u8> {
        if !self.w.net.line_ok(id) {
            return vec![];
        }
        entry_tracks(&self.w.net, self.w.net.line_path(id))
    }
    /// T-4034: per entry of the return run's path, last stop to first (`line_back_path` where that is not empty,
    /// else the run path backward), its track as `line_path_tracks` gives it.
    /// Empty where `line_back_path` has no return of its own to give (a line run one way round, a bus or a ferry).
    pub fn line_back_tracks(&self, id: u32) -> Vec<u8> {
        let n = &self.w.net;
        let rail = n.line_bus.get(id as usize).map_or(true, |b| b.is_none()) && n.line_ferry.get(id as usize).map_or(true, |f| f.is_none());
        let Some(l) = self.svc_line(id).filter(|l| rail && n.line_ok(id) && !l.one_way && !n.line_runs_once(id)) else { return vec![] };
        entry_tracks(n, &l.runs[1].piece_path(n))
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
        match self.w.svc.lines.get(i).filter(|s| s.ok) {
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
        let svc = self.w.svc.lines.get(i).filter(|s| s.ok);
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

/// T-4034: `line_path_tracks` for a path of entries (`net::entry`), one per `app_path` entry.
fn entry_tracks(n: &Network, path: &[PathEntry]) -> Vec<u8> {
    if !path.iter().any(|&p| n.drawn_by_track(path_edge(p))) {
        return vec![];
    }
    let key = crate::track::net::path_key;
    crate::track::net::app_groups(path).into_iter().map(|r| path[r.start]).map(|p| n.piece_tracks(path_edge(p)).position(|t| n.track(t).key == key(p)).unwrap_or(0) as u8).collect()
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
    fn at_node(a: &TrackApi, n: u32) -> [f64; 5] {
        [1.0, n as f64, a.w.net.node_x[n as usize], a.w.net.node_y[n as usize], 0.0]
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

    /// Single track from a double's loose end, joined to its north track, then not joined: joined, it runs on the north
    /// track's line (2 m north of the node, its base offset, T-4727) with a lead to the south track; not joined, the double's
    /// tracks meet it.
    #[test]
    fn t3955_single_from_a_loose_end() {
        for right_hand in [true, false] {
            for joined in [true, false] {
                let mut a = api(right_hand);
                assert_eq!(a.add_route(&ends(free(0.0, 0.0), free(6000.0, 0.0)), &[], 2, false), 0);
                let n = node_near(&a, 6000.0, 0.0);
                if joined {
                    a.set_route_join(&[6000.0, 2.0, f64::NAN, f64::NAN]);
                }
                assert_eq!(a.add_route(&ends(at_node(&a, n), free(7500.0, 0.0)), &[], 1, false), 0, "{}", a.issues());
                // a station at its far end, so it runs both ways (a terminus branch)
                let far = node_near(&a, 7500.0, 0.0);
                assert_eq!(a.add_station(1, far, 7500.0, 0.0, 200, "S".into()), 0, "{}", a.issues());
                let s = single(&a);
                let r = rows(&a, s)[0];
                let k = end_at(&a, s, n);
                // north is left looking east; the single runs from the node east (a) or toward it (b)
                let north = if k == 0 { 1.0 } else { -1.0 };
                let d = (0..a.w.net.edge_count() as u32).find(|&e| a.w.net.edge_ok(e) && a.w.net.edge_tracks[e as usize] == 2).unwrap();
                let dk = end_at(&a, d, n);
                let at_d: Vec<f32> = rows(&a, d).iter().map(|r| if dk == 0 { r.1 } else { r.2 }).collect();
                let v = a.track_rows();
                let leads = v[1 + 7 * v[0] as usize..].to_vec();
                if joined {
                    assert_eq!(r.0, 2.0 * north, "the single runs on the north track's line");
                    assert_eq!(if k == 0 { r.1 } else { r.2 }, 2.0 * north, "the single meets the north track");
                    assert_eq!(if k == 0 { r.2 } else { r.1 }, r.0, "and is on its line at its far end");
                    assert!(at_d.iter().all(|&v| v.abs() == 2.0), "the double's tracks stay apart: {at_d:?}");
                    // T-5121: no automatic single-lead crossover when drawing single off double
                    assert!(leads.is_empty(), "no auto-crossover lead: {leads:?}");
                } else {
                    // T-5474 (R3): the double stays; the single meets its nearer track
                    assert_eq!((if k == 0 { r.1 } else { r.2 }).abs(), 2.0, "the single meets a track of the double");
                    assert!(at_d.iter().all(|&v| v.abs() == 2.0), "the double's tracks stay apart: {at_d:?}");
                    // T-6098 (R9): Join::Auto connects the single to both tracks of the double, so the far track gets one lead
                    assert_eq!(leads.len(), 6, "one lead to the double's far track: {leads:?}");
                    assert_eq!((leads[0] as u32, leads[1] as u32, leads[2] as usize, leads[5] as u32), (n, d, dk, s));
                    assert_eq!(leads[3].abs(), 2.0);
                    assert_eq!(leads[4], -leads[3]);
                }
            }
        }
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
                let r = rows(a, s)[0];
                if k == 0 { r.1 } else { r.2 }
            };
            let laid = at_j(&a);
            assert_eq!(laid.abs(), 2.0, "drawn on a track of the main");
            for way in [1u8, 2] {
                assert_eq!(a.set_edge_oneway(s, way), 0, "{}", a.issues());
                assert_eq!(at_j(&a), laid,"right_hand {right_hand} way {way}: the leg stays where it was laid");
            }
        }
    }

    /// T-5113: TS stride, price and delete-margin constants stay in sync with Rust's WASM encoders and `params.rs`.
    #[test]
    fn t5113_ts_wasm_stride_and_price_parity() {
        let parse_const = |src: &str, name: &str| -> f64 {
            let needle = format!("export const {name} = ");
            let rest = src.split_once(&needle).unwrap_or_else(|| panic!("missing `{needle}`")).1;
            rest.split(';').next().unwrap().trim().parse::<f64>().unwrap_or_else(|e| panic!("bad `{name}`: {e}"))
        };
        let parse_cols = |src: &str, obj: &str| -> Vec<(String, usize)> {
            let needle = format!("export const {obj} = {{");
            let body = src.split_once(&needle).unwrap_or_else(|| panic!("missing `{needle}`")).1
                .split_once('}').unwrap_or_else(|| panic!("unclosed `{obj}`")).0;
            body.lines()
                .map(|l| l.split("//").next().unwrap())
                .flat_map(|l| l.split(','))
                .filter_map(|entry| {
                    let (k, v) = entry.split_once(':')?;
                    let key = k.trim();
                    (!key.is_empty()).then(|| (key.to_string(), v.trim().parse::<usize>().unwrap_or_else(|e| panic!("bad `{obj}.{key}`: {e}"))))
                })
                .collect()
        };
        let parse_col = |src: &str, obj: &str, key: &str| -> usize {
            parse_cols(src, obj).into_iter().find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or_else(|| panic!("missing `{key}` in `{obj}`"))
        };

        let info_rows = include_str!("../../../../app/src/workers/infoRows.ts");
        assert_eq!(parse_const(info_rows, "EDGE_INFO_STRIDE") as usize, EDGE_INFO_STRIDE);
        assert_eq!(parse_const(info_rows, "NODE_INFO_STRIDE") as usize, NODE_INFO_STRIDE);
        assert_eq!(parse_const(info_rows, "LINE_INFO_STRIDE") as usize, LINE_INFO_STRIDE);
        assert_eq!(parse_const(info_rows, "STATION_PICK_HEADER") as usize, super::stations::STATION_PICK_HEADER);
        assert_eq!(parse_const(info_rows, "STATION_PICK_STRIDE") as usize, super::stations::STATION_PICK_STRIDE);
        assert_eq!(parse_const(info_rows, "HELD_STRIDE") as usize, super::service::HELD_STRIDE);
        assert_eq!(parse_col(info_rows, "HELD_COL", "limitS"), super::service::HELD_LIMIT, "update HELD_COL in app/src/workers/infoRows.ts");
        assert_eq!(parse_col(info_rows, "HELD_COL", "cap"), super::service::HELD_CAP, "update HELD_COL in app/src/workers/infoRows.ts");
        let check_cover = |obj: &str, stride: usize, triples: &[&str]| {
            let cols = parse_cols(info_rows, obj);
            let mut seen = vec![0usize; stride];
            for (k, idx) in &cols {
                let span = if triples.contains(&k.as_str()) { 3 } else { 1 };
                assert!(idx + span <= stride, "{obj}.{k} ({idx}..{}) exceeds stride {stride}; update {obj} in app/src/workers/infoRows.ts", idx + span);
                for s in *idx..*idx + span {
                    seen[s] += 1;
                }
            }
            assert!(seen.iter().all(|&c| c == 1), "{obj} columns do not cover 0..{stride} once ({seen:?}); update {obj} in app/src/workers/infoRows.ts");
        };
        check_cover("EDGE_COL", EDGE_INFO_STRIDE, &[]);
        check_cover("NODE_COL", NODE_INFO_STRIDE, &[]);
        check_cover("LINE_COL", LINE_INFO_STRIDE, &["tph", "roundTrip", "trains", "delay"]);

        let track_price = include_str!("../../../../app/src/ui/trackPrice.ts");
        assert_eq!(parse_const(track_price, "BASE_M_PER_KM"), crate::track::params::BASE_COST_PER_KM);
        assert_eq!(parse_const(track_price, "SINGLE_TRACK_COST"), crate::track::params::SINGLE_TRACK_COST);
        let track_share = include_str!("../../../../app/src/game/trackShare.ts");
        assert_eq!(parse_const(track_share, "TRACK_SHARE_PER"), crate::track::params::TRACK_SHARE_PER);
        assert_eq!(parse_const(track_price, "STATION_FIXED_M"), crate::track::params::STATION_FIXED_200);
        assert_eq!(parse_const(track_price, "SINGLE_STATION_COST"), crate::track::params::SINGLE_TRACK_STATION);
        assert_eq!(parse_const(track_price, "HSR_TRACK_COST"), crate::track::params::HSR_COST);
        assert_eq!(parse_const(track_price, "WATER_COST"), crate::track::params::WATER_COST);

        let tool_delete = include_str!("../../../../app/src/map/toolDelete.ts");
        assert_eq!(parse_const(tool_delete, "STATION_TRIM_MARGIN_M"), super::links::STATION_TRIM_MARGIN_M);
        assert_eq!(parse_const(tool_delete, "STATION_TRIM_JOIN_M"), 7.0);

        // Runtime row-length & column-value parity check on a diagonal underground network with distinct field values.
        let mut a = api(true);
        assert_eq!(a.add_route(&ends([0.0, 0.0, 1000.0, 2000.0, -1.0], [0.0, 0.0, 4000.0, 5000.0, -1.0]), &[], 2, false), 0);
        let (n0, n1) = (node_near(&a, 1000.0, 2000.0), node_near(&a, 4000.0, 5000.0));
        assert_eq!(a.add_station(1, n0, 1000.0, 2000.0, 200, "A".into()), 0);
        assert_eq!(a.add_station(1, n1, 4000.0, 5000.0, 200, "B".into()), 0);
        let edge_near = |a: &TrackApi, x: f64, y: f64| -> u32 {
            (0..a.w.net.edge_count() as u32)
                .filter(|&e| a.w.net.edge_ok(e))
                .min_by(|&p, &q| a.w.net.project(p, x, y).1.total_cmp(&a.w.net.project(q, x, y).1))
                .unwrap()
        };
        for (x, y, nm) in [(1600.0, 2600.0, "M1"), (2200.0, 3200.0, "M2"), (2800.0, 3800.0, "M3"), (3400.0, 4400.0, "M4")] {
            let me = edge_near(&a, x, y);
            assert_eq!(a.add_station(4, me, x, y, 200, nm.into()), 0);
        }
        let (nm1, nm2, nm3, nm4) = (
            node_near(&a, 1600.0, 2600.0),
            node_near(&a, 2200.0, 3200.0),
            node_near(&a, 2800.0, 3800.0),
            node_near(&a, 3400.0, 4400.0),
        );
        // Construct M1-M2 so M2 has ports=2, builtPorts=1, built=0, level=-1, id>=3; keep M3-M4 unbuilt with id>=3, a/b>=4 for EDGE_COL.
        let e_built = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && ((a.w.net.edge_a[e as usize] == nm1 && a.w.net.edge_b[e as usize] == nm2) || (a.w.net.edge_a[e as usize] == nm2 && a.w.net.edge_b[e as usize] == nm1)))
            .unwrap();
        assert_eq!(a.construct(&[e_built], &[]), 0);
        let e = (0..a.w.net.edge_count() as u32)
            .find(|&e| a.w.net.edge_ok(e) && ((a.w.net.edge_a[e as usize] == nm3 && a.w.net.edge_b[e as usize] == nm4) || (a.w.net.edge_a[e as usize] == nm4 && a.w.net.edge_b[e as usize] == nm3)))
            .unwrap();
        let _ = (a.new_line_id(), a.new_line_id());
        let l = a.new_line_id();
        assert_eq!(a.set_line_with_trains(l, &[n0, nm2, n1], 4, 2, 2, 30.0, 300.0, 6, 0x1f77b4, "L1".into()), 0);
        assert!(a.edges_info().len() >= EDGE_INFO_STRIDE && a.edges_info().len() % EDGE_INFO_STRIDE == 0);
        assert!(a.nodes_info().len() >= 2 * NODE_INFO_STRIDE && a.nodes_info().len() % NODE_INFO_STRIDE == 0);
        assert_eq!(a.lines_info().len(), LINE_INFO_STRIDE);
        assert_eq!(a.line_held(l).len(), ROWS * super::service::HELD_STRIDE);
        assert_eq!(a.line_row_held(l).len() % super::service::HELD_STRIDE, 0);
        let (px, py) = (
            0.5 * (a.w.net.node_x[a.w.net.edge_a[e as usize] as usize] + a.w.net.node_x[a.w.net.edge_b[e as usize] as usize]),
            0.5 * (a.w.net.node_y[a.w.net.edge_a[e as usize] as usize] + a.w.net.node_y[a.w.net.edge_b[e as usize] as usize]),
        );
        let pick = a.station_pick(e, px, py, 200, super::stations::TEMPLATE_SIDE, 2, px, py);
        assert_eq!(pick.len(), super::stations::STATION_PICK_HEADER + 2 * super::stations::STATION_PICK_STRIDE);

        // Verify each named column in EDGE_COL, NODE_COL, LINE_COL reads the matching field from the live packed rows,
        // asserting pairwise distinct expected values so a column swap fails loudly.
        let check_distinct = |table: &str, pairs: &[(&str, f64)]| {
            for i in 0..pairs.len() {
                for j in (i + 1)..pairs.len() {
                    assert_ne!(pairs[i].1, pairs[j].1, "{table} fixture values for `{}` and `{}` coincide ({}); adjust fixture so swaps fail", pairs[i].0, pairs[j].0, pairs[i].1);
                }
            }
        };
        let n = &a.w.net;
        let ei = a.edges_info();
        let erow = ei.chunks_exact(EDGE_INFO_STRIDE).find(|r| r[0] == e as f64).unwrap();
        let ei_idx = e as usize;
        let edge_pairs = [
            ("id", e as f64),
            ("a", n.edge_a[ei_idx] as f64),
            ("b", n.edge_b[ei_idx] as f64),
            ("tracks", n.edge_tracks[ei_idx] as f64),
            ("built", n.edge_built[ei_idx] as u8 as f64),
            ("length", n.edge_len[ei_idx]),
            ("cost", n.edge_cost[ei_idx]),
        ];
        check_distinct("EDGE_COL", &edge_pairs);
        for (key, expected) in edge_pairs {
            assert_eq!(erow[parse_col(info_rows, "EDGE_COL", key)], expected, "EDGE_COL.{key} mismatch; update EDGE_COL in app/src/workers/infoRows.ts");
        }
        let ni = a.nodes_info();
        let nrow = ni.chunks_exact(NODE_INFO_STRIDE).find(|r| r[0] == nm2 as f64).unwrap();
        let ni_idx = nm2 as usize;
        let node_pairs = [
            ("id", nm2 as f64),
            ("x", n.node_x[ni_idx]),
            ("y", n.node_y[ni_idx]),
            ("level", n.node_level[ni_idx].levels()),
            ("ports", n.node_ports[ni_idx].n as f64),
            ("builtPorts", n.built_ports(nm2) as f64),
            ("platform", n.platform_len(nm2) as f64),
            ("built", n.station_built(nm2) as u8 as f64),
            ("heading", n.node_heading[ni_idx]),
        ];
        check_distinct("NODE_COL", &node_pairs);
        for (key, expected) in node_pairs {
            assert_eq!(nrow[parse_col(info_rows, "NODE_COL", key)], expected, "NODE_COL.{key} mismatch; update NODE_COL in app/src/workers/infoRows.ts");
        }
        // Unbuilt line: ok=1, running=0, broken=0 -> separates ok from running/broken and every non-boolean column.
        let li = a.lines_info();
        let lrow = li.chunks_exact(LINE_INFO_STRIDE).find(|r| r[0] == l as f64).unwrap();
        let li_idx = l as usize;
        let svc = a.w.svc.lines.get(li_idx);
        let line_pairs = [
            ("id", l as f64),
            ("colour", n.line_colour[li_idx] as f64),
            ("ok", svc.map_or(false, |s| s.ok) as u8 as f64),
            ("running", svc.map_or(false, |s| s.running) as u8 as f64),
            ("cars", n.line_cars[li_idx] as f64),
            ("dwell", n.line_dwell[li_idx] as f64),
            ("turn", n.line_turn[li_idx] as f64),
        ];
        check_distinct("LINE_COL", &line_pairs);
        for (key, expected) in line_pairs {
            assert_eq!(lrow[parse_col(info_rows, "LINE_COL", key)], expected, "LINE_COL.{key} mismatch; update LINE_COL in app/src/workers/infoRows.ts");
        }
        // Constructed line: ok=1, running=1, broken=0 -> separates running from broken.
        assert_eq!(a.construct_all(), 0);
        let li2 = a.lines_info();
        let lrow2 = li2.chunks_exact(LINE_INFO_STRIDE).find(|r| r[0] == l as f64).unwrap();
        let svc2 = a.w.svc.lines.get(li_idx);
        let running2 = svc2.map_or(false, |s| s.running) as u8 as f64;
        let broken2 = a.w.net.line_broken[li_idx] as u8 as f64;
        assert_ne!(running2, broken2, "LINE_COL fixture values for `running` and `broken` coincide after construct_all");
        assert_eq!(lrow2[parse_col(info_rows, "LINE_COL", "running")], running2, "LINE_COL.running mismatch; update LINE_COL in app/src/workers/infoRows.ts");
        assert_eq!(lrow2[parse_col(info_rows, "LINE_COL", "broken")], broken2, "LINE_COL.broken mismatch; update LINE_COL in app/src/workers/infoRows.ts");
    }
}

impl TrackApi {
    /// `edges_info`'s 10 numbers for edge `e`, if it is live.
    fn edge_info_into(&self, e: u32, out: &mut Vec<f64>) {
        let n = &self.w.net;
        if (e as usize) >= n.edge_count() || !n.edge_ok(e) {
            return;
        }
        let i = e as usize;
        // the track's own: the player's limit on it (T-3405) is not a curve
        let vmin = n.edge_limits(e, n.v_kind_cap(e)).iter().map(|l| l.v).fold(n.v_kind_cap(e), f64::min);
        let zs = n.edge_vert(e).iter().map(|v| v[1]);
        let (lo, hi) = zs.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), z| (a.min(z), b.max(z)));
        let row: [f64; EDGE_INFO_STRIDE] = [e as f64, n.edge_a[i] as f64, n.edge_b[i] as f64, n.edge_tracks[i] as f64, n.edge_built[i] as u8 as f64, n.edge_len[i], n.edge_cost[i], vmin * 3.6, crate::track::cost::level_of(lo).levels(), crate::track::cost::level_of(hi).levels()];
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

/// T-4239: what `add_pack_streets` runs once a zone's street speeds are in, over every bus line, for
/// bin/edit_bench to time a load's street speeds natively (native builds only, not in the WASM interface).
#[cfg(not(target_arch = "wasm32"))]
impl TrackApi {
    pub fn rework_all_buses(&mut self) -> i32 {
        self.w.rework_buses(None) as i32
    }

    /// T-4239: per line and level a settle keeps off its fleet (`settle_kept`, weekdays), its trains
    /// short of the fleet's rate (negative: over it) and its running trains, for bin/edit_bench.
    pub fn settle_kept_offsets(&self) -> Vec<(u32, usize, f64, f64)> {
        let (n, s) = (&self.w.net, &self.w.svc);
        n.settle_kept.iter().filter(|e| (e.0 as usize) < n.line_count() && (e.0 as usize) < s.lines.len()).map(|e| {
            let (l, lev) = (e.0 as usize, e.1);
            let trip = s.lines[l].round_trip[lev];
            let runs = n.running_trains(l, lev, trip);
            (e.0, lev, runs - n.line_tph[l][lev] as f64 * trip / 3600.0, runs)
        }).collect()
    }
}

impl TrackApi {
    fn track_rows_from(&self, ids: impl Iterator<Item = u32>) -> Vec<f32> {
        let n = &self.w.net;
        let mut out = vec![0.0];
        for e in ids.filter(|&e| n.edge_ok(e)) {
            for t in n.piece_tracks(e) {
                let tr = n.track(t);
                let d = n.track_end_offs(t).map(|v| v as f32);
                out.extend([t.0 as f32, e as f32, tr.way as f32, tr.off, tr.partner.map_or(-1.0, |p| p.0 as f32), d[0], d[1]]);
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
                Err(Meets::End | Meets::Station | Meets::Joint) => -1,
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

//! Joining networks read from files into one (docs/architecture.md "Real networks"): each stays as its own file has it,
//! with an offset on every id. Nothing is matched, merged, moved or worked out.

use super::*;
use crate::track::bus::keep::{KeepLink, KeptStop};
use crate::track::moves::Move;
use crate::track::save::SavedVia;
use crate::track::vias::TrackSpot;

/// How far each kind of id moves.
#[derive(Clone, Copy)]
pub(in crate::track) struct Offsets {
    nodes: u32,
    edges: u32,
    lines: u32,
    stations: u32,
    platforms: u32,
    keeps: u32,
    names: u32,
    ends: u32,
    bundles: u32,
    groups: u32,
}

/// An id counted from 0, `u32::MAX` for none.
fn up(id: &mut u32, by: u32) {
    if *id != u32::MAX {
        *id += by;
    }
}

/// An id or rank counted from 1, 0 for none.
fn up_from_1(id: &mut u32, by: u32) {
    if *id != 0 {
        *id += by;
    }
}

impl Offsets {
    pub(in crate::track) fn node(&self, n: &mut u32) {
        up(n, self.nodes);
    }
    fn edge(&self, e: &mut u32) {
        up(e, self.edges);
    }
    fn line(&self, l: &mut u32) {
        up(l, self.lines);
    }
    pub(in crate::track) fn end(&self, end: &mut u32) {
        up_from_1(end, self.ends);
    }
    /// `edge << 1 | end`
    fn port(&self, code: &mut u32) {
        up(code, self.edges << 1);
    }
    fn path(&self, path: &mut [PathEntry]) {
        for p in path {
            let mut e = path_edge(*p);
            self.edge(&mut e);
            *p = with_piece(*p, e);
        }
    }
    #[deny(unused_variables)]
    pub(in crate::track) fn spot(&self, spot: &mut TrackSpot) {
        let TrackSpot { piece, key: _, s: _ } = spot;
        self.edge(piece);
    }
    #[deny(unused_variables)]
    pub(in crate::track) fn stop(&self, stop: &mut RunStop) {
        let RunStop { stop_s: _, node, side: _, place: _, pin: _, lit: _, one: _, serves } = stop;
        self.node(node);
        self.node(serves);
    }
    #[deny(unused_variables)]
    fn station(&self, s: &mut Station) {
        let Station { nodes, name: _, named: _, built: _, off: _, upgrades: _, berth: _, day: _, fare: _, own: _, road: _, spread, legacy: _ } = s;
        nodes.iter_mut().for_each(|n| self.node(n));
        for push in spread {
            let Push { piece, key: _, s: _, d: _, l: _, v: _ } = push;
            self.edge(piece);
        }
    }
    #[deny(unused_variables)]
    fn platform(&self, p: &mut Platform) {
        let Platform { node, len: _, place } = p;
        self.node(node);
        match place {
            PlatformPlace::Track(PlatformAt::On { piece, key: _, along: _, face: _ }) => self.edge(piece),
            PlatformPlace::Axis(_) => {}
        }
    }
    #[deny(unused_variables)]
    fn bus(&self, r: &mut BusRoute) {
        for at in r.stations_mut() {
            match at {
                HandAt::Station(n) => self.node(n),
                HandAt::Near | HandAt::Exact => {}
            }
        }
        for HandStop { mark, p: _, at: _, way: _ } in r.placed_mut() {
            up_from_1(mark, self.names);
        }
        let BusRoute {
            marks, points: _, kinds: _, built: _, spacing: _, hand: _, hand_kept: _, ends: _, first_off: _, brt: _, brt_bp: _,
            only: _, size: _,
        } = r;
        marks.iter_mut().for_each(|m| up_from_1(m, self.names));
    }
    #[deny(unused_variables)]
    fn keep(&self, k: &mut KeptStop) {
        let KeptStop { x: _, y: _, name: _, links } = k;
        for link in links {
            match link {
                KeepLink::Station(n) => self.node(n),
                KeepLink::Keep(id) => up(id, self.keeps),
            }
        }
    }
    #[deny(unused_variables)]
    fn saved_stops(&self, s: &mut SavedStops) {
        let SavedStops { ones, picks, plats, back } = s;
        ones.iter_mut().for_each(|x| self.node(&mut x.0));
        for (stop, stand_in) in picks {
            self.node(stop);
            self.node(stand_in);
        }
        plats.iter_mut().for_each(|x| self.node(&mut x.0));
        back.iter_mut().flatten().for_each(|n| self.node(n));
    }
    #[deny(unused_variables)]
    fn saved_via(&self, v: &mut SavedVia) {
        let SavedVia { run: _, row: _, rows: _, stops, spot } = v;
        self.node(&mut stops.0);
        self.node(&mut stops.1);
        self.spot(spot);
    }
    #[deny(unused_variables)]
    fn moved(&self, m: &Move) -> Move {
        let Move { run: _, at: _, secs: _, kind: _, row: _, mut other_line, other_at: _ } = *m;
        self.line(&mut other_line);
        Move { other_line, ..*m }
    }
}

/// `theirs` after `mine`, which is first filled to `count` with `none`, what a reader takes for a missing entry.
fn extend_short<T: Clone>(mine: &mut Vec<T>, theirs: Vec<T>, count: usize, none: T) {
    if !theirs.is_empty() {
        mine.resize(count, none);
        mine.extend(theirs);
    }
}

/// The items of `theirs` after those of `mine`, and where its runs lie now.
fn extend_pool<T>(mine: &mut Pool<T>, theirs: Pool<T>, spans: &mut [Span]) {
    let Pool { data, garbage } = theirs;
    let by = mine.data.len() as u32;
    spans.iter_mut().for_each(|s| s.off += by);
    mine.data.extend(data);
    mine.garbage += garbage;
}

impl Network {
    /// Add network `other` to this one, both as read from files of one save level. Gives the id of its first line. A
    /// network that can't stand beside this one is refused, and this one is left as it was.
    pub fn append(&mut self, mut other: Network) -> Result<u32, String> {
        if self.frame_kind != other.frame_kind {
            return Err(format!("its frame is {:?}, not {:?}", other.frame_kind, self.frame_kind));
        }
        // (Mercator places count from one point the world over; the old frames' from the origin)
        if self.frame_kind != FrameKind::Merc && (self.origin_lon, self.origin_lat) != (other.origin_lon, other.origin_lat) {
            return Err("its places count from another origin".into());
        }
        if self.old_flags() != other.old_flags() {
            return Err("its save is of another age".into());
        }
        other.run_on_side(self.right_hand);
        other.own_periods(self.rows_default, self.hours_default);
        let slots = if other.slot_list.1 > self.slot_list.1 { other.period_slot } else { self.period_slot };
        self.work_slots(slots);
        other.work_slots(slots);
        if self.rest_solved != other.rest_solved {
            if self.rest_solved { other.rest_as_weekdays() } else { self.rest_as_weekdays() }
        }
        let first = self.line_count() as u32;
        self.extend(other);
        Ok(first)
    }

    /// What a load still has to bring up to date, by the save's level.
    fn old_flags(&self) -> ([bool; 15], EndsState) {
        let flags = [
            self.cycle_lenient, self.unmarked_crossovers, self.unmarked_branches, self.end_k_old, self.axes_old, self.faces_old,
            self.balloons_old, self.single_balloons_old, self.legacy_old, self.legacy_04, self.station_ways_old, self.conns_old,
            self.ends_old, self.one_way_marks_old, self.links_old,
        ];
        (flags, self.ends_state)
    }

    /// Set the network to running side `right_hand`, its tracks running as they do.
    fn run_on_side(&mut self, right_hand: bool) {
        let was = std::mem::replace(&mut self.right_hand, right_hand);
        if was == right_hand {
            return;
        }
        for e in 0..self.edge_count() {
            let tracks = &mut self.edge_recs[e];
            if !self.edge_alive[e] || tracks.n() < 2 {
                continue;
            }
            let ways = tracks.ways(was);
            for (rec, way) in tracks.recs_mut().iter_mut().zip(ways) {
                rec.way = way;
            }
            tracks.repair(right_hand);
        }
    }

    /// The game's rows and hours become `rows` and `hours`; a line that followed others keeps those as its own.
    fn own_periods(&mut self, rows: u8, hours: Cuts) {
        let hours_differ = self.hours_default != hours;
        if hours_differ || self.rows_default != rows {
            for l in 0..self.line_count() {
                let (follows, own) = (self.line_rows[l] == 0, self.hours(l));
                if follows {
                    self.line_rows[l] = self.rows_default;
                }
                // (hours a line has beside no rows of its own are not read)
                if follows || hours_differ {
                    self.line_x[l].hours = own;
                }
            }
        }
        (self.rows_default, self.hours_default) = (rows, hours);
    }

    fn work_slots(&mut self, period_slot: [usize; 5]) {
        let old = std::mem::replace(&mut self.period_slot, period_slot);
        if old != period_slot {
            self.slot_list = slot_list(period_slot);
            self.seed_slots(old);
            self.refresh_mix();
        }
    }

    fn rest_as_weekdays(&mut self) {
        self.line_tph_rest = self.line_tph.clone();
        self.settle_kept_rest = self.settle_kept.clone();
        self.line_phase_rest = self.line_phase.clone();
        self.line_split_rest = self.line_split.clone();
        self.rest_solved = true;
    }

    /// `append` once both have one side, one set of slots and weekends worked out alike. Every field of `Network` and of
    /// what it stores is named, so a new one says here how it joins.
    #[deny(unused_variables)]
    fn extend(&mut self, other: Network) {
        let Network {
            // the game stands where the first network does
            origin_lon: _, origin_lat: _, frame_kind: _, frame: _, right_hand: _, today: _, auto_crossovers: _,
            #[cfg(test)]
            auto_turnbacks: _,
            mut node_alive, mut node_x, mut node_y, mut node_level, mut node_flying, mut stations, mut station_free, mut node_station,
            mut platforms, mut platform_free, mut node_platforms, mut node_ports, dedges, mut node_heading, mut node_free,
            mut edge_alive, mut edge_a, mut edge_b, mut edge_tracks, mut edge_built, mut edge_day, mut edge_off, mut edge_pis, mut edge_laid_ramps,
            mut edge_kind, mut edge_sep, mut edge_recs, mut edge_limit, mut edge_ramp, mut edge_shift, mut edge_bundle, bundle_members,
            next_bundle, bundles_known, mut loaded_crossovers, placed_turnbacks, mut edge_free, pis, laid_ramps,

            mut line_alive, mut line_day, mut line_exact, mut line_circuit, mut line_xo_drops, mut line_xo_taken, mut line_ones, mut line_beside, mut line_plats,
            load_table, mut line_only, mut line_back, mut line_one_way, mut line_kind, mut line_limit, mut line_fare_dist, mut line_weekend, line_lost,
            mut line_tph_rest, mut settle_kept_rest, mut line_name, mut line_symbol, next_line_number, mut line_colour, mut line_stops,
            mut line_path, mut line_tph, mut line_trains, mut line_auto, rates_settled, rates_from_save, mut settle_kept, mut line_cars,
            mut line_pick, mut line_bus, mut stop_names, mut line_ferry, mut line_group, mut line_group_name, mut line_group_look,
            mut line_group_outer, mut line_rank, mut node_rank, line_phase, line_split, line_phase_rest, line_split_rest, held_rest_old,
            line_offset, line_offset_rest, line_hold_rest, mut line_moves, line_autospace, line_daily, phases_placed, line_end_k,
            mut line_rows, mut line_x, line_mix, mut line_broken, mut stops, mut paths, mut links, mut apart, mut node_conns, next_end,
            mut buildings, mut keeps, mut keep_free, spreads_known, mut old_side_joins, move_plan,
            #[cfg(test)]
            slots_pinned,
            #[cfg(test)]
            odd_stands,

            // alike in both by now (`append`)
            rest_solved: _, rows_default: _, hours_default: _, period_slot: _, slot_list: _, cycle_lenient: _, unmarked_crossovers: _,
            unmarked_branches: _, end_k_old: _, ends_state: _, axes_old: _, faces_old: _, balloons_old: _, single_balloons_old: _,
            legacy_old: _, legacy_04: _, station_ways_old: _, conns_old: _, ends_old: _, one_way_marks_old: _, links_old: _,

            // worked out by the load, or asked of the running game
            dg: _, stubs: _, stub_parts: _, track_changes: _, edge_infer: _, edge_len: _, edge_pieces: _, edge_vert: _, edge_water: _,
            edge_terrain: _, edge_roads: _, edge_cost: _, edge_time: _, ordinary_time: _, pieces: _, verts: _, water: _, terrain_spans: _, road_spans: _,
            placing_rest: _, mix_moved: _, keep_epoch: _, crossings: _, grid: _, edge_lines_off: _, edge_lines: _, water_mask: _,
            terrain: _, roads: _, streets: _, time_zones: _, touch: _, names_changed: _, names_all: _, repriced: _, priced: _,
            node_wet: _, mask_epoch: _, wet_cache: _, brt_lanes: _, busways: _, busways_planned: _, spread_index: _, held: _, hover: _,
            axes_turned: _,
        } = other;
        let (nodes, edges, lines) = (self.node_count(), self.edge_count(), self.line_count());
        let highest = |ids: &[u32]| ids.iter().copied().max().unwrap_or(0);
        let by = Offsets {
            nodes: nodes as u32,
            edges: edges as u32,
            lines: lines as u32,
            stations: self.stations.len() as u32,
            platforms: self.platforms.len() as u32,
            keeps: self.keeps.len() as u32,
            names: self.stop_names.len() as u32,
            ends: self.next_end - 1,
            bundles: self.next_bundle - 1,
            groups: highest(&self.line_group).max(self.line_group_outer.iter().flatten().map(|o| o.group).max().unwrap_or(0)),
        };

        self.node_alive.append(&mut node_alive);
        self.node_x.append(&mut node_x);
        self.node_y.append(&mut node_y);
        self.node_level.append(&mut node_level);
        self.node_flying.append(&mut node_flying);
        self.node_heading.append(&mut node_heading);
        node_free.iter_mut().for_each(|n| by.node(n));
        self.node_free.append(&mut node_free);
        for p in &mut node_ports {
            let Ports { n, end, side: _, rank: _ } = p;
            end[..*n as usize].iter_mut().for_each(|c| by.port(c));
        }
        self.node_ports.append(&mut node_ports);
        for (a, b) in node_conns.iter_mut().flatten() {
            by.end(a);
            by.end(b);
        }
        extend_short(&mut self.node_conns, node_conns, nodes, vec![]);
        let ranked = highest(&self.node_rank);
        node_rank.iter_mut().for_each(|r| up_from_1(r, ranked));
        extend_short(&mut self.node_rank, node_rank, nodes, 0);
        for pair in links.iter_mut().chain(&mut apart) {
            pair.iter_mut().for_each(|n| by.node(n));
        }
        self.links.append(&mut links);
        self.apart.append(&mut apart);

        stations.iter_mut().flatten().for_each(|s| by.station(s));
        self.stations.append(&mut stations);
        station_free.iter_mut().chain(&mut node_station).for_each(|s| up(s, by.stations));
        self.station_free.append(&mut station_free);
        self.node_station.append(&mut node_station);
        platforms.iter_mut().flatten().for_each(|p| by.platform(p));
        self.platforms.append(&mut platforms);
        platform_free.iter_mut().chain(node_platforms.iter_mut().flatten()).for_each(|p| up(p, by.platforms));
        self.platform_free.append(&mut platform_free);
        self.node_platforms.append(&mut node_platforms);
        self.buildings.append(&mut buildings);
        keeps.iter_mut().flatten().for_each(|k| by.keep(k));
        self.keeps.append(&mut keeps);
        keep_free.iter_mut().for_each(|k| up(k, by.keeps));
        self.keep_free.append(&mut keep_free);
        self.stop_names.append(&mut stop_names);

        self.edge_alive.append(&mut edge_alive);
        edge_a.iter_mut().chain(&mut edge_b).for_each(|n| by.node(n));
        self.edge_a.append(&mut edge_a);
        self.edge_b.append(&mut edge_b);
        self.edge_tracks.append(&mut edge_tracks);
        self.edge_built.append(&mut edge_built);
        self.edge_day.append(&mut edge_day);
        self.edge_off.append(&mut edge_off);
        self.edge_kind.append(&mut edge_kind);
        self.edge_sep.append(&mut edge_sep);
        edge_recs.iter_mut().for_each(|t| t.shift_ids(&by));
        self.edge_recs.append(&mut edge_recs);
        self.edge_limit.append(&mut edge_limit);
        self.edge_ramp.append(&mut edge_ramp);
        self.edge_shift.append(&mut edge_shift);
        extend_pool(&mut self.pis, pis, &mut edge_pis);
        self.edge_pis.append(&mut edge_pis);
        extend_pool(&mut self.laid_ramps, laid_ramps, &mut edge_laid_ramps);
        self.edge_laid_ramps.append(&mut edge_laid_ramps);
        for Bundle { id, slot: _ } in &mut edge_bundle {
            up_from_1(id, by.bundles);
        }
        self.edge_bundle.append(&mut edge_bundle);
        self.bundle_members.extend(bundle_members.into_iter().map(|(mut id, mut members)| {
            up_from_1(&mut id, by.bundles);
            members.iter_mut().for_each(|e| by.edge(e));
            (id, members)
        }));
        self.dedges.bp_hosts.extend(dedges.bp_hosts.into_iter().map(|(mut n, mut e)| {
            by.node(&mut n);
            by.edge(&mut e);
            (n, e)
        }));
        for list in [&mut edge_free, &mut loaded_crossovers] {
            list.iter_mut().for_each(|e| by.edge(e));
        }
        self.edge_free.append(&mut edge_free);
        self.loaded_crossovers.append(&mut loaded_crossovers);
        self.placed_turnbacks.extend(placed_turnbacks.into_iter().map(|(mut xo, mut end)| {
            by.edge(&mut xo);
            by.end(&mut end);
            (xo, end)
        }));
        old_side_joins.iter_mut().for_each(|x| by.port(&mut x.0));
        self.old_side_joins.append(&mut old_side_joins);
        self.edges_not_worked_out();

        self.line_alive.append(&mut line_alive);
        self.line_day.append(&mut line_day);
        self.line_exact.append(&mut line_exact);
        line_circuit.iter_mut().for_each(|c| c.shift_ids(&by));
        self.line_circuit.append(&mut line_circuit);
        self.line_xo_drops.append(&mut line_xo_drops);
        line_xo_taken.iter_mut().flatten().for_each(|end| by.end(end));
        self.line_xo_taken.append(&mut line_xo_taken);
        line_ones.iter_mut().chain(&mut line_only).flatten().for_each(|x| by.node(&mut x.0));
        self.line_ones.append(&mut line_ones);
        self.line_only.append(&mut line_only);
        self.line_beside.append(&mut line_beside);
        line_plats.iter_mut().flatten().for_each(|x| by.node(&mut x.0));
        self.line_plats.append(&mut line_plats);
        for RoutedBack { path } in line_back.iter_mut().flatten() {
            by.path(path);
        }
        self.line_back.append(&mut line_back);
        self.line_one_way.append(&mut line_one_way);
        self.line_kind.append(&mut line_kind);
        self.line_limit.append(&mut line_limit);
        self.line_fare_dist.append(&mut line_fare_dist);
        self.line_weekend.append(&mut line_weekend);
        self.line_lost.extend(line_lost.into_iter().map(|(l, lost)| (l + by.lines, lost)));
        self.line_name.append(&mut line_name);
        self.line_symbol.append(&mut line_symbol);
        self.line_colour.append(&mut line_colour);
        stops.data.iter_mut().for_each(|n| by.node(n));
        extend_pool(&mut self.stops, stops, &mut line_stops);
        self.line_stops.append(&mut line_stops);
        by.path(&mut paths.data);
        extend_pool(&mut self.paths, paths, &mut line_path);
        self.line_path.append(&mut line_path);
        self.line_tph.append(&mut line_tph);
        self.line_tph_rest.append(&mut line_tph_rest);
        self.line_trains.append(&mut line_trains);
        self.line_auto.append(&mut line_auto);
        self.line_cars.append(&mut line_cars);
        self.line_pick.append(&mut line_pick);
        line_bus.iter_mut().flatten().for_each(|r| by.bus(r));
        self.line_bus.append(&mut line_bus);
        self.line_ferry.append(&mut line_ferry);
        self.line_rows.append(&mut line_rows);
        self.line_x.append(&mut line_x);
        self.line_broken.append(&mut line_broken);
        extend_short(&mut self.line_mix, line_mix, lines, None);
        for kept in settle_kept.iter_mut().chain(&mut settle_kept_rest) {
            by.line(&mut kept.0);
        }
        self.settle_kept.append(&mut settle_kept);
        self.settle_kept_rest.append(&mut settle_kept_rest);
        self.held_rest_old.extend(held_rest_old.into_iter().map(|l| l + by.lines));

        line_group.iter_mut().for_each(|g| up_from_1(g, by.groups));
        self.line_group.append(&mut line_group);
        self.line_group_name.append(&mut line_group_name);
        self.line_group_look.append(&mut line_group_look);
        for OuterGroup { group, name: _, look: _ } in line_group_outer.iter_mut().flatten() {
            up_from_1(group, by.groups);
        }
        self.line_group_outer.append(&mut line_group_outer);
        let ranked = highest(&self.line_rank);
        line_rank.iter_mut().for_each(|r| up_from_1(r, ranked));
        extend_short(&mut self.line_rank, line_rank, lines, 0);

        // a line without weekend departures of its own leaves as on weekdays
        let own: Vec<_> = (0..lines).map(|l| self.schedule().phases_of(l)).collect();
        for (mine, theirs, k) in [(&mut self.line_phase_rest, line_phase_rest, 2), (&mut self.line_split_rest, line_split_rest, 3)] {
            if !theirs.is_empty() {
                *mine = own.iter().map(|p| p[k]).chain(theirs).collect();
            }
        }
        extend_short(&mut self.line_phase, line_phase, lines, [0.0; SLOTS]);
        extend_short(&mut self.line_split, line_split, lines, [0.5; SLOTS]);
        extend_short(&mut self.line_offset, line_offset, lines, [None; SLOTS]);
        extend_short(&mut self.line_offset_rest, line_offset_rest, lines, [None; SLOTS]);
        extend_short(&mut self.line_hold_rest, line_hold_rest, lines, [0.0; SLOTS]);
        for moves in line_moves.iter_mut().filter(|m| !m.is_empty()) {
            *moves = moves.iter().map(|m| by.moved(m)).collect();
        }
        extend_short(&mut self.line_moves, line_moves, lines, Default::default());
        extend_short(&mut self.line_autospace, line_autospace, lines, false);
        extend_short(&mut self.line_daily, line_daily, lines, None);
        extend_short(&mut self.line_end_k, line_end_k, lines, [None; SLOTS]);

        let LoadTable { lines: mut saved, vias, stations: slots, marks } = load_table;
        saved.iter_mut().for_each(|s| by.saved_stops(s));
        extend_short(&mut self.load_table.lines, saved, lines, SavedStops::default());
        self.load_table.vias.extend(vias.into_iter().map(|(l, mut vias)| {
            vias.iter_mut().for_each(|v| by.saved_via(v));
            (l + by.lines, vias)
        }));
        self.load_table.stations.extend(slots.into_iter().map(|(n, slots)| (n + by.nodes, slots)));
        self.load_table.marks.extend(marks.into_iter().map(|(n, mut marks)| {
            for (PlatformAt::On { piece, .. }, _) in &mut marks { by.edge(piece); }
            (n + by.nodes, marks)
        }));

        let MovePlan { nodes: moved_nodes, edges: moved_edges, anchors, off } = move_plan;
        self.move_plan.nodes.extend(moved_nodes.into_iter().map(|(n, to)| (n + by.nodes, to)));
        self.move_plan.edges.extend(moved_edges.into_iter().map(|(e, shape)| (e + by.edges, shape)));
        self.move_plan.anchors.extend(anchors.into_iter().map(|(n, s)| (n + by.nodes, s)));
        // (`MoveGroup::root`: a node's when even, a piece's when odd)
        self.move_plan.off.extend(off.into_iter().map(|root| root + ((if root & 1 == 0 { by.nodes } else { by.edges }) << 1)));

        self.next_line_number += next_line_number - 1;
        self.next_bundle += next_bundle - 1;
        self.next_end += next_end - 1;
        // (a file without phases has them all 0)
        self.phases_placed |= phases_placed;
        self.rates_settled &= rates_settled;
        self.rates_from_save &= rates_from_save;
        self.bundles_known &= bundles_known;
        self.spreads_known &= spreads_known;
        #[cfg(test)]
        {
            self.slots_pinned |= slots_pinned;
            self.odd_stands.extend(odd_stands.into_iter().map(|(l, s)| (l + by.lines, s)));
        }
    }

    /// The figures a load works out, at the length of the edges.
    fn edges_not_worked_out(&mut self) {
        let n = self.edge_count();
        self.edge_infer.resize(n, 0);
        for list in [&mut self.edge_len, &mut self.edge_cost, &mut self.edge_time] {
            list.resize(n, 0.0);
        }
        for spans in [&mut self.edge_pieces, &mut self.edge_vert, &mut self.edge_water, &mut self.edge_terrain, &mut self.edge_roads] {
            spans.resize(n, Span::default());
        }
        let last = *self.edge_lines_off.last().unwrap();
        self.edge_lines_off.resize(n + 1, last);
    }

    /// A network as empty as a new one, with this one's flags, side and origin, and as many of everything that has an id,
    /// all of them dead: what this one is appended to in the check that every stored id moves (`real_join.rs`).
    #[cfg(any(test, not(target_arch = "wasm32")))]
    pub(crate) fn blank_like(&self) -> Network {
        let mut n = Network::new_in(self.frame_kind, self.origin_lon, self.origin_lat, self.right_hand);
        (0..self.node_count()).for_each(|_| n.grow_nodes());
        (0..self.edge_count()).for_each(|_| n.grow_edges());
        (0..self.line_count()).for_each(|_| n.grow_lines());
        n.stations = vec![None; self.stations.len()];
        n.platforms = vec![None; self.platforms.len()];
        n.keeps = vec![None; self.keeps.len()];
        n.buildings = vec![None; self.buildings.len()];
        n.stop_names = vec![String::new(); self.stop_names.len()];
        (n.rows_default, n.hours_default) = (self.rows_default, self.hours_default);
        (n.period_slot, n.slot_list) = (self.period_slot, self.slot_list);
        (n.rates_settled, n.rates_from_save, n.rest_solved) = (self.rates_settled, self.rates_from_save, self.rest_solved);
        (n.bundles_known, n.spreads_known) = (self.bundles_known, self.spreads_known);
        (n.cycle_lenient, n.unmarked_crossovers, n.unmarked_branches) = (self.cycle_lenient, self.unmarked_crossovers, self.unmarked_branches);
        (n.end_k_old, n.axes_old, n.faces_old) = (self.end_k_old, self.axes_old, self.faces_old);
        (n.balloons_old, n.single_balloons_old) = (self.balloons_old, self.single_balloons_old);
        (n.legacy_old, n.legacy_04, n.station_ways_old) = (self.legacy_old, self.legacy_04, self.station_ways_old);
        (n.conns_old, n.ends_old, n.links_old) = (self.conns_old, self.ends_old, self.links_old);
        (n.one_way_marks_old, n.ends_state) = (self.one_way_marks_old, self.ends_state);
        n
    }
}

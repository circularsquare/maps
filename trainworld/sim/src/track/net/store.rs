//! Storage: the node, edge and line arrays, ids, bus and ferry reads, edge accessors.

use super::*;

impl Network {
    /// Fit an alignment in this network's frame (ground lengths in the Mercator frame, geom.rs).
    pub fn fit(&self, v: &[Pi]) -> geom::Fit {
        geom::fit_in(v, self.frame.scaled())
    }

    /// T-3027: how edge `e`'s ramps are laid (`EdgeData::ramp`).
    pub fn edge_ramps(&self, e: u32) -> geom::Ramps {
        geom::Ramps::of(self.edge_ramp[e as usize], self.edge_kind[e as usize])
    }

    /// The shape through `v`, with no heights (`geom::fit_shape`).
    pub fn fit_shape<V: geom::Vertex>(&self, v: &[V]) -> geom::Fit {
        geom::fit_shape(v, self.frame.scaled(), R_CAP)
    }

    /// The shape and heights of a laid line.
    pub fn fit_line(&self, l: &Line) -> geom::Fit {
        let mut f = self.fit_shape(&l.v);
        f.vert = heights::vert(l.from, &l.ramps, f.len);
        f
    }

    /// Edge `e` as it lies.
    pub fn edge_line(&self, e: u32) -> Line {
        let i = e as usize;
        Line { v: self.edge_vertices(e), from: self.node_level[self.edge_a[i] as usize], ramps: self.laid_ramps(e).to_vec() }
    }

    /// Edge `e`'s ramps, from its a end.
    pub fn laid_ramps(&self, e: u32) -> &[LaidRamp] {
        self.laid_ramps.get(self.edge_laid_ramps[e as usize])
    }

    /// The ramps a drawing gets when it is laid as track with ramps `r` (`heights::decide`).
    pub fn decide(&self, v: &[Pi], r: geom::Ramps) -> Vec<LaidRamp> {
        if v.windows(2).all(|w| w[0].level == w[1].level) {
            return vec![];
        }
        heights::decide(v, &geom::with_ramps(r, || self.fit(v)))
    }

    /// `decide` for a drawing's corners between nodes `a` and `b`.
    pub fn drawn_ramps(&self, [a, b]: [u32; 2], pis: &[Pi], r: geom::Ramps) -> Vec<LaidRamp> {
        let end = |n: u32| Pi::new(self.node_x[n as usize], self.node_y[n as usize], 0.0, self.node_level[n as usize]);
        self.decide(&std::iter::once(end(a)).chain(pis.iter().copied()).chain([end(b)]).collect::<Vec<_>>(), r)
    }

    /// T-3027: edge `e`'s speed limits from its a end, capped at `cap` (`geom::limits`).
    pub fn edge_limits(&self, e: u32, cap: f64) -> Vec<geom::Limit> {
        geom::limits(self.edge_pieces(e), self.edge_vert(e), self.edge_ramp[e as usize] == 0, cap)
    }

    /// True if a node may be placed here: anywhere in the unscaled frames; in the Mercator frame
    /// within 85 degrees of the equator and not across the antimeridian (docs/world.md).
    pub fn inside_world(&self, x: f64, y: f64) -> bool {
        !self.frame.scaled() || super::frame::merc_inside(x, y)
    }

    /// An empty network in the given frame kind.
    pub fn new_in(kind: FrameKind, origin_lon: f64, origin_lat: f64, right_hand: bool) -> Network {
        let mut n = Network::new(origin_lon, origin_lat, right_hand);
        n.set_frame(kind);
        n
    }

    /// Re-bind this network's coordinate frame (`save::convert_frame`, after re-projecting positions).
    pub(crate) fn set_frame(&mut self, kind: FrameKind) {
        self.frame_kind = kind;
        self.frame = Frame::new(kind, self.origin_lon, self.origin_lat);
    }

    /// An empty network in the Mercator world frame.
    pub fn new(origin_lon: f64, origin_lat: f64, right_hand: bool) -> Network {
        Network {
            origin_lon,
            origin_lat,
            frame_kind: FrameKind::Merc,
            frame: Frame::new(FrameKind::Merc, origin_lon, origin_lat),
            right_hand,
            node_alive: vec![],
            node_x: vec![],
            node_y: vec![],
            node_level: vec![],
            node_flying: vec![],
            stations: vec![],
            station_free: vec![],
            node_station: vec![],
            platforms: vec![],
            platform_free: vec![],
            node_platforms: vec![],
            node_ports: vec![],
            dg: Default::default(),
            dedges: Default::default(),
            stubs: Default::default(),
            stub_parts: Default::default(),
            node_heading: vec![],
            node_free: vec![],
            edge_alive: vec![],
            edge_a: vec![],
            edge_b: vec![],
            edge_tracks: vec![],
            edge_built: vec![],
            edge_day: vec![],
            edge_off: vec![],
            edge_pis: vec![],
            edge_laid_ramps: vec![],
            edge_kind: vec![],
            edge_sep: vec![],
            edge_recs: vec![],
            edge_limit: vec![],
            edge_ramp: vec![],
            edge_shift: vec![],
            track_changes: None,
            edge_bundle: vec![],
            bundle_members: Default::default(),
            next_bundle: 1,
            bundles_known: true,
            loaded_crossovers: vec![],
            placed_turnbacks: Default::default(),
            auto_crossovers: true,
            #[cfg(test)]
            auto_turnbacks: true,
            cycle_lenient: false,
            unmarked_crossovers: false,
            unmarked_branches: false,
            edge_infer: vec![],
            edge_len: vec![],
            edge_pieces: vec![],
            edge_vert: vec![],
            edge_water: vec![],
            edge_terrain: vec![],
            edge_roads: vec![],
            edge_cost: vec![],
            edge_time: vec![],
            ordinary_time: Default::default(),
            edge_free: vec![],
            pis: Pool::default(),
            laid_ramps: Pool::default(),
            pieces: Pool::default(),
            verts: Pool::default(),
            water: Pool::default(),
            terrain_spans: Pool::default(),
            road_spans: Pool::default(),
            line_alive: vec![],
            line_day: vec![],
            line_exact: vec![],
            line_circuit: vec![],
            line_xo_drops: vec![],
            line_xo_taken: vec![],
            line_ones: vec![],
            line_beside: vec![],
            line_plats: vec![],
            load_table: LoadTable::default(),
            line_only: vec![],
            line_back: vec![],
            line_one_way: vec![],
            line_kind: vec![],
            line_limit: vec![],
            line_fare_dist: vec![],
            line_weekend: vec![],
            line_lost: Default::default(),
            line_tph_rest: vec![],
            rest_solved: false,
            settle_kept_rest: vec![],
            line_name: vec![],
            line_symbol: vec![],
            next_line_number: 1,
            today: DAY_UNKNOWN,
            line_colour: vec![],
            line_stops: vec![],
            line_path: vec![],
            line_tph: vec![],
            line_trains: vec![],
            line_auto: vec![],
            rates_settled: false,
            rates_from_save: false,
            settle_kept: vec![],
            line_cars: vec![],
            line_pick: vec![],
            line_bus: vec![],
            stop_names: vec![],
            line_ferry: vec![],
            line_group: vec![],
            line_group_name: vec![],
            line_group_look: vec![],
            line_group_outer: vec![],
            line_rank: vec![],
            node_rank: vec![],
            line_phase: vec![],
            line_split: vec![],
            line_phase_rest: vec![],
            line_split_rest: vec![],
            held_rest_old: Default::default(),
            line_offset: vec![],
            line_offset_rest: vec![],
            line_hold_rest: vec![],
            line_moves: vec![],
            line_autospace: vec![],
            line_daily: vec![],
            placing_rest: false,
            phases_placed: false,
            line_end_k: vec![],
            end_k_old: false,
            period_slot: PERIOD_SLOT_3,
            slot_list: slot_list(PERIOD_SLOT_3),
            rows_default: ROWS_MIN as u8,
            line_rows: vec![],
            line_x: vec![],
            hours_default: CUTS_DEFAULT,
            line_mix: vec![],
            mix_moved: vec![],
            #[cfg(test)]
            slots_pinned: false,
            #[cfg(test)]
            odd_stands: Default::default(),
            line_broken: vec![],
            stops: Pool::default(),
            paths: Pool::default(),
            links: vec![],
            apart: vec![],
            node_conns: vec![],
            next_end: 1,
            buildings: vec![],
            keeps: vec![],
            keep_free: vec![],
            keep_epoch: 0,
            crossings: vec![],
            grid: Grid::default(),
            edge_lines_off: vec![0],
            edge_lines: vec![],
            water_mask: Box::new(NoWater),
            terrain: Terrain::default(),
            roads: Roads::default(),
            streets: Default::default(),
            time_zones: Default::default(),
            touch: Touch::default(),
            names_changed: vec![],
            names_all: true,
            repriced: false,
            priced: vec![],
            node_wet: Default::default(),
            mask_epoch: 0,
            wet_cache: true,
            brt_lanes: Default::default(),
            busways: Default::default(),
            busways_planned: Default::default(),
            spread_index: Default::default(),
            held: Default::default(),
            hover: Default::default(),
            spreads_known: true,
            ends_state: EndsState::PushFree,
            axes_old: false,
            balloons_old: false,
            single_balloons_old: false,
            legacy_old: false,
            legacy_04: false,
            station_ways_old: false,
            axes_turned: [0; 2],
            faces_old: false,
            conns_old: false,
            ends_old: false,
            one_way_marks_old: false,
            links_old: false,
            old_side_joins: vec![],
            move_plan: MovePlan::default(),
        }
    }

    pub fn live_busways(&self) -> impl Iterator<Item = (u32, bool)> + '_ {
        let planned = self.busways_planned.get();
        (0..self.edge_count()).filter_map(move |e| {
            (self.edge_alive[e] && self.edge_kind[e].is_busway()).then(|| (e as u32, self.edge_built[e] || planned && !self.edge_off[e]))
        })
    }
    /// T-3378: whether the blueprint holds a busway Construct would build.
    pub fn busway_planned(&self) -> bool {
        (0..self.edge_count()).any(|e| self.edge_alive[e] && !self.edge_built[e] && !self.edge_off[e] && self.edge_kind[e].is_busway())
    }
    /// T-3378: `f` worked out as if every busway in the blueprint were constructed: Construct takes the BRT lanes they
    /// run along off the lanes it charges for, so the quote must too.
    pub fn with_busways_planned<T>(&self, f: impl FnOnce() -> T) -> T {
        self.busways_planned.set(true);
        let out = f();
        self.busways_planned.set(false);
        out
    }
    /// Blueprint pricing can change which busways count as built without editing any edge.
    pub fn busway_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for (e, built) in self.live_busways() {
            (e, built).hash(&mut h);
            let len = self.edge_len[e as usize];
            len.to_bits().hash(&mut h);
            let pcs = self.edge_pieces(e);
            for s in [0.0, 0.5 * len, len] {
                let (x, y, _) = super::geom::pos_at(pcs, s);
                (x.to_bits(), y.to_bits()).hash(&mut h);
            }
        }
        h.finish()
    }
    pub fn busways(&self) -> std::sync::Arc<super::bus::busway::Busways> {
        self.busways_for_key(self.busway_key())
    }

    pub(crate) fn busways_for_key(&self, key: u64) -> std::sync::Arc<super::bus::busway::Busways> {
        if let Some((k, b)) = self.busways.borrow().as_ref() {
            if *k == key {
                return b.clone();
            }
        }
        let b = std::sync::Arc::new(super::bus::busway::Busways::build(self));
        *self.busways.borrow_mut() = Some((key, b.clone()));
        b
    }

    /// Whether the node lies on water (`water_mask.is_water` at it), asked of the mask once while the
    /// node and the mask stay as they are: stations are priced on every edit and every state.
    pub fn node_is_wet(&self, n: usize) -> bool {
        let (x, y) = (self.node_x[n], self.node_y[n]);
        if !self.wet_cache {
            return self.water_mask.is_water(x, y);
        }
        let mut kept = self.node_wet.borrow_mut();
        if kept.len() <= n {
            kept.resize(n + 1, (f64::NAN, f64::NAN, u32::MAX, false));
        }
        let k = &mut kept[n];
        if k.2 == self.mask_epoch && k.0 == x && k.1 == y {
            return k.3;
        }
        let wet = self.water_mask.is_water(x, y);
        *k = (x, y, self.mask_epoch, wet);
        wet
    }

    pub fn take_repriced(&mut self) -> bool {
        std::mem::take(&mut self.repriced)
    }

    pub fn repriced(&self) -> bool {
        self.repriced
    }

    /// T-4299: the edges whose price moved outside an edit since the last call (a road tile's crossings, water,
    /// terrain), ascending: the only edge numbers that move with no edit's `Dirty` naming them.
    pub fn take_priced(&mut self) -> Vec<u32> {
        let mut v = std::mem::take(&mut self.priced);
        v.sort_unstable();
        v.dedup();
        v
    }

    /// T-4299: counts the water masks installed (a node's water, under its station's and junction's price).
    pub fn mask_epoch(&self) -> u32 {
        self.mask_epoch
    }

    /// The nodes whose station name was set (or cleared) since the last call, ascending; `[u32::MAX]`
    /// when every name is new to the caller (a network not asked before).
    pub fn take_name_changes(&mut self) -> Vec<u32> {
        let mut v = std::mem::take(&mut self.names_changed);
        if std::mem::replace(&mut self.names_all, false) {
            return vec![u32::MAX];
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    // ---------------------------------------------------------------- ids

    pub fn node_count(&self) -> usize {
        self.node_alive.len()
    }
    pub fn edge_count(&self) -> usize {
        self.edge_alive.len()
    }
    pub fn line_count(&self) -> usize {
        self.line_alive.len()
    }
    pub fn node_ok(&self, n: u32) -> bool {
        self.node_alive.get(n as usize).copied().unwrap_or(false)
    }
    pub fn edge_ok(&self, e: u32) -> bool {
        self.edge_alive.get(e as usize).copied().unwrap_or(false)
    }
    pub fn line_ok(&self, l: u32) -> bool {
        self.line_alive.get(l as usize).copied().unwrap_or(false)
    }
    /// A live node with a station on it.
    pub fn is_station(&self, n: u32) -> bool {
        self.node_ok(n) && self.platform_len(n) > 0
    }
    /// The player's links (T-197) whose two ends are both stations now.
    pub fn links_live(&self) -> impl Iterator<Item = [u32; 2]> + '_ {
        self.links.iter().copied().filter(|&[a, b]| self.is_station(a) && self.is_station(b))
    }
    /// Link two stations into one complex (T-197). False if either is not a station or they are
    /// the same; linking a linked pair again changes nothing.
    pub fn link(&mut self, a: u32, b: u32) -> bool {
        if a == b || !self.is_station(a) || !self.is_station(b) {
            return false;
        }
        let p = [a.min(b), a.max(b)];
        if !self.links.contains(&p) {
            self.links.push(p);
        }
        true
    }
    /// Remove the link between two stations, if there is one. True if there was.
    pub fn unlink(&mut self, a: u32, b: u32) -> bool {
        let p = [a.min(b), a.max(b)];
        let n = self.links.len();
        self.links.retain(|&q| q != p);
        self.links.len() != n
    }
    /// T-4048: the separated pairs (`apart`) whose two ends are both stations now.
    pub fn apart_live(&self) -> impl Iterator<Item = [u32; 2]> + '_ {
        self.apart.iter().copied().filter(|&[a, b]| self.is_station(a) && self.is_station(b))
    }
    /// T-4048: whether the distance rule is kept from joining stations `a` and `b`.
    pub fn is_apart(&self, a: u32, b: u32) -> bool {
        !self.apart.is_empty() && self.apart.contains(&[a.min(b), a.max(b)])
    }
    /// T-4048: set whether `pair` is a link (`apart` false) or a separated pair (true); what it was.
    pub fn set_pair(&mut self, apart: bool, pair: [u32; 2], on: bool) -> bool {
        let p = [pair[0].min(pair[1]), pair[0].max(pair[1])];
        let list = if apart { &mut self.apart } else { &mut self.links };
        let was = list.contains(&p);
        if on && !was && p[0] != p[1] {
            list.push(p);
        } else if !on && was {
            list.retain(|&q| q != p);
        }
        was
    }
    /// T-4048: the links and separated pairs naming station `n`, taken off (a station removed takes
    /// them with it inside its edit, so its undo brings them back and a node id used again starts clean).
    pub fn take_pairs(&mut self, n: u32) -> (Vec<[u32; 2]>, Vec<[u32; 2]>) {
        let named = |p: &[u32; 2]| p[0] == n || p[1] == n;
        let links: Vec<[u32; 2]> = self.links.iter().copied().filter(named).collect();
        let apart: Vec<[u32; 2]> = self.apart.iter().copied().filter(named).collect();
        if !links.is_empty() { self.links.retain(|p| !named(p)); }
        if !apart.is_empty() { self.apart.retain(|p| !named(p)); }
        (links, apart)
    }

    /// A free node id for a new node (claimed when the op adding it is applied). The lowest free one, so the ids a
    /// preview freed past the end come back in the order a model opened from a save appends them (T-4457:
    /// T-4457: a panic recovery makes the journalled edits again by id, `TrackApi::save_keeps_ids`).
    pub fn alloc_node(&mut self) -> u32 {
        lowest_free(&mut self.node_free).unwrap_or_else(|| {
            self.grow_nodes();
            self.node_alive.len() as u32 - 1
        })
    }
    pub fn alloc_edge(&mut self) -> u32 {
        lowest_free(&mut self.edge_free).unwrap_or_else(|| {
            self.grow_edges();
            self.edge_alive.len() as u32 - 1
        })
    }

    pub(crate) fn spare_edge_ids(&self) -> impl Iterator<Item = u32> {
        spare_ids(&self.edge_free, self.edge_count())
    }

    pub(crate) fn spare_node_ids(&self) -> impl Iterator<Item = u32> {
        spare_ids(&self.node_free, self.node_count())
    }

    /// T-7578: a new line's id, never one a line had before in this network, since the app holds riders, money and
    /// settings by it. Only an undo or redo gives a line its own id back (`claim_line`); a save numbers lines densely.
    pub fn alloc_line(&mut self) -> u32 {
        self.grow_lines();
        self.line_alive.len() as u32 - 1
    }

    /// Give back ids handed out by `alloc_*` that no op claimed (a refused or trial edit).
    pub fn release_node(&mut self, id: u32) {
        if !self.node_ok(id) && (id as usize) < self.node_count() && !self.node_free.contains(&id) {
            self.node_free.push(id);
        }
    }
    pub fn release_edge(&mut self, id: u32) {
        if !self.edge_ok(id) && (id as usize) < self.edge_count() && !self.edge_free.contains(&id) {
            self.edge_free.push(id);
        }
    }

    pub(super) fn grow_nodes(&mut self) {
        self.node_alive.push(false);
        self.node_x.push(0.0);
        self.node_y.push(0.0);
        self.node_level.push(Lv::GROUND);
        self.node_flying.push(false);
        self.node_station.push(NO_STATION);
        self.node_platforms.push(Vec::new());
        self.node_ports.push(Ports::default());
        self.node_heading.push(0.0);
    }
    pub(super) fn grow_edges(&mut self) {
        self.edge_alive.push(false);
        self.edge_a.push(0);
        self.edge_b.push(0);
        self.edge_tracks.push(2);
        self.edge_built.push(false);
        self.edge_day.push(0);
        self.edge_off.push(false);
        self.edge_pis.push(Span::default());
        self.edge_laid_ramps.push(Span::default());
        self.edge_kind.push(TrackKind::Regular);
        self.edge_sep.push(false);
        self.edge_recs.push(Tracks::new(2));
        self.edge_limit.push(0);
        self.edge_ramp.push(0);
        self.edge_shift.push([EndShift::NONE; 2]);
        self.edge_bundle.push(Bundle::NONE);
        self.edge_infer.push(0);
        self.edge_len.push(0.0);
        self.edge_pieces.push(Span::default());
        self.edge_vert.push(Span::default());
        self.edge_water.push(Span::default());
        self.edge_terrain.push(Span::default());
        self.edge_roads.push(Span::default());
        self.edge_cost.push(0.0);
        self.edge_time.push(0.0);
        self.edge_lines_off.push(*self.edge_lines_off.last().unwrap());
    }
    pub(super) fn grow_lines(&mut self) {
        self.line_alive.push(false);
        self.line_name.push(String::new());
        self.line_symbol.push(String::new());
        self.line_colour.push(0);
        self.line_stops.push(Span::default());
        self.line_path.push(Span::default());
        self.line_tph.push([0.0; SLOTS]);
        self.line_tph_rest.push([0.0; SLOTS]);
        self.line_trains.push(None);
        self.line_auto.push(None);
        self.line_cars.push(0);
        self.line_pick.push(TrainType::Train);
        self.line_bus.push(None);
        self.line_ferry.push(None);
        self.line_group.push(0);
        self.line_group_name.push(String::new());
        self.line_group_look.push(GroupLook::default());
        self.line_group_outer.push(vec![]);
        self.line_broken.push(false);
        self.line_day.push(0);
        self.line_exact.push(false);
        self.line_circuit.push(Default::default());
        self.line_xo_drops.push(vec![]);
        self.line_xo_taken.push(vec![]);
        self.line_ones.push(vec![]);
        self.line_beside.push(false);
        self.line_plats.push(vec![]);
        self.line_only.push(vec![]);
        self.line_back.push(None);
        self.line_one_way.push(false);
        self.line_kind.push(LoopKind::None);
        self.line_limit.push(0);
        self.line_fare_dist.push(false);
        self.line_weekend.push(Weekend::default());
        self.line_rows.push(0);
        self.line_x.push(Extra::default());
    }
    pub(super) fn claim_node(&mut self, id: u32) {
        while self.node_alive.len() <= id as usize {
            self.grow_nodes();
            let n = self.node_alive.len() as u32 - 1;
            if n != id {
                self.node_free.push(n);
            }
        }
        self.node_free.retain(|&x| x != id);
    }
    pub(super) fn claim_edge(&mut self, id: u32) {
        while self.edge_alive.len() <= id as usize {
            self.grow_edges();
            let n = self.edge_alive.len() as u32 - 1;
            if n != id {
                self.edge_free.push(n);
            }
        }
        self.edge_free.retain(|&x| x != id);
    }
    pub(super) fn claim_line(&mut self, id: u32) {
        while self.line_alive.len() <= id as usize {
            self.grow_lines();
        }
    }

    // ---------------------------------------------------------------- reading inputs

    pub fn node_data(&self, n: u32) -> Option<NodeData> {
        self.node_ok(n).then(|| {
            let i = n as usize;
            NodeData { x: self.node_x[i], y: self.node_y[i], level: self.node_level[i], flying: self.node_flying[i] }
        })
    }
    pub fn edge_data(&self, e: u32) -> Option<EdgeData> {
        self.edge_ok(e).then(|| {
            let i = e as usize;
            EdgeData { a: self.edge_a[i], b: self.edge_b[i], tracks: self.edge_recs[i].clone(), pis: self.pis.get(self.edge_pis[i]).to_vec(), ramps: self.laid_ramps(e).to_vec(), built: self.edge_built[i], off: self.edge_off[i], kind: self.edge_kind[i], sep: self.edge_sep[i], day: self.edge_day[i], limit: self.edge_limit[i], ramp: self.edge_ramp[i], bundle: self.edge_bundle[i], shift: self.edge_shift[i] }
        })
    }

    /// T-3949: a new bundle's id.
    pub fn new_bundle(&mut self) -> u32 {
        self.next_bundle += 1;
        self.next_bundle - 1
    }

    /// T-3949: put piece `e` in bundle `b` (or none), keeping `bundle_members`; nothing derived changes.
    pub(crate) fn set_bundle_of(&mut self, e: u32, b: Bundle) {
        let i = e as usize;
        let old = self.edge_bundle[i];
        if old.is_some() {
            if let Some(m) = self.bundle_members.get_mut(&old.id) {
                m.retain(|&x| x != e);
                if m.is_empty() {
                    self.bundle_members.remove(&old.id);
                }
            }
        }
        self.edge_bundle[i] = b;
        if let Some(ids) = &mut self.track_changes {
            ids.insert(e);
        }
        if b.is_some() {
            self.bundle_members.entry(b.id).or_default().push(e);
            self.next_bundle = self.next_bundle.max(b.id + 1);
        }
    }

    /// T-3949: the live pieces of `e`'s bundle in another slot than its own.
    pub fn across(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        let b = self.edge_bundle.get(e as usize).copied().unwrap_or_default();
        let m: &[u32] = if b.is_some() { self.bundle_members.get(&b.id).map_or(&[], |v| v.as_slice()) } else { &[] };
        m.iter().copied().filter(move |&f| self.edge_bundle[f as usize].slot != b.slot)
    }
    pub fn line_data(&self, l: u32) -> Option<LineData> {
        self.line_ok(l).then(|| {
            let i = l as usize;
            LineData {
                name: self.line_name[i].clone(),
                symbol: self.line_symbol[i].clone(),
                colour: self.line_colour[i],
                stops: self.stops.get(self.line_stops[i]).to_vec(),
                path: self.paths.get(self.line_path[i]).to_vec(),
                tph: self.rows_of(self.line_tph[i]),
                trains: self.line_trains[i],
                auto: self.line_auto[i],
                cars: self.line_cars[i],
                pick: self.line_pick[i],
                bus: self.line_bus[i].clone(),
                ferry: self.line_ferry[i].clone(),
                group: self.line_group[i],
                group_name: self.line_group_name[i].clone(),
                group_look: self.line_group_look[i].clone(),
                outer: self.line_group_outer[i].clone(),
                day: self.line_day[i],
                exact: self.line_exact[i],
                circuit: self.line_circuit[i].clone(),
                xo_drops: self.line_xo_drops[i].clone(),
                xo_taken: self.line_xo_taken[i].clone(),
                back: self.line_back[i].clone(),
                only: self.line_only[i].clone(),
                one_way: self.line_one_way[i],
                loop_kind: self.line_kind[i],
                limit: self.line_limit[i],
                weekend: self.line_weekend[i],
                rows: self.line_rows[i],
                x: Extra { tph: self.extra_of(self.line_tph[i]), ..self.line_x[i] },
                fare_dist: self.line_fare_dist[i],
            }
        })
    }
    /// T-5834: a point on each auto-laid crossover the player removed from line `l`.
    pub fn line_xo_drops(&self, l: u32) -> &[[f64; 2]] {
        self.line_xo_drops.get(l as usize).map_or(&[], |v| &v[..])
    }
    pub fn line_xo_taken(&self, l: u32) -> &[u32] {
        self.line_xo_taken.get(l as usize).map_or(&[], |v| &v[..])
    }
    /// The car's local street speed at a point of the plane, km/h (T-1577): open country's where no
    /// street grid covers it.
    pub fn car_kmh_at(&self, x: f64, y: f64) -> f64 {
        let (lon, lat) = self.frame.to_lonlat(x, y);
        self.streets.car_kmh_at(lon, lat).unwrap_or(super::streets::CAR_TOWN_KMH)
    }
    /// A live bus line (T-1464).
    pub fn is_bus(&self, l: u32) -> bool {
        self.line_ok(l) && self.line_bus[l as usize].is_some()
    }
    /// A rail line has no route of its own to build; a bus or ferry line's route is planned until constructed (T-2871).
    pub fn route_built(&self, l: u32) -> bool {
        let i = l as usize;
        match (&self.line_bus[i], &self.line_ferry[i]) {
            (Some(r), _) => r.built,
            (_, Some(r)) => r.built,
            _ => true,
        }
    }
    /// The live bus lines.
    pub fn bus_lines(&self) -> Vec<u32> {
        (0..self.line_count() as u32).filter(|&l| self.is_bus(l)).collect()
    }
    /// A port (T-2193): a station with a berth, on no track.
    pub fn is_port(&self, n: u32) -> bool {
        self.is_station(n) && self.station_berth(n).is_some()
    }
    /// T-3378: a BRT station, beside a road on no track.
    pub fn is_brt_station(&self, n: u32) -> bool {
        self.is_station(n) && self.station_road(n).is_some()
    }
    /// A station on no track, a port or a BRT station: none of the track's station rules apply to it.
    pub fn trackless(&self, n: u32) -> bool {
        self.station_berth(n).is_some() || self.station_road(n).is_some()
    }
    /// A live ferry line (T-2193).
    pub fn is_ferry(&self, l: u32) -> bool {
        self.line_ok(l) && self.line_ferry[l as usize].is_some()
    }
    /// The live ferry lines.
    pub fn ferry_lines(&self) -> Vec<u32> {
        (0..self.line_count() as u32).filter(|&l| self.is_ferry(l)).collect()
    }
    /// A line with no track, a bus or a ferry line: the drawn route's points.
    pub fn route_points(&self, l: u32) -> Option<&[[f64; 2]]> {
        let i = l as usize;
        if !self.line_ok(l) {
            return None;
        }
        match (self.line_bus.get(i).and_then(|b| b.as_ref()), self.line_ferry.get(i).and_then(|f| f.as_ref())) {
            (Some(r), _) => Some(&r.points),
            (None, Some(r)) => Some(&r.points),
            _ => None,
        }
    }
    /// A ferry route's length, ground m (0 for any other line).
    pub fn ferry_m(&self, l: u32) -> f64 {
        match self.line_ferry.get(l as usize).and_then(|f| f.as_ref()) {
            Some(r) if self.line_ok(l) => super::ferry::ground_cum(self, &r.points).last().copied().unwrap_or(0.0),
            _ => 0.0,
        }
    }
    /// What a station costs built new as it stands, US$M (T-3059: a rebuild is charged it): of a constructed one without
    /// what its tracks and platforms still in the blueprint add, which Construct charges.
    pub fn station_build_price(&self, n: u32) -> f64 {
        let wet = || self.node_is_wet(n as usize);
        let owed = if self.station_built(n) { self.station_price_owed(n as usize, wet) } else { 0.0 };
        self.station_price(n as usize, wet) - owed
    }
    /// A station's price, US$M: a port's or a BRT station's flat price, any other by its level, platform, tracks
    /// and the water under it (`wet`, asked only for those).
    pub(super) fn station_price(&self, n: usize, wet: impl FnOnce() -> bool) -> f64 {
        self.station_base_price(n, wet) + self.spread_price(n as u32)
    }
    /// `station_price` without the spread its platforms' faces ask of the tracks (T-3976, `spread_split`).
    fn station_base_price(&self, n: usize, wet: impl FnOnce() -> bool) -> f64 {
        if self.station_berth(n as u32).is_some() {
            PORT_COST
        } else if self.station_road(n as u32).is_some() {
            BRT_STATION_COST
        } else {
            cost::station_cost_k(self.node_kind(n as u32), self.node_level[n], self.platform_len(n as u32), self.priced_tracks(n, self.station_tracks(n as u32), false), wet())
        }
    }
    /// The track count a station is priced on: a station on a passing loop (`loops::on_loop`) as on one track.
    pub(crate) fn priced_tracks(&self, n: usize, tracks: u8, built: bool) -> u8 {
        if tracks == 2 && crate::track::loops::on_loop(self, n as u32, built) { 1 } else { tracks }
    }
    /// Station `n` stands on or beside a piece with a track still in the blueprint (an anchor's piece, else the pieces at its node),
    /// or on a double piece with a piece or a station that is not built, or with a track planned, at its end, or with an
    /// anchor not built on it: a passing loop
    /// is one by what lies beyond it (`loops::on_loop`), and its built price reads the constructed network alone.
    fn beside_planned(&self, n: usize) -> bool {
        let pieces: Vec<u32> = match self.anchor_of(n as u32) {
            Some((e, _)) if self.edge_ok(e) && (self.edge_tracks[e as usize] == 2 || self.built_tracks(e) == 2) => {
                crate::track::loops::loop_run(self, e, false)
            }
            Some(_) => self.platform_cover(n as u32).into_iter().map(|c| c.piece).collect(),
            None => self.node_ports[n].ends().iter().map(|&c| c >> 1).collect(),
        };
        pieces.iter().any(|&e| self.edge_planned(e))
            || self.platform_len(n as u32) > 0
                && pieces.iter().filter(|&&e| self.edge_ok(e) && self.edge_tracks[e as usize] == 2).any(|&e| {
                    self.platforms_on(e, 0.0).into_iter().any(|p| p.node != n as u32 && !self.station_built(p.node)) || (0..2u32).any(|w| {
                        let k = self.end_node(e, w);
                        (k != n as u32 && self.platform_len(k) > 0 && !self.station_built(k))
                            || self.node_ports[k as usize].ends().iter().any(|&c| c >> 1 != e && (self.edge_planned(c >> 1) || !self.edge_built[(c >> 1) as usize]))
                    })
                })
    }
    /// T-4668: what Construct still charges for constructed station `n`: its price as the blueprint will leave it minus its price
    /// as built (`station_price_built`), US$M; 0 where no track or platform beside it is still in the blueprint.
    pub(super) fn station_price_owed(&self, n: usize, wet: impl Fn() -> bool) -> f64 {
        // T-3976: and its spread's tracks not yet laid (`spread_split`), whatever piece they are on
        let (all, built) = self.spread_split(n as u32);
        let tracks = if self.beside_planned(n) || self.has_blueprint_platforms(n as u32) { (self.station_base_price(n, &wet) - self.station_base_built(n, &wet)).max(0.0) } else { 0.0 };
        tracks + (all - built).max(0.0)
    }
    /// T-4829: constructed station `n` has platform sides held until Construct, and is its station's first stop node (where its
    /// price, the spread's included, is counted), so the blueprint lists it once.
    pub(super) fn plan_row(&self, n: usize) -> bool {
        self.station_planned(n as u32) && self.spread_node(n as u32) == n as u32
    }
    /// T-4085: `station_price` as built: a station by its node's axis beside a track still in the blueprint (single
    /// track given a second) is priced on its constructed tracks, the difference paid on Construct. T-3976: and its
    /// spread on the tracks laid now.
    pub(super) fn station_price_built(&self, n: usize, wet: impl FnOnce() -> bool) -> f64 {
        self.station_base_built(n, wet) + self.spread_split(n as u32).1
    }
    /// `station_price_built` without the spread. Nothing for a stop node whose platforms are all still in the blueprint.
    pub(crate) fn station_base_built(&self, n: usize, wet: impl FnOnce() -> bool) -> f64 {
        if self.has_blueprint_platforms(n as u32) && self.platform_tracks_now(n as u32) == 0 {
            return 0.0;
        }
        let ends = self.node_ports[n].ends();
        let planned = |e: u32| self.edge_planned(e);
        if !(self.beside_planned(n) || self.has_blueprint_platforms(n as u32)) || self.station_berth(n as u32).is_some() || self.station_road(n as u32).is_some() || self.station_one(n as u32) != 0 {
            return self.station_base_price(n, wet);
        }
        // T-4520: an anchor or home-piece station on the tracks its platforms are on now (`station_tracks` prices where Construct lays them)
        if let Some((e, _)) = self.home_of(n as u32) {
            return cost::station_cost_k(self.node_kind(n as u32), self.node_level[n], self.platform_len(n as u32), self.priced_tracks(n, self.platform_tracks_now(n as u32).max(1), self.edge_built[e as usize]), wet());
        }
        let tracks = |e: u32| if planned(e) { self.built_tracks(e) } else { self.edge_tracks[e as usize] };
        let tracks = self.anchor_of(n as u32).map_or_else(|| ends.iter().map(|&c| tracks(c >> 1)).max().unwrap_or(2), |(e, _)| tracks(e));
        let built_here = ends.iter().any(|&c| self.edge_built[(c >> 1) as usize]);
        cost::station_cost_k(self.node_kind(n as u32), self.node_level[n], self.platform_len(n as u32), self.priced_tracks(n, tracks, built_here), wet())
    }
    /// A bus route's road length, m (its drawn length, times `bus::ROAD_FACTOR` where it is straight).
    pub fn bus_road_m(&self, l: u32) -> f64 {
        match self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            Some(r) if self.line_ok(l) => super::bus::Poly::new(self, &r.points, &r.kinds).road_len(),
            _ => 0.0,
        }
    }
    /// Build cost of every bus route, US$M: all of them, or the constructed ones. T-3378: lanes two BRT lines
    /// share are counted once (`brt_lane_m`).
    pub(super) fn bus_cost(&self, built: bool) -> f64 {
        self.bus_cost_by(built, &|l| self.bus_road_m(l))
    }

    /// `bus_cost` with each bus line's road metres from `road` (T-4299: the kept money's, `bus_road_m` as last read).
    pub(super) fn bus_cost_by(&self, built: bool, road: &dyn Fn(u32) -> f64) -> f64 {
        let (routes, lanes) = self.bus_cost_parts(built, road);
        routes + lanes
    }

    pub(super) fn bus_cost_parts(&self, built: bool, road: &dyn Fn(u32) -> f64) -> (f64, f64) {
        let road: f64 = (0..self.line_count() as u32)
            .filter(|&l| self.line_bus.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|r| self.line_ok(l) && (!built || r.built)))
            .map(|l| road(l) / 1000.0 * BUS_ROUTE_COST_PER_KM)
            .sum();
        (road, self.brt_lane_m(built) / 1000.0 * BRT_COST_PER_KM)
    }
    /// T-3378: the BRT lines, those with constructed lanes first, each part by id; only those with `built`. T-3944:
    /// a constructed route with its lanes in the blueprint is among the planned ones.
    pub fn brt_order(&self, built: bool) -> Vec<u32> {
        let brt: Vec<u32> = (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && self.bus_route(l).is_some_and(|r| r.brt_any())).collect();
        let (mut done, rest): (Vec<u32>, Vec<u32>) = brt.into_iter().partition(|&l| self.lanes_built(l));
        if !built {
            done.extend(rest);
        }
        done
    }
    /// T-3378: a hash of what the BRT lines' lanes are worked out from: `order`'s routes, whether each is
    /// constructed and a loop run one way, and the street grids.
    fn brt_key(&self, order: &[u32]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for &l in order {
            l.hash(&mut h);
            self.line_one_way.get(l as usize).copied().unwrap_or(false).hash(&mut h);
            if let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
                (r.built, r.brt, r.brt_bp).hash(&mut h);
                r.points.len().hash(&mut h);
                r.points.iter().flatten().for_each(|v| v.to_bits().hash(&mut h));
                r.kinds.hash(&mut h);
            }
        }
        self.streets.grids.iter().for_each(|g| (std::sync::Arc::as_ptr(g) as usize).hash(&mut h));
        // T-3378: a lane on a busway is none (the busway paid), but its room counts
        if !order.is_empty() {
            self.busway_key().hash(&mut h);
        }
        h.finish()
    }
    /// T-3378: every BRT line's lanes in `brt_order(false)`, and how many of them are constructed (they come first),
    /// worked out again only when `brt_key` changes: the state rows ask it of every bus line.
    pub fn brt_lanes(&self) -> std::sync::Arc<(super::bus::lanes::Lanes, u32)> {
        let order = self.brt_order(false);
        let key = self.brt_key(&order);
        if let Some((k, lanes)) = self.brt_lanes.borrow().as_ref() {
            if *k == key {
                return lanes.clone();
            }
        }
        let built = order.iter().filter(|&&l| self.lanes_built(l)).count() as u32;
        let lanes = std::sync::Arc::new((super::bus::lanes::Lanes::build(self, &order), built));
        *self.brt_lanes.borrow_mut() = Some((key, lanes.clone()));
        lanes
    }
    /// T-3378: the road metres of BRT lanes in town, each shared stretch once: every BRT line's, or the
    /// constructed ones'. Constructed lines come first, so what the planned ones add is the blueprint's.
    pub fn brt_lane_m(&self, built: bool) -> f64 {
        let all = self.brt_lanes();
        let (lanes, n) = (&all.0, if built { all.1 as usize } else { usize::MAX });
        lanes.lines().iter().take(n).map(|&l| lanes.split(l).first).sum()
    }
    /// T-3378: the road metres of route `pts` in town that no other BRT line has lanes on: the constructed ones for
    /// a constructed line `l`, any for a planned one (or an id no line has).
    pub fn brt_new_m(&self, l: u32, pts: &[[f64; 2]], kinds: &[u8]) -> f64 {
        let all = self.brt_lanes();
        let built = self.line_bus.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|r| r.built);
        let steps = super::bus::lanes::town_steps(self, pts, kinds).0;
        all.0.new_m_upto(&steps, all.0.position(l), if built { all.1 } else { u32::MAX })
    }
    /// T-3378: a bus line's lanes, road metres: [in town, not shared with another BRT line (what switching it on
    /// would pay), its part of the lanes' upkeep (0 off BRT)], beside the constructed BRT lines for a constructed
    /// line and all of them for a planned one.
    pub fn brt_split(&self, l: u32) -> [f64; 3] {
        let Some(r) = self.line_bus.get(l as usize).and_then(|b| b.as_ref()).filter(|_| self.line_ok(l)) else { return [0.0; 3] };
        let all = self.brt_lanes();
        let upto = if r.built { all.1 } else { u32::MAX };
        if all.0.position(l).is_some() {
            let s = all.0.split_upto(l, upto);
            return [s.town, s.alone, s.share];
        }
        let steps = super::bus::lanes::town_steps(self, &r.points, &r.kinds).0;
        [steps.iter().map(|s| s.m).sum(), all.0.new_m_upto(&steps, None, upto), 0.0]
    }
    /// T-3378: each line's part of the constructed BRT lanes' upkeep, road metres, by line index.
    pub fn brt_upkeep_m(&self) -> Vec<f64> {
        let all = self.brt_lanes();
        let mut out = vec![0.0; self.line_count()];
        for &l in all.0.lines().iter().take(all.1 as usize) {
            out[l as usize] = all.0.split_upto(l, all.1).share;
        }
        out
    }
    /// T-3907: a bus line's road metres in town for BRT (`bus::Pace::town_m`), on BRT or not (0 for any other line).
    pub fn bus_town_m(&self, l: u32) -> f64 {
        match self.line_bus.get(l as usize).and_then(|b| b.as_ref()) {
            Some(r) if self.line_ok(l) => super::bus::town_m(self, &r.points, &r.kinds),
            _ => 0.0,
        }
    }
    /// T-3907: the road metres a BRT line pays its lanes over: `bus_town_m` on BRT, else 0.
    pub fn brt_town_m(&self, l: u32) -> f64 {
        if self.is_brt(l) { self.bus_town_m(l) } else { 0.0 }
    }
    /// Whether a bus line runs on BRT (T-3907).
    pub fn is_brt(&self, l: u32) -> bool {
        self.line_bus.get(l as usize).and_then(|b| b.as_ref()).is_some_and(|r| r.brt)
    }
    /// T-3944: whether a constructed bus line's BRT lanes are in the blueprint.
    pub fn brt_bp(&self, l: u32) -> bool {
        self.bus_route(l).is_some_and(|r| r.brt_bp)
    }
    /// T-3944: whether a bus line's BRT lanes are constructed.
    pub fn lanes_built(&self, l: u32) -> bool {
        self.bus_route(l).is_some_and(|r| r.lanes_built())
    }
    fn bus_route(&self, l: u32) -> Option<&super::bus::BusRoute> {
        self.line_bus.get(l as usize).and_then(|b| b.as_ref())
    }
    /// T-3944: a BRT line's lanes on the map: runs of its road in town, each `[kind, points, x, y, ...]` (frame), kind 0
    /// new lanes in the blueprint, 1 in the blueprint on lanes a constructed BRT line has (free), 2 constructed. The
    /// blueprint's kinds are against the constructed lanes, as its Construct price is. Empty off BRT.
    pub fn brt_marks(&self, l: u32) -> Vec<f64> {
        let Some(r) = self.bus_route(l).filter(|r| self.line_ok(l) && r.brt_any()) else { return vec![] };
        let all = self.brt_lanes();
        let built = r.lanes_built();
        super::bus::lanes::marks(self, &r.points, &r.kinds, |s| if built { 2 } else if all.0.sharers(s, all.0.position(l)).iter().any(|&j| j < all.1) { 1 } else { 0 })
    }

    pub fn edge_pieces(&self, e: u32) -> &[Piece] {
        self.pieces.get(self.edge_pieces[e as usize])
    }
    pub fn edge_vert(&self, e: u32) -> &[[f64; 2]] {
        self.verts.get(self.edge_vert[e as usize])
    }
    pub fn edge_water(&self, e: u32) -> &[[f64; 2]] {
        self.water.get(self.edge_water[e as usize])
    }
    pub fn edge_terrain(&self, e: u32) -> &[[f64; 3]] {
        self.terrain_spans.get(self.edge_terrain[e as usize])
    }
    pub fn edge_roads(&self, e: u32) -> &[[f64; 2]] {
        self.road_spans.get(self.edge_roads[e as usize])
    }
    pub fn line_path(&self, l: u32) -> &[PathEntry] {
        self.paths.get(self.line_path[l as usize])
    }
    pub fn line_stops(&self, l: u32) -> &[u32] {
        self.stops.get(self.line_stops[l as usize])
    }
    /// Read cache of the runs' one-way stops (`write_line_views`).
    pub fn line_ones(&self, l: u32) -> &[(u32, u8)] {
        self.line_ones.get(l as usize).map_or(&[], |v| &v[..])
    }
    /// T-4771: a line's one-way stops and platform picks as routing reads them (`StopRules`).
    pub fn line_rules(&self, l: u32) -> super::StopRules<'_> {
        super::StopRules { ones: self.line_ones(l), plats: self.line_plats(l), vias: Some(self.circuit(l)), line: Some(l), run: 0 }
    }
    /// Read cache of the runs' platform picks (`write_line_views`).
    pub fn line_plats(&self, l: u32) -> &[(u32, u8, u8)] {
        self.line_plats.get(l as usize).map_or(&[], |v| &v[..])
    }
    /// T-5416: a rail line's per-run stored stop lists (`LineData::runs`).
    pub fn line_runs(&self, l: u32) -> &Runs {
        static EMPTY: Runs = [Vec::new(), Vec::new()];
        self.line_circuit.get(l as usize).map_or(&EMPTY, |c| c.runs())
    }
    /// T-4013: a line's boarding-only and getting-off-only stops (`LineData::only`).
    pub fn line_only(&self, l: u32) -> &[(u32, u8)] {
        self.line_only.get(l as usize).map_or(&[], |v| &v[..])
    }
    /// T-4013: what riders may do at station `s` on line `l`: `BOARD_ONLY`, `ALIGHT_ONLY`, or 0 both.
    pub fn stop_only(&self, l: u32, s: u32) -> u8 {
        self.line_only(l).iter().find(|x| x.0 == s).map_or(0, |x| x.1)
    }
    pub fn lines_on_edge(&self, e: u32) -> &[u32] {
        let i = e as usize;
        // (not `i + 1 >= len`: on wasm32 `u32::MAX + 1` wraps to 0, a dead run entry's piece)
        if i >= self.edge_lines_off.len().saturating_sub(1) {
            return &[];
        }
        &self.edge_lines[self.edge_lines_off[i] as usize..self.edge_lines_off[i + 1] as usize]
    }
    /// The edge's vertices (`line_points`).
    pub fn edge_vertices(&self, e: u32) -> Vec<Corner> {
        let i = e as usize;
        let mut v = self.line_points([self.edge_a[i], self.edge_b[i]], self.edge_shift[i], self.pis.get(self.edge_pis[i]), |_| None);
        if self.frame.scaled() {
            // T-4248: each vertex the short way round from the one before (frame::SEAM_OPEN)
            for k in 1..v.len() {
                v[k].x = super::frame::near_x(v[k].x, v[k - 1].x);
            }
        }
        v
    }
    /// The node an edge end is at.
    pub fn end_node(&self, e: u32, which: u32) -> u32 {
        if which == 0 {
            self.edge_a[e as usize]
        } else {
            self.edge_b[e as usize]
        }
    }
    /// Entry and exit node of a path entry: its part's (`part_nodes`), an anchor where it is cut.
    #[inline]
    pub fn path_nodes(&self, p: PathEntry) -> (u32, u32) {
        let (a, b) = if part_field(p) >= 256 {
            self.window_nodes(p).unwrap_or_else(|| self.part_nodes(path_edge(p), path_part(p)))
        } else {
            self.part_nodes(path_edge(p), path_part(p))
        };
        if path_dir(p) == 0 { (a, b) } else { (b, a) }
    }
    /// Side (0 = A, 1 = B) of an edge end at its node.
    pub fn port_side(&self, e: u32, which: u32) -> Option<u8> {
        let n = self.end_node(e, which);
        let p = &self.node_ports[n as usize];
        p.find(e, which).map(|i| p.side[i])
    }
}

fn spare_ids(free: &[u32], count: usize) -> impl Iterator<Item = u32> {
    let mut free = free.to_vec();
    let mut next = count as u32..;
    std::iter::from_fn(move || lowest_free(&mut free).or_else(|| next.next()))
}

fn lowest_free(free: &mut Vec<u32>) -> Option<u32> {
    let i = free.iter().enumerate().min_by_key(|&(_, &id)| id)?.0;
    Some(free.swap_remove(i))
}

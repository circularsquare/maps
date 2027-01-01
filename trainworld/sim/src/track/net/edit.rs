//! Setters, the ground (water, terrain, roads) and what a setter reprices.

use super::*;
use crate::track::lateral::LineOff;

impl EdgeData {
    /// Itself built, with all its tracks.
    pub(crate) fn all_built(self) -> Self {
        Self { built: true, tracks: self.tracks.all_built(), ..self }
    }

    pub(crate) fn built_view(self) -> Option<Self> {
        let Self { built: _, tracks: _, a: _, b: _, pis: _, ramps: _, kind: _, sep: _, limit: _, ramp: _, bundle: _, off: _, day: _, shift: _ } = self;
        if !self.built {
            return None;
        }
        // What an end's id or join changes for trains shows in the node's moves (`Derived::built_moved`).
        let mut laid = Tracks::from_recs(self.tracks.recs().iter().copied().filter(|t| !t.planned).map(|mut t| {
            t.end = [0; 2];
            t.join = [Join::Auto; 2];
            t
        }).collect());
        if self.tracks.is_crossover() {
            laid.mark_crossover();
        }
        for end in 0..2 {
            if self.tracks.is_branch_end(end) {
                laid.mark_branch(end, true);
            }
        }
        laid.set_eases(self.tracks.eases().iter().filter(|e| laid.recs().iter().any(|r| r.key == e.key)).cloned().collect());
        #[cfg(test)]
        assert!(laid.blueprint_nodes().is_empty());
        Some(Self { tracks: laid, bundle: Bundle::NONE, off: false, day: 0, ..self })
    }
}

impl NodeData {
    fn built_view(self, net: &Network, id: u32) -> Option<Self> {
        let Self { x: _, y: _, level: _, flying: _ } = self;
        // A planned junction owns no part of the running host.
        let built = net.node_ports[id as usize].ends().iter().any(|&c| net.edge_built[(c >> 1) as usize]);
        (built || net.station_built(id)).then_some(self)
    }
}

impl LineData {
    fn built_view(mut self, net: &Network, id: u32, running: bool) -> Option<Self> {
        let Self {
            name: _, symbol: _, colour: _, stops: _, path: _, tph: _, trains: _, auto: _,
            cars: _, pick: _, bus: _, ferry: _, group: _, group_name: _, group_look: _, outer: _, day: _, only: _,
            one_way: _, loop_kind: _, limit: _, weekend: _, rows: _, x: _, fare_dist: _, exact: _, circuit: _,
            xo_drops: _, xo_taken: _, back: _,
        } = self;
        self.day = 0;
        (running || net.line_constructed(id)).then_some(self)
    }
}

impl Network {
    pub(crate) fn port_count(&self, n: u32) -> u16 {
        self.node_ports[n as usize].n + 2 * self.dedges.bp_hosts.contains_key(&n) as u16
    }

    /// Host sides follow physical ends so their indices stay stable for the compiled table.
    pub(crate) fn ports_at(&self, n: u32) -> std::borrow::Cow<'_, Ports> {
        if let Some(&e) = self.dedges.bp_hosts.get(&n) {
            let mut p = self.node_ports[n as usize].clone();
            let real = p.n as usize;
            p.end[real] = e << 1 | 1;
            p.end[real + 1] = e << 1;
            p.n = self.port_count(n);
            std::borrow::Cow::Owned(p)
        } else {
            std::borrow::Cow::Borrowed(&self.node_ports[n as usize])
        }
    }

    pub(crate) fn host_at(&self, n: u32, e: u32) -> Option<&crate::track::tracks::BlueprintNode> {
        self.blueprint_host(n).filter(|h| h.0 == e).map(|h| h.2)
    }

    pub(crate) fn end_id_at(&self, n: u32, e: u32, key: u8, w: usize) -> u32 {
        self.host_at(n, e).map_or_else(
            || self.edge_recs.get(e as usize).and_then(|t| t.recs().iter().find(|r| r.key == key)).map_or(0, |r| r.end[w]),
            |b| b.end_id(key, w),
        )
    }

    pub(crate) fn port_s(&self, n: u32, c: u32) -> f64 {
        let e = c >> 1;
        self.host_at(n, e).map_or_else(
            || if c & 1 == 0 { 0.0 } else { self.edge_len[e as usize] },
            |b| b.chainage(),
        )
    }

    /// High-speed track meets the node (T-2231: passing tracks there are priced as it).
    pub fn node_hsr(&self, n: u32) -> bool {
        self.ports_at(n).ends().iter().any(|&c| self.edge_kind[(c >> 1) as usize].is_hsr())
    }
    /// The kind of track at a node: its first rail edge end's where rail meets tram (T-3889: a
    /// station there is a rail station, a junction there has rail's conflict time), else its first
    /// edge end's.
    pub fn node_kind(&self, n: u32) -> TrackKind {
        self.node_kind_with(n, |e| self.edge_kind[e as usize])
    }

    pub(crate) fn node_kind_with(&self, n: u32, kind: impl Fn(u32) -> TrackKind) -> TrackKind {
        // T-4035: an anchor's is its piece's
        if let Some((e, _)) = self.anchor_of(n) {
            return self.edge_kind.get(e as usize).map(|_| kind(e)).unwrap_or(TrackKind::Regular);
        }
        let ports = self.ports_at(n);
        let ends = ports.ends();
        let kind = |c: &u32| kind(c >> 1);
        ends.iter().map(kind).find(|k| k.spec().family == 0).or_else(|| ends.first().map(kind)).unwrap_or(TrackKind::Regular)
    }
    /// The track family of a station stop (0 rail or not a track station, 1 tram, 2 bus, 3 monorail, 4 rubber-tyred metro, 5 cable).
    pub fn stop_family(&self, n: u32) -> u8 {
        if self.node_ok(n) && self.platform_len(n) > 0 && self.station_berth(n).is_none() {
            self.node_kind(n).spec().family
        } else {
            0
        }
    }
    /// The highest track family among `stops`: trams also run on rail track, so a tram stop makes a tram line.
    pub fn stops_family(&self, stops: &[u32]) -> u8 {
        stops.iter().map(|&n| self.stop_family(n)).max().unwrap_or(0)
    }
    /// T-3889: a station on tram track only: a tram stop.
    pub fn tram_stop(&self, n: u32) -> bool {
        self.stop_family(n) == 1
    }
    /// Whether a path runs on tram track anywhere.
    pub fn path_tram(&self, path: &[PathEntry]) -> bool {
        path.iter().any(|&p| self.edge_tram(path_edge(p)))
    }
    pub fn edge_tram(&self, e: u32) -> bool {
        self.edge_kind[e as usize].spec().family == 1
    }
    /// T-3378: a busway, which no train or tram runs on.
    pub fn edge_busway(&self, e: u32) -> bool {
        self.edge_kind[e as usize].is_busway()
    }
    /// Whether a train line's path (a tram line's: `tram`) keeps off edge `e`: tram track for a train (T-3889), a
    /// busway for both (T-3378).
    pub fn edge_barred(&self, e: u32, tram: bool) -> bool {
        let k = self.edge_kind[e as usize].spec().family;
        k == 2 || (!tram && k == 1)
    }
    pub fn edge_section_s(&self, e: u32) -> f64 {
        self.edge_kind[e as usize].spec().section_s
    }
    pub fn edge_conflict_s(&self, e: u32) -> f64 {
        self.edge_kind[e as usize].spec().conflict_s
    }
    pub fn node_conflict_s(&self, n: u32) -> f64 {
        self.node_kind(n).spec().conflict_s
    }
    pub fn node_margin_s(&self, n: u32) -> f64 {
        self.node_kind(n).spec().platform_margin_s
    }
    /// Whether a line runs trams, which run on tram track and rail track.
    pub fn line_tram(&self, l: u32) -> bool {
        self.line_pick[l as usize] == TrainType::Tram
    }
    pub(crate) fn stop_times_allowed(&self, l: u32) -> bool {
        self.daily_of(l as usize).is_some() && self.line_holds_track(l)
    }

    pub(crate) fn line_holds_track(&self, l: u32) -> bool {
        !self.is_bus(l) && self.line_type(l).spec().holds_track
    }

    /// The type of train or boat line `l` runs. A bus line has none; don't ask for one.
    pub fn line_type(&self, l: u32) -> TrainType {
        match &self.line_ferry[l as usize] {
            Some(r) => r.boat.kind(),
            None => self.line_pick[l as usize],
        }
    }

    /// The type a line of type `pick` would run with the stops `runs`, once it has a route: a tram stop makes a train line
    /// a tram line. Whatever tries stops a line doesn't have yet asks this; a stored line's is `line_type`.
    pub(in crate::track) fn run_type(&self, runs: [&[u32]; 2], pick: TrainType) -> TrainType {
        if pick.is_picked() && runs.iter().any(|stops| stops.iter().any(|&n| self.tram_stop(n))) {
            return TrainType::Tram;
        }
        self.mode_unrouted(runs, pick)
    }

    /// `run_type` without a route: a type any stop can take stays, so a tram stop out of reach changes nothing.
    fn mode_unrouted(&self, runs: [&[u32]; 2], pick: TrainType) -> TrainType {
        let picked = if pick.is_picked() { pick } else { TrainType::Train };
        let mut stops = runs.into_iter().flatten().peekable();
        if stops.peek().is_none() {
            return picked;
        }
        // (a stop's track can be gone, or not laid yet in the same edit)
        if stops.any(|&n| self.no_track(n) || pick.stops_on(self.stop_family(n))) {
            return pick;
        }
        TrainType::of_line(self.stops_family(runs[0]).max(self.stops_family(runs[1])), picked)
    }

    fn no_track(&self, n: u32) -> bool {
        !self.node_ok(n) || self.platform_len(n) == 0 || self.trackless(n) || self.anchor_of(n).is_none() && self.ports_at(n).ends().is_empty()
    }

    /// The type rail line `d` would run with a route. The platforms of both ways count beside the listed stops: one of a
    /// joined station's can be on another kind of track.
    pub(in crate::track) fn routed_type(&self, d: &LineData) -> TrainType {
        self.run_type([&d.stops, &crate::track::runs::all_nodes(d.circuit.runs())], d.pick)
    }

    /// Gives rail line `d` its type, and other cars where that type is new to the line stored as `old`: more than it runs
    /// become what a new line of it starts with. A line that loses its type with its last stop is as a new one.
    fn store_type(&self, d: &mut LineData, old: Option<&LineData>) {
        d.pick = if d.path.is_empty() {
            self.mode_unrouted([&d.stops, &crate::track::runs::all_nodes(d.circuit.runs())], d.pick)
        } else {
            self.routed_type(d)
        };
        let Some(o) = old.filter(|o| o.bus.is_none() && o.ferry.is_none() && o.pick != d.pick) else { return };
        let spec = d.pick.spec();
        if d.stops.is_empty() && !o.stops.is_empty() {
            d.cars = spec.new_cars.unwrap_or(NEW_LINE_CARS);
        } else if let Some(cars) = spec.new_cars.filter(|_| d.cars > spec.max_cars) {
            d.cars = cars;
        }
    }

    /// The seconds line `id`, running `d`, stands at a stop and where it turns back: its bus's, boat's or train type's. A
    /// worked-out service keeps them as built (`LineSvc::stand`). `stops`: those the answer is for, as `d.stops` can still
    /// be the ones before the edit.
    pub fn stands(&self, id: u32, d: &LineData, stops: [&[u32]; 2]) -> (f32, f32) {
        self.stands_of(id, d.bus.is_some(), d.ferry.as_ref().map(|r| r.boat), || self.run_type(stops, d.pick))
    }

    /// `stands` of line `l` as it is stored.
    pub fn line_stand_s(&self, l: u32) -> (f32, f32) {
        let i = l as usize;
        self.stands_of(l, self.line_bus[i].is_some(), self.line_ferry[i].as_ref().map(|r| r.boat), || self.line_pick[i])
    }

    /// `stands` of train or tram line `l` were it to run stops `runs`, which may change its type.
    pub fn stands_on(&self, l: u32, runs: [&[u32]; 2]) -> (f32, f32) {
        self.stands_of(l, false, None, || self.run_type(runs, self.line_pick[l as usize]))
    }

    fn stands_of(&self, id: u32, bus: bool, boat: Option<crate::track::ferry::Boat>, train: impl FnOnce() -> TrainType) -> (f32, f32) {
        #[cfg(test)]
        if let Some(&s) = self.odd_stands.get(&id) {
            return s;
        }
        #[cfg(not(test))]
        let _ = id;
        if bus {
            return (BUS_DWELL_S, BUS_TURN_S);
        }
        boat.map_or_else(train, |b| b.kind()).stands()
    }

    /// Line `id` stands `s` seconds at a stop and where it turns back from now on, whatever its type, also where it is still
    /// to be made.
    #[cfg(test)]
    pub(crate) fn set_odd_stands(&mut self, id: u32, s: (f32, f32)) {
        self.odd_stands.insert(id, s);
    }

    /// Line `id` given other times than its type's; its data, for the edit that works its service out with them (in
    /// another color, so the edit is seen to change the line).
    #[cfg(test)]
    pub(crate) fn odd_stand(&mut self, id: u32, change: impl FnOnce(&mut (f32, f32))) -> LineData {
        let mut s = self.line_stand_s(id);
        change(&mut s);
        self.set_odd_stands(id, s);
        let mut d = self.line_data(id).unwrap();
        d.colour ^= 1;
        d
    }

    /// The edge is high-speed track.
    pub fn edge_hsr(&self, e: u32) -> bool {
        self.edge_kind[e as usize].is_hsr()
    }
    /// The kind a station's upgrades are priced at: high speed if any of its track is, else its track's.
    pub fn node_price_kind(&self, n: u32) -> TrackKind {
        if self.node_hsr(n) { TrackKind::HighSpeed } else { self.node_kind(n) }
    }
    /// The kind of track `key` of piece `e`; `edge_kind` is what the piece's tracks share (its tightest curve, its trains
    /// and stations).
    pub fn track_kind(&self, e: u32, key: u8) -> TrackKind {
        self.edge_recs[e as usize].kind_of(key, self.edge_kind[e as usize])
    }
    /// The highest speed limit of any track of piece `e`, m/s: its kind's (`v_kind_cap`) under the
    /// player's limit on it (T-3405).
    pub fn v_cap(&self, e: u32) -> f64 {
        self.v_cap_on(e, self.edge_kind[e as usize], self.edge_vert(e))
    }
    /// The speed limit of track `key` of piece `e`, m/s.
    pub fn track_cap(&self, e: u32, key: u8) -> f64 {
        self.v_cap_on(e, self.track_kind(e, key), self.edge_vert(e))
    }
    /// The speed limit of piece `e`'s tracks of `kind`, with height breakpoints `vert` (an edge being derived has not
    /// stored them yet).
    pub fn v_cap_on(&self, e: u32, kind: TrackKind, vert: &[[f64; 2]]) -> f64 {
        let cap = self.v_kind_cap_on(e, kind, vert);
        match self.edge_limit[e as usize] {
            0 => cap,
            lim => cap.min(lim as f64 / 3.6),
        }
    }
    /// The speed limit of an edge's tracks of `kind` without the player's, m/s: 320 km/h on
    /// high-speed track, 160 on other rail, the tram kinds' own (T-817); a drawn crossover's S under it (`s_cap`).
    pub fn v_kind_cap(&self, e: u32, kind: TrackKind) -> f64 {
        self.v_kind_cap_on(e, kind, self.edge_vert(e))
    }
    /// street tram track raised or sunk takes tram track's cap (`TrackKind::v_cap_on`, T-4438).
    fn v_kind_cap_on(&self, e: u32, kind: TrackKind, vert: &[[f64; 2]]) -> f64 {
        let kind = kind.v_cap_on(vert);
        self.s_cap(e).map_or(kind, |s| s.min(kind))
    }
    /// T-3974: the speed of a drawn crossover's S, m/s: single track between the two nodes of a piece of two or more
    /// tracks (`TrackApi::crossover_ops`), linked at each end to a track across, runs two equal curves from the one
    /// track's offset to the other's, d apart over its length L (`geom::s_radius`). None for any other
    /// piece, and before the derive has worked out its nodes' sides and compiled its tracks (`derive` times it again after).
    pub fn s_cap(&self, e: u32) -> Option<f64> {
        let i = e as usize;
        let [r] = self.edge_recs[i].recs() else { return None };
        if !r.join.iter().all(|j| j.is_link()) {
            return None;
        }
        // Offsets from this piece's own line: 0 at both ends where the line itself runs from track to track.
        let mut off = [LineOff::ZERO; 2];
        for w in 0..2u32 {
            let &(o, slot) = self.linked_ends(e << 1 | w, 0).first()?;
            let oe = o >> 1;
            if self.edge_recs[oe as usize].n() < 2 && !self.host_run(e).is_some_and(|r| r.tail) {
                return None;
            }
            let key = self.edge_recs[oe as usize].recs()[slot].key;
            let t = self.piece_tracks(oe).find(|&t| self.track(t).key == key)?;
            let n = self.end_node(e, w);
            off[w as usize] = self.off_across(n, o, self.track_rail(t).stored_at(self.port_s(n, o)), e << 1 | w);
        }
        let d = off[1].gap(off[0]).abs();
        let l = self.edge_len[i];
        (d > 0.5).then(|| geom::s_speed(l, d))
    }
    /// A line's trains' top speed, m/s.
    pub fn line_top(&self, l: u32) -> f64 {
        self.line_type(l).spec().top_kmh / 3.6
    }
    /// A line's trains' top speed under the player's limit for the line (T-2987), m/s.
    pub fn line_run_top(&self, l: u32) -> f64 {
        let lim = self.line_limit[l as usize];
        let top = self.line_top(l);
        if lim == 0 { top } else { top.min(lim as f64 / 3.6) }
    }
    /// Edge ends at a node that pass `keep`.
    pub(crate) fn priced_ends(&self, n: u32, keep: impl Fn(usize) -> bool) -> usize {
        self.ports_at(n).ends().iter().map(|&c| (c >> 1) as usize).filter(|&e| keep(e)).count()
    }

    // ---------------------------------------------------------------- raw setters

    pub(super) fn touch_node(&mut self, n: u32) {
        self.touch.nodes.push(n);
    }

    pub fn set_node(&mut self, id: u32, data: Option<NodeData>) -> Result<Option<NodeData>, Issue> {
        let old = self.node_data(id);
        let before = old.clone().and_then(|d| d.built_view(self, id));
        match data {
            None => {
                if old.is_none() {
                    return Ok(None);
                }
                let i = id as usize;
                if self.port_count(id) > 0 || self.platform_len(i as u32) > 0 {
                    return Err(Issue::NodeInUse { node: id });
                }
                self.node_alive[i] = false;
                self.node_free.push(id);
            }
            Some(d) => {
                if !(Lv::MIN..=Lv::MAX).contains(&d.level) {
                    return Err(Issue::NodeLevel { node: id });
                }
                self.claim_node(id);
                let i = id as usize;
                // T-4248: nodes are stored in the canonical copy of the plane
                let d = NodeData { x: if self.frame.scaled() { frame::canon_x(d.x) } else { d.x }, ..d };
                // T-4249: a station moved (a blueprint's node) is seen by the bus lines near where it was and is
                if old.is_some() && self.platform_len(id) > 0 && (self.node_x[i], self.node_y[i]) != (d.x, d.y) {
                    let built = self.station_built(id);
                    let brt = self.is_brt_station(id);
                    self.touch.station_places.extend([([self.node_x[i], self.node_y[i]], built, brt), ([d.x, d.y], built, brt)]);
                }
                self.node_alive[i] = true;
                self.node_x[i] = d.x;
                self.node_y[i] = d.y;
                self.node_level[i] = d.level;
                self.node_flying[i] = d.flying;
                let ends: Vec<u32> = self.node_ports[i].ends().to_vec();
                for c in ends {
                    self.touch.edges.push(c >> 1);
                }
            }
        }
        if before != self.node_data(id).and_then(|d| d.built_view(self, id)) {
            self.touch.built_nodes.push(id);
        }
        self.touch_node(id);
        Ok(old)
    }

    /// T-2871: an element's build day after an edit, given what it held before (0 if nothing or a
    /// blueprint): a set day stands, so undo and redo restore exactly; a built element already
    /// dated keeps its date; only construction takes today.
    pub(super) fn day_for(&self, built: bool, given: u32, before: u32) -> u32 {
        match (built, given, before) {
            (false, ..) => 0,
            (true, 0, 0) => self.today,
            (true, 0, d) => d,
            (true, g, _) => g,
        }
    }

    pub fn set_edge(&mut self, id: u32, data: Option<EdgeData>) -> Result<Option<EdgeData>, Issue> {
        let old = self.edge_data(id);
        // T-3949: a piece put in a bundle is otherwise as it was, so nothing is derived again
        if let (Some(o), Some(d)) = (&old, &data) {
            if o.bundle != d.bundle && (EdgeData { bundle: o.bundle, ..d.clone() }) == *o {
                self.set_bundle_of(id, d.bundle);
                return Ok(old);
            }
        }
        let mut data = data;
        if let Some(d) = &mut data {
            if !self.node_ok(d.a) {
                return Err(Issue::NoSuchNode { node: d.a });
            }
            if !self.node_ok(d.b) {
                return Err(Issue::NoSuchNode { node: d.b });
            }
            if d.a == d.b {
                return Err(Issue::EdgeLoop { edge: id });
            }
            // T-4033: partners by 01-model's rule, whatever laid the tracks
            d.tracks.repair(self.right_hand);
            d.kind = d.tracks.settle_kind(d.kind);
            if !d.tracks.valid() {
                return Err(Issue::Tracks { edge: id });
            }
        }
        for n in old.iter().chain(data.iter()).flat_map(|d| [d.a, d.b].into_iter().chain(d.tracks.blueprint_nodes().iter().map(|b| b.node))) {
            if !self.touch.ports_before.contains_key(&n) {
                let seen = (self.ports_at(n).into_owned(), self.built_ports(n));
                self.touch.ports_before.insert(n, seen);
            }
        }
        // an end staying at its node keeps its side and rank; one returning takes its touch-window start (`ports_before`); a new one gets (0, 0)
        let mut was = [(u32::MAX, None); 2];
        if let Some(o) = &old {
            for b in o.tracks.blueprint_nodes() {
                if self.dedges.bp_hosts.get(&b.node) == Some(&id) {
                    self.dedges.bp_hosts.remove(&b.node);
                    self.touch_node(b.node);
                }
            }
            was = [(o.a, self.node_ports[o.a as usize].remove(id << 1)), (o.b, self.node_ports[o.b as usize].remove(id << 1 | 1))];
            self.touch_node(o.a);
            self.touch_node(o.b);
        }
        let kept = |w: usize, node: u32| {
            was[w]
                .1
                .filter(|_| was[w].0 == node)
                .or_else(|| {
                    let (p, _) = self.touch.ports_before.get(&node)?;
                    let i = p.find(id, w as u32)?;
                    Some((p.side[i], p.rank[i]))
                })
                .unwrap_or((0, 0))
        };
        let (ka, kb) = data.as_ref().map_or(((0, 0), (0, 0)), |d| (kept(0, d.a), kept(1, d.b)));
        match data {
            Some(d) => {
                self.claim_edge(id);
                let i = id as usize;
                self.edge_alive[i] = true;
                self.edge_a[i] = d.a;
                self.edge_b[i] = d.b;
                self.edge_tracks[i] = d.tracks.n();
                self.edge_day[i] = self.day_for(d.built, d.day, old.as_ref().map_or(0, |o| o.day));
                self.edge_built[i] = d.built;
                self.edge_off[i] = d.off && !d.built;
                self.edge_pis[i] = self.pis.replace(self.edge_pis[i], &d.pis);
                self.edge_laid_ramps[i] = self.laid_ramps.replace(self.edge_laid_ramps[i], &d.ramps);
                self.edge_kind[i] = d.kind;
                self.edge_sep[i] = d.sep;
                self.edge_recs[i] = d.tracks;
                self.note_ends(id);
                for b in self.edge_recs[i].blueprint_nodes() {
                    self.dedges.bp_hosts.insert(b.node, id);
                }
                self.edge_limit[i] = piece_limit(d.limit, d.kind);
                self.edge_ramp[i] = d.ramp;
                self.edge_shift[i] = d.shift;
                self.set_bundle_of(id, d.bundle);
                self.node_ports[d.a as usize].add(id << 1, ka);
                self.node_ports[d.b as usize].add(id << 1 | 1, kb);
                self.touch_node(d.a);
                self.touch_node(d.b);
            }
            None => {
                if old.is_none() {
                    return Ok(None);
                }
                let i = id as usize;
                self.edge_alive[i] = false;
                self.edge_built[i] = false;
                self.edge_day[i] = 0;
                self.edge_off[i] = false;
                self.pis.free(self.edge_pis[i]);
                self.edge_pis[i] = Span::default();
                self.laid_ramps.free(self.edge_laid_ramps[i]);
                self.edge_laid_ramps[i] = Span::default();
                self.edge_kind[i] = TrackKind::Regular;
                self.edge_sep[i] = false;
                self.edge_recs[i] = Tracks::new(2);
                self.edge_limit[i] = 0;
                self.edge_ramp[i] = 0;
                self.edge_shift[i] = [EndShift::NONE; 2];
                self.set_bundle_of(id, Bundle::NONE);
                self.edge_infer[i] = 0;
                self.edge_free.push(id);
            }
        }
        self.touch.edges.push(id);
        *self.spread_index.borrow_mut() = None;
        self.touch.busways |= old.as_ref().is_some_and(|e| e.kind.is_busway())
            || self.edge_alive[id as usize] && self.edge_kind[id as usize].is_busway();
        let before = old.as_ref().filter(|e| e.built).cloned().and_then(EdgeData::built_view);
        let after = self.edge_built[id as usize].then(|| self.edge_data(id)).flatten().and_then(EdgeData::built_view);
        if before != after {
            self.touch.built_edges.push(id);
        }
        Ok(old)
    }

    /// T-3141: a one-way rail circle whose trains turn back at one stop, and nowhere else (a branch off the
    /// loop), started at that stop: a balloon, so they turn there as at an end of the line rather than
    /// reversing partway. The same stops in the same order round the lap, and the same path. None for
    /// any other line.
    pub fn branch_end(&self, d: &LineData) -> Option<(Vec<u32>, Vec<PathEntry>)> {
        let (stops, path) = (&d.stops, &d.path);
        if !d.one_way || d.bus.is_some() || d.ferry.is_some() || d.balloon() || !stops_closed(stops) || path.is_empty() || self.turns_back(*path.last().unwrap(), path[0]) {
            return None;
        }
        let [k] = self.path_reversals(path)[..] else { return None };
        let sn = self.stop_nodes_for(path, stops);
        let at = match_stops(&sn.nodes, stops, &[sn.at[k]])?;
        let i = at.iter().position(|&a| a == sn.at[k])?;
        let n = stops.len();
        if i == 0 || i == n - 1 {
            return None;
        }
        let mut s: Vec<u32> = stops[i..n - 1].iter().chain(&stops[..i]).copied().collect();
        s.push(stops[i]);
        let p: Vec<PathEntry> = path[k..].iter().chain(&path[..k]).copied().collect();
        Some((s, p))
    }

    pub fn set_line(&mut self, id: u32, data: Option<LineData>) -> Result<Option<LineData>, Issue> {
        self.set_line_with_service(id, data, false)
    }

    pub(crate) fn set_line_with_service(&mut self, id: u32, mut data: Option<LineData>, running: bool) -> Result<Option<LineData>, Issue> {
        let old = self.line_data(id);
        if let Some(d) = &mut data {
            if d.bus.is_none() && d.ferry.is_none() {
                // Populate `runs` via `autofill` if a legacy test/builder sets `stops` without touching `runs`.
                let hint = crate::track::runs::PathHint::Search(super::View::Planned.with_pick(d.pick));
                if old.is_none() && !d.stops.is_empty() {
                    let empty = d.circuit.runs()[0].is_empty() && d.circuit.runs()[1].is_empty();
                    let stale_clone = !d.exact
                        && !crate::track::runs::any_pinned(d.circuit.runs())
                        && d.circuit.runs()[0].iter().map(|s| s.serves).ne(d.stops.iter().copied());
                    if empty || stale_clone {
                        d.circuit.set_runs(self, crate::track::runs::autofill(self, &[vec![], vec![]], &d.stops, d.one_way, hint));
                    }
                } else if let Some(o) = &old {
                    if d.circuit.runs() == o.circuit.runs() && d.stops != o.stops {
                        d.circuit.set_runs(self, crate::track::runs::autofill(self, d.circuit.runs(), &d.stops, d.one_way, hint));
                    }
                }
                d.sync_stops(self);
                self.store_type(d, old.as_ref());
                if d.exact {
                    crate::track::runs::fill_exact_blanks(self, &mut d.circuit);
                }
                if let Some(circuit) = self.passing_order(d) {
                    d.circuit = circuit;
                }
            }
        }
        self.write_line_with_service(id, data, old, running)
    }

    /// Put a stored line back verbatim without re-deriving `runs` or `stops` (R102).
    pub(crate) fn put_line_with_service(&mut self, id: u32, data: Option<LineData>, running: bool) -> Result<Option<LineData>, Issue> {
        let old = self.line_data(id);
        self.write_line_with_service(id, data, old, running)
    }

    fn write_line_with_service(&mut self, id: u32, mut data: Option<LineData>, old: Option<LineData>, running: bool) -> Result<Option<LineData>, Issue> {
        if let Some(r) = data.as_mut().and_then(|d| d.bus.as_mut()) {
            r.assign_marks(&mut self.stop_names);
        }
        let before = old.clone().and_then(|d| d.built_view(self, id, running));
        // T-4249: a bus route as other bus lines' stops read it (`bus::plan_by`'s crossings), as it was and as it is
        let (was, now) = (old.as_ref().and_then(|o| o.bus.as_ref()), data.as_ref().and_then(|d| d.bus.as_ref()));
        let routes: Vec<Vec<[f64; 2]>> = if was != now { [was, now].into_iter().flatten().map(|r| r.points.clone()).collect() } else { vec![] };
        match data {
            Some(mut d) => {
                let is_rail = d.bus.is_none() && d.ferry.is_none();
                let kind = if is_rail && stops_closed(&d.stops) { d.loop_kind } else { LoopKind::None };
                if is_rail && super::line_runs_once(&d) {
                    d.circuit.update_runs(self, |runs| runs[1].clear());
                    d.back = None;
                }
                if d.tph.iter().chain(&d.x.tph).any(|t| !t.is_finite() || *t < 0.0) || (d.rows != 0 && !(ROWS_MIN..=ROWS_MAX).contains(&(d.rows as usize))) {
                    return Err(Issue::LineSchedule { line: id });
                }
                let keeps_rates = old.as_ref().is_some_and(|o| o.same_service(&d));
                self.claim_line(id);
                let i = id as usize;
                let old_back = old.as_ref().and_then(|o| o.back.clone());
                self.line_back[i] = if is_rail { d.back } else { None };
                if old_back != self.line_back[i] {
                    self.touch.backs.push(id);
                }
                let built = d.bus.as_ref().map(|r| r.built).or(d.ferry.as_ref().map(|r| r.built)).unwrap_or(true);
                self.line_day[i] = self.day_for(built, d.day, old.as_ref().map_or(0, |o| o.day));
                self.line_alive[i] = true;
                self.line_name[i] = d.name;
                self.line_symbol[i] = d.symbol;
                self.line_colour[i] = d.colour;
                let is_exact = d.exact && is_rail;
                let all: Vec<u32> = if is_rail { crate::track::runs::all_nodes(d.circuit.runs()) } else { d.stops.clone() };
                self.line_stops[i] = self.stops.replace(self.line_stops[i], &d.stops);
                self.line_path[i] = self.paths.replace(self.line_path[i], &d.path);
                self.line_trains[i] = d.trains;
                self.line_auto[i] = d.auto.filter(|_| d.trains.is_some());
                self.line_rows[i] = d.rows;
                self.line_x[i] = d.x;
                self.line_cars[i] = d.cars;
                self.line_pick[i] = d.pick;
                self.line_exact[i] = is_exact;
                self.line_circuit[i] = if is_rail { d.circuit } else { Default::default() };
                self.line_kind[i] = kind; // (`write_line_views` reads it)
                self.line_xo_drops[i] = if !is_rail { vec![] } else { d.xo_drops };
                self.line_xo_taken[i] = if !is_rail { vec![] } else { d.xo_taken };
                self.line_only[i] = if d.ferry.is_some() {
                    vec![]
                } else if d.bus.is_some() {
                    d.only.iter().copied().filter(|x| super::only_valid(x.1) && !crate::track::bus::is_stop_id(x.0)).collect()
                } else {
                    d.only.iter().copied().filter(|x| super::only_valid(x.1) && all.contains(&x.0)).collect()
                };
                self.line_one_way[i] = d.one_way;
                if is_rail {
                    self.write_line_views(i, true);
                } else {
                    self.line_ones[i].clear();
                    self.line_plats[i].clear();
                    self.line_beside[i] = false;
                }
                self.line_limit[i] = d.limit;
                self.line_fare_dist[i] = d.fare_dist;
                self.line_weekend[i] = d.weekend;
                self.line_bus[i] = d.bus;
                if let Some(r) = self.line_bus[i].as_mut() {
                    r.only.retain(|x| super::only_valid(x.1));
                }
                if self.line_bus[i].as_ref().is_some_and(|r| r.first_off && !crate::track::bus::first_off_ok(self, id, r)) {
                    self.line_bus[i].as_mut().unwrap().first_off = false;
                }
                self.line_ferry[i] = d.ferry;
                // after its kind and twin, which decide its rows (`rows`)
                // a settle or a save sets a line's slots one by one, which the rows they read back as would flatten
                if !keeps_rates {
                    self.line_tph[i] = self.places_in(i, places(d.tph, d.x.tph), 0.0);
                }
                self.line_group[i] = d.group;
                self.line_group_name[i] = if d.group == 0 { String::new() } else { d.group_name };
                self.line_group_look[i] = if d.group == 0 { GroupLook::default() } else { d.group_look };
                self.line_group_outer[i] = if d.group == 0 { vec![] } else { d.outer };
            }
            None => {
                if old.is_none() {
                    return Ok(None);
                }
                let i = id as usize;
                self.line_alive[i] = false;
                self.line_day[i] = 0;
                self.line_exact[i] = false;
                self.line_circuit[i] = Default::default();
                self.line_xo_drops[i].clear();
                self.line_xo_taken[i].clear();
                self.line_ones[i].clear();
                self.line_plats[i].clear();
                self.line_beside[i] = false;
                self.line_only[i].clear();
                if self.line_back[i].take().is_some() {
                    self.touch.backs.push(id);
                }
                self.line_one_way[i] = false;
                self.line_kind[i] = LoopKind::None;
                self.line_limit[i] = 0;
                self.line_fare_dist[i] = false;
                self.line_weekend[i] = Weekend::default();
                self.set_autospace(i, false);
                self.set_daily(i, None);
                if i < self.line_end_k.len() {
                    self.line_end_k[i] = [None; SLOTS];
                }
                self.line_rows[i] = 0;
                self.line_x[i] = Extra::default();
                self.line_bus[i] = None;
                self.line_ferry[i] = None;
                self.line_group[i] = 0;
                self.line_group_look[i] = GroupLook::default();
                self.line_group_outer[i].clear();
                self.stops.free(self.line_stops[i]);
                self.paths.free(self.line_path[i]);
                self.line_stops[i] = Span::default();
                self.line_path[i] = Span::default();
            }
        }
        let now = self.line_data(id);
        if now.as_ref().is_some_and(|d| old.as_ref().is_none_or(|o| !o.same_route(d))) {
            self.touch.route_lines.push(id);
        }
        if before != now.and_then(|d| d.built_view(self, id, running)) {
            self.touch.built_lines.push(id);
        }
        self.touch.lines.push(id);
        self.touch.bus_routes.extend(routes);
        self.touch.paths_changed = true;
        Ok(old)
    }

    /// A line's trains per hour as the settle starts from them (the counts' rates follow).
    pub fn set_tph(&mut self, id: u32, tph: [f32; 3]) -> Result<[f32; 3], Issue> {
        if !self.line_ok(id) {
            return Err(Issue::NoSuchLine { line: id });
        }
        if tph.iter().any(|t| !t.is_finite() || *t < 0.0) {
            return Err(Issue::LineSchedule { line: id });
        }
        let old = self.rows_of(self.line_tph[id as usize]);
        // T-3542: a line of four or five rows keeps its midday and afternoon rates
        let x = self.extra_of(self.line_tph[id as usize]);
        self.line_tph[id as usize] = self.places_in(id as usize, places(tph, x), 0.0);
        self.touch.schedules.push(id);
        Ok(old)
    }

    /// T-625: switch a line between a hand-set count and a headway per level, with the counts it
    /// starts from. Returns the line's previous headways and counts.
    pub fn set_auto(&mut self, id: u32, auto: Option<[u32; 3]>, trains: Option<[u32; 3]>) -> Result<(Option<[u32; 3]>, Option<[u32; 3]>), Issue> {
        if !self.line_ok(id) {
            return Err(Issue::NoSuchLine { line: id });
        }
        let old = (self.line_auto[id as usize], self.line_trains[id as usize]);
        self.line_trains[id as usize] = trains;
        self.line_auto[id as usize] = auto.filter(|_| trains.is_some());
        self.touch.schedules.push(id);
        Ok(old)
    }

    /// T-3521: a line's weekend trains (`LineData::weekend`); returns the old setting.
    pub fn set_weekend(&mut self, id: u32, weekend: Weekend) -> Result<Weekend, Issue> {
        if !self.line_ok(id) {
            return Err(Issue::NoSuchLine { line: id });
        }
        let old = std::mem::replace(&mut self.line_weekend[id as usize], weekend);
        self.touch.weekend.push(id);
        Ok(old)
    }

    /// T-3542: the rows the game's lines set (`line` None: 3 to 5) or line `line`'s own (0 for the
    /// game's); returns the old setting. Every line it moves is rescheduled.
    pub fn set_rows(&mut self, line: Option<u32>, rows: u8) -> Result<u8, Issue> {
        let ok = |r: u8| (ROWS_MIN..=ROWS_MAX).contains(&(r as usize));
        let old = match line {
            None if ok(rows) => std::mem::replace(&mut self.rows_default, rows),
            Some(id) if self.line_ok(id) && (rows == 0 || ok(rows)) => std::mem::replace(&mut self.line_rows[id as usize], rows),
            Some(id) if !self.line_ok(id) => return Err(Issue::NoSuchLine { line: id }),
            _ => return Err(Issue::LineSchedule { line: line.unwrap_or(u32::MAX) }),
        };
        let moved: Vec<u32> = (0..self.line_count() as u32).filter(|&l| self.line_ok(l) && match line {
            None => true,
            Some(id) => l == id,
        }).collect();
        self.touch.schedules.extend(moved);
        Ok(old)
    }

    /// T-3542: a line's midday and afternoon rows (`LineData::x`); returns the old ones.
    pub fn set_extra(&mut self, id: u32, x: Extra) -> Result<Extra, Issue> {
        if !self.line_ok(id) {
            return Err(Issue::NoSuchLine { line: id });
        }
        if x.tph.iter().any(|t| !t.is_finite() || *t < 0.0) {
            return Err(Issue::LineSchedule { line: id });
        }
        let old = std::mem::replace(&mut self.line_x[id as usize], x);
        self.touch.schedules.push(id);
        self.touch.weekend.push(id);
        Ok(old)
    }

    pub fn set_water_mask(&mut self, mask: Box<dyn WaterMask>) {
        self.water_mask = mask;
        self.mask_epoch = self.mask_epoch.wrapping_add(1);
        for e in 0..self.edge_count() as u32 {
            if self.edge_ok(e) {
                self.touch.edges.push(e);
            }
        }
    }

    /// A water mask that adds water only inside `b` (`[xmin, ymin, xmax, ymax]`) to the one in
    /// use: only the edges reaching into `b` have their water and price worked out again, as
    /// `derive` does (T-1039: deriving the whole network for each zone's mask took 100 ms and more
    /// a mask with long track drawn). Nothing else an edge derives depends on water.
    pub fn add_water(&mut self, mask: Box<dyn WaterMask>, b: [f64; 4]) {
        self.water_mask = mask;
        self.mask_epoch = self.mask_epoch.wrapping_add(1);
        self.rework_ground(b, Ground::Water);
    }

    /// T-1270, T-2901: a terrain block added to those in use, its bounds `b` in the network frame: only
    /// the edges reaching into `b` have their terrain and price worked out again, as for water. Nothing
    /// but the price depends on terrain.
    pub fn add_terrain(&mut self, grid: std::sync::Arc<cost::ClassGrid>, b: [f64; 4]) {
        self.terrain.add(grid);
        self.rework_ground(b, Ground::Terrain);
    }

    /// A terrain block taken out of those in use, unless an edge reaches into its bounds `b`: such a
    /// block's cells price that edge at its next re-derive (T-2901).
    pub fn drop_terrain(&mut self, key: i32, b: [f64; 4]) -> bool {
        let reaches = (0..self.edge_count() as u32).any(|e| {
            self.edge_ok(e) && self.pieces.get(self.edge_pieces[e as usize]).iter().any(|p| { let q = p.bbox(); q[0] <= b[2] && q[2] >= b[0] && q[1] <= b[3] && q[3] >= b[1] })
        });
        if !reaches {
            self.terrain.remove(key);
        }
        !reaches
    }

    pub fn terrain_blocks_under(&self) -> Vec<i32> {
        self.terrain_blocks_for(0..self.edge_count() as u32).into_iter().filter(|k| self.terrain.listed(*k)).collect()
    }

    // A build can ask before the terrain index arrives. Filter against it only after the download.
    pub(crate) fn terrain_blocks_for(&self, edges: impl Iterator<Item = u32>) -> Vec<i32> {
        let mut seen = std::collections::HashSet::new();
        let frame = self.frame;
        for e in edges {
            if !self.edge_ok(e) { continue; }
            let i = e as usize;
            let pieces = self.pieces.get(self.edge_pieces[i]);
            cost::terrain_blocks(self.edge_len[i], |s| { let (x, y, _) = geom::pos_at(pieces, s); frame.to_lonlat(x, y) }, &mut seen);
        }
        let mut out: Vec<i32> = seen.into_iter().collect();
        out.sort_unstable();
        out
    }

    /// T-1929: a road tile added to those in use (`roads::Roads::key`), its bounds `b` in the
    /// network frame. T-2230: each crossing is found in one tile, so only the new tile's are looked
    /// for, on the stretches of the edges near `b` (the grid's), and added to those each edge had; an
    /// edge with none new keeps its price. Only prices change, which no line's rows hold, so
    /// `repriced` is left alone. (Every edge worked out again took 2-11 ms a tile on New York's real save.)
    pub fn add_roads(&mut self, key: u32, tile: std::sync::Arc<roads::RoadTile>, b: [f64; 4]) {
        self.roads.tiles.insert(key, tile.clone());
        let (tx, ty) = (key / roads::TILES, key % roads::TILES);
        let frame = self.frame;
        let edges = self.grid.in_box(b).unwrap_or_else(|| (0..self.edge_count() as u32).collect());
        let mut cross = vec![];
        for e in edges {
            let i = e as usize;
            // (as `derive`: a crossover's price has no crossings, and track off the ground keeps none)
            if !self.edge_ok(e) || self.edge_kind[i].spec().on_sight || roads::off_ground(self.verts.get(self.edge_vert[i])) {
                continue;
            }
            let pieces = self.pieces.get(self.edge_pieces[i]);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in pieces {
                let q = p.bbox();
                if q[0] <= b[2] && q[2] >= b[0] && q[1] <= b[3] && q[3] >= b[1] {
                    lo = lo.min(p.s0);
                    hi = hi.max(p.s0 + p.len);
                }
            }
            cross.clear();
            roads::crossings_in_tile(self.edge_len[i], lo, hi, |s| { let (x, y, _) = geom::pos_at(pieces, s); frame.to_lonlat(x, y) }, &tile, tx, ty, &mut cross);
            if cross.is_empty() {
                continue;
            }
            let mut all = self.road_spans.get(self.edge_roads[i]).to_vec();
            all.extend_from_slice(&cross);
            all.sort_by(|x, y| x[0].total_cmp(&y[0]));
            self.edge_roads[i] = self.road_spans.replace(self.edge_roads[i], &all);
            let price = self.edge_price(i, self.verts.get(self.edge_vert[i]), self.water.get(self.edge_water[i]), self.terrain_spans.get(self.edge_terrain[i]), self.road_spans.get(self.edge_roads[i]));
            if price.to_bits() != self.edge_cost[i].to_bits() {
                self.priced.push(e);
            }
            self.edge_cost[i] = price;
        }
    }

    /// Work out again the water or the terrain, and the price, of the edges reaching into `b`.
    pub(super) fn rework_ground(&mut self, b: [f64; 4], what: Ground) {
        let frame = self.frame;
        for e in 0..self.edge_count() as u32 {
            let i = e as usize;
            if !self.edge_ok(e) {
                continue;
            }
            let pieces = self.pieces.get(self.edge_pieces[i]);
            if !pieces.iter().any(|p| { let q = p.bbox(); q[0] <= b[2] && q[2] >= b[0] && q[1] <= b[3] && q[3] >= b[1] }) {
                continue;
            }
            let pieces = pieces.to_vec();
            match what {
                Ground::Water => {
                    let mut wet = vec![];
                    cost::water_spans(self.edge_len[i], |s| { let (x, y, _) = geom::pos_at(&pieces, s); (x, y) }, self.water_mask.as_ref(), &mut wet);
                    self.edge_water[i] = self.water.replace(self.edge_water[i], &wet);
                }
                Ground::Terrain => {
                    let mut ground = vec![];
                    cost::terrain_spans(self.edge_len[i], |s| { let (x, y, _) = geom::pos_at(&pieces, s); frame.to_lonlat(x, y) }, &self.terrain, &mut ground);
                    self.edge_terrain[i] = self.terrain_spans.replace(self.edge_terrain[i], &ground);
                }
            }
            let price = self.edge_price(i, self.verts.get(self.edge_vert[i]), self.water.get(self.edge_water[i]), self.terrain_spans.get(self.edge_terrain[i]), self.road_spans.get(self.edge_roads[i]));
            // a line's row holds its longest water stretch and no price, so only water has every line read again
            self.repriced |= matches!(what, Ground::Water) && (price - self.edge_cost[i]).abs() > 1e-9;
            if price.to_bits() != self.edge_cost[i].to_bits() {
                self.priced.push(e);
            }
            self.edge_cost[i] = price;
        }
    }

    /// An edge's price from its derived parts: a crossover's switches, else its track and the roads
    /// it crosses at ground level (T-1929).
    pub(super) fn edge_price(&self, i: usize, vert: &[[f64; 2]], wet: &[[f64; 2]], terrain: &[[f64; 3]], cross: &[[f64; 2]]) -> f64 {
        cost::track_cost_kinds(self.edge_len[i], vert, wet, terrain, self.track_shares(i as u32, Priced::All)) + roads::charge(vert, cross).1
    }
}

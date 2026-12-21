//! Blueprint and built costs.

use super::*;

const QUANTITY_EPSILON: f64 = 1e-6;

enum Built {
    Edge(usize, f64),
    Station(usize, f64, f64),
    Junction(usize, f64),
    Crossing(Lv, bool, f64),
    Passage(f64),
    Buses(f64, f64),
}

/// Only the Construct all trial keeps line items from the two built-value passes.
#[derive(Default)]
pub(crate) struct ConstructionBill {
    rows: Rows,
    edges: Vec<f64>,
    stations: Vec<Option<(f64, bool)>>,
    replaced: Vec<u32>,
    moved_edges: Vec<u32>,
    moved_junctions: Vec<u32>,
    ferries: Vec<u32>,
    moves: usize,
}

impl ConstructionBill {
    pub(crate) fn new(moves: usize, ferries: Vec<u32>) -> Self {
        Self { moves, ferries, ..Self::default() }
    }

    pub(crate) fn set_moved(&mut self, edges: &[u32], junctions: &[u32]) {
        self.moved_edges.extend_from_slice(edges);
        self.moved_junctions.extend_from_slice(junctions);
    }

    pub(crate) fn tally(&mut self, net: &Network, after: bool) -> (f64, f64) {
        if !after {
            self.edges.resize(net.edge_count(), 0.0);
            self.stations.resize(net.node_count(), None);
        } else {
            for &l in &self.ferries {
                self.rows.plain(14, net.ferry_m(l), 0.0);
            }
        }
        let sign = if after { 1.0 } else { -1.0 };
        let rows = &mut self.rows;
        let res = net.tally(|item| match item {
            Built::Edge(i, price) if !after => {
                if !self.moved_edges.contains(&(i as u32)) {
                    self.edges[i] = price;
                }
            }
            Built::Edge(i, price) => {
                let old = self.edges.get(i).copied().unwrap_or_default();
                if price != old {
                    let e = i as u32;
                    rows.track(net, e, net.built_share(e), false, 1.0);
                    if old != 0.0 { self.replaced.push(e); }
                }
            }
            Built::Station(n, price, upgrades) if !after => self.stations[n] = Some((price + upgrades, net.plan_row(n))),
            Built::Station(n, price, upgrades) => {
                if let Some((old, held)) = self.stations.get(n).copied().flatten() {
                    let change = price + upgrades - old;
                    if change != 0.0 || held {
                        rows.add(8, net.node_level[n], 0, net.node_is_wet(n), 0, 1.0, change);
                    }
                } else {
                    rows.station(net, n, price, upgrades, true);
                }
            }
            Built::Junction(n, price) => {
                if after || !self.moved_junctions.contains(&(n as u32)) {
                    rows.junction(net, n, price, sign);
                }
            }
            Built::Crossing(level, wet, price) => rows.add(4, level, 0, wet, 0, sign, sign * price),
            Built::Passage(price) => rows.plain(9, sign, sign * price),
            Built::Buses(routes, lanes) => {
                rows.plain(10, sign * routes * 1000.0 / BUS_ROUTE_COST_PER_KM, sign * routes);
                rows.plain(16, sign * lanes * 1000.0 / BRT_COST_PER_KM, sign * lanes);
            }
        });
        if after {
            for (i, &old) in self.edges.iter().enumerate() {
                if old != 0.0 && (!net.edge_alive[i] || !net.edge_built[i]) {
                    self.replaced.push(i as u32);
                }
            }
        }
        res
    }

    pub(crate) fn move_charge(&mut self, mp_add: f64) {
        if self.moves > 0 { self.rows.plain(18, self.moves as f64, mp_add); }
    }

    pub(crate) fn held(&mut self, net: &Network, n: usize, amount: f64) {
        self.rows.add(8, net.node_level[n], 0, net.node_is_wet(n), 0, 0.0, amount);
    }

    pub(crate) fn finish(mut self, before: &Network, trial: &crate::track::world::EditResult) -> Vec<f64> {
        // The restored geometry lets us subtract only pieces the trial repriced.
        for e in self.replaced {
            self.rows.track(before, e, before.built_share(e), false, -1.0);
        }
        self.rows.0.retain(|_, (qty, cost)| qty.abs() > QUANTITY_EPSILON || cost.abs() > crate::track::world::EditResult::CHARGE_EPSILON);
        let total = self.rows.0.values().map(|r| r.1).sum::<f64>();
        // Check the itemization independently, before applying the batch floor or accounting for summation order.
        debug_assert!((trial.rise - total).abs() < 1e-8 + 1e-12 * trial.built_after, "trial {} vs rows {total}", trial.rise);
        // The batch never pays cash back. Only credits can be limited by that floor.
        let mut excess = trial.charge - total;
        if trial.charge == 0.0 && excess > 0.0 {
            for (_, price) in self.rows.0.values_mut().filter(|r| r.1 < 0.0) {
                let limited = excess.min(-*price);
                *price += limited;
                excess -= limited;
            }
        }
        // The same prices were summed in network order for the debit.
        if let Some((_, price)) = self.rows.0.values_mut().max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())) {
            *price += excess;
        }
        self.rows.packed()
    }
}

#[derive(Default)]
struct Rows(std::collections::BTreeMap<(u8, i8, u8, bool, u8), (f64, f64)>);

impl Rows {
    fn add(&mut self, kind: u8, level: Lv, tracks: u8, wet: bool, class: u8, qty: f64, cost: f64) {
        let r = self.0.entry((kind, level.whole(), tracks, wet, class)).or_default();
        r.0 += qty;
        r.1 += cost;
    }

    fn plain(&mut self, kind: u8, qty: f64, cost: f64) {
        self.add(kind, Lv::GROUND, 0, false, 0, qty, cost);
    }

    // Extra tracks share the original road crossings.
    fn track(&mut self, net: &Network, e: u32, share: f64, extra: bool, sign: f64) {
        let i = e as usize;
        let kind = net.edge_kind[i];
        let (double, single) = kind.spec().quote_rows;
        let row = if net.edge_tracks[i] == 1 { single } else { double };
        cost::track_cost_parts_s(net.edge_len[i], net.edge_vert(e), net.edge_water(e), net.edge_terrain(e), share, kind, |level, wet, _, class, m, c| {
            let class = if level.blend(|l| cost::terrain_surcharge(l, class)) == 0.0 { 0 } else { class };
            // Adding tracks buys a share along the full length of the existing piece.
            let qty = if sign < 0.0 && net.edge_planned(e) { 0.0 } else { sign * m };
            self.add(0, level, row, wet, class, qty, sign * c);
        });
        if !extra {
            let (n, c) = roads::charge(net.edge_vert(e), net.edge_roads(e));
            if n > 0.0 { self.plain(7, sign * n, sign * c); }
        }
    }

    fn station(&mut self, net: &Network, n: usize, price: f64, upgrades: f64, built: bool) {
        let id = n as u32;
        let level = net.node_level[n];
        let port = net.station_berth(id).is_some();
        let wet = !net.trackless(id) && net.node_is_wet(n);
        if port {
            self.plain(12, 1.0, price);
        } else if net.station_road(id).is_some() {
            self.plain(17, 1.0, price);
        } else {
            let tracks = net.priced_tracks(n, net.station_tracks(id), built);
            self.add(1, level, tracks, wet, 0, 1.0, price);
        }
        let ups = net.station_upgrades(id);
        if ups != 0 {
            self.add(8, level, 0, wet, 0, if port { 1.0 } else { ups.count_ones() as f64 }, upgrades);
        }
    }

    fn junction(&mut self, net: &Network, n: usize, price: f64, sign: f64) {
        let (level, wet) = (net.node_level[n], net.node_is_wet(n));
        let base = cost::junction_cost(level, false, wet);
        self.add(2, level, 0, wet, 0, sign, sign * base);
        if net.node_flying[n] {
            self.add(3, level, 0, wet, 0, sign, sign * (price - base));
        }
    }

    fn packed(self) -> Vec<f64> {
        self.0.into_iter().flat_map(|((kind, level, tracks, wet, class), (qty, cost))|
            [kind as f64, level as f64, tracks as f64, wet as u8 as f64, class as f64, qty, cost]).collect()
    }
}

impl Network {
    /// Standalone prices for a refused batch. A successful Construct uses its trial's built values.
    pub fn blueprint_cost_items(&self) -> Vec<f64> {
        let mut rows = Rows::default();
        for e in self.blueprint_edges() {
            let extra = self.edge_built[e as usize];
            let share = self.edge_share(e) - if extra { self.built_share(e) } else { 0.0 };
            rows.track(self, e, share, extra, 1.0);
        }
        for n in 0..self.node_count() {
            if !self.node_alive[n] { continue; }
            let id = n as u32;
            let wet = || self.node_is_wet(n);
            if self.platform_len(id) > 0 {
                if self.station_built(id) {
                    let owed = self.station_price_owed(n, wet);
                    if owed > 1e-9 || self.plan_row(n) {
                        rows.add(8, self.node_level[n], 0, wet(), 0, 1.0, owed);
                    }
                } else if !self.station_off(id) {
                    rows.station(self, n, self.station_price(n, wet), self.upgrades_cost(n), false);
                }
            }
            if self.built_ports(id) < 3 && self.priced_ends(id, |e| self.edge_built[e] || !self.edge_off[e]) >= 3 {
                rows.junction(self, n, cost::junction_cost(self.node_level[n], self.node_flying[n], wet()), 1.0);
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                let (e1, e2) = (x.e1 as usize, x.e2 as usize);
                if (!self.edge_built[e1] || !self.edge_built[e2]) && !self.edge_off[e1] && !self.edge_off[e2] {
                    let wet = self.water_mask.is_water(x.x, x.y);
                    rows.add(4, level, 0, wet, 0, 1.0, cost::crossing_cost(level, wet));
                }
            }
        }
        for ([a, b], price) in self.passages() {
            let ready = |n| self.station_built(n) || !self.station_off(n);
            if !(self.station_built(a) && self.station_built(b)) && ready(a) && ready(b) {
                rows.plain(9, 1.0, price);
            }
        }
        for l in self.bus_lines() {
            if self.line_bus[l as usize].as_ref().is_some_and(|r| !r.built) {
                let m = self.bus_road_m(l);
                rows.plain(10, m, m / 1000.0 * BUS_ROUTE_COST_PER_KM);
            }
        }
        let all = if self.busway_planned() { self.with_busways_planned(|| self.brt_lane_m(false)) } else { self.brt_lane_m(false) };
        let town = all - self.brt_lane_m(true);
        if town.abs() > QUANTITY_EPSILON {
            rows.plain(16, town, town / 1000.0 * BRT_COST_PER_KM);
        }
        for l in self.ferry_lines() {
            if self.line_ferry[l as usize].as_ref().is_some_and(|r| !r.built) {
                rows.plain(14, self.ferry_m(l), 0.0);
            }
        }
        rows.packed()
    }

    /// T-2269: the blueprint's track, stations, junctions, flat crossings and passages priced one by
    /// one, switched-off ones too, for the Build tab's breakdown by stretch. Five numbers a row: kind
    /// (0 a piece of track, 1 a station or port with its upgrades, 2 a junction with any flyover, 3 a
    /// flat crossing, 4 a passage), two ids (a crossing's two edges, a passage's two stations, else
    /// the edge or node twice), US$M, and 1 when `blueprint_cost_items` counts it (the same tests).
    pub fn blueprint_piece_costs(&self) -> Vec<f64> {
        let mut out = vec![];
        let mut row = |kind: u8, a: usize, b: usize, cost: f64, on: bool| out.extend([kind as f64, a as f64, b as f64, cost, on as u8 as f64]);
        for e in 0..self.edge_count() {
            if self.edge_alive[e] && !self.edge_built[e] {
                row(0, e, e, self.edge_cost[e], !self.edge_off[e]);
            } else if self.edge_planned(e as u32) {
                row(0, e, e, self.planned_cost(e as u32), true);
            }
        }
        for n in 0..self.node_count() {
            if !self.node_alive[n] { continue; }
            let is_wet = || self.node_is_wet(n);
            let level = self.node_level[n];
            if self.platform_len(n as u32) > 0 && !self.station_built(n as u32) {
                row(1, n, n, self.station_price(n, is_wet) + self.upgrades_cost(n), !self.station_off(n as u32));
            } else if self.platform_len(n as u32) > 0 {
                // T-4668: and a constructed one's price still owed beside a track in the blueprint (T-4829: or its held sides)
                let owed = self.station_price_owed(n, &is_wet);
                if owed > 1e-9 || self.plan_row(n) {
                    row(1, n, n, owed, true);
                }
            }
            let nn = n as u32;
            if self.priced_ends(nn, |_| true) >= 3 && self.priced_ends(nn, |e| self.edge_built[e]) < 3 {
                let on = self.priced_ends(nn, |e| self.edge_built[e] || !self.edge_off[e]) >= 3;
                row(2, n, n, cost::junction_cost(level, self.node_flying[n], is_wet()), on);
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                let (e1, e2) = (x.e1 as usize, x.e2 as usize);
                if !self.edge_built[e1] || !self.edge_built[e2] {
                    let wet = self.water_mask.is_water(x.x, x.y);
                    row(3, e1, e2, cost::crossing_cost(level, wet), !self.edge_off[e1] && !self.edge_off[e2]);
                }
            }
        }
        for ([a, b], price) in self.passages() {
            let (a, b) = (a as usize, b as usize);
            if !(self.station_built(a as u32) && self.station_built(b as u32)) {
                let ready = |n: usize| self.station_built(n as u32) || !self.station_off(n as u32);
                row(4, a, b, price, ready(a) && ready(b));
            }
        }
        out
    }

    /// T-4542: about what an express pair of `kind` adds to the blueprint, US$M, without laying it (Double up's price on
    /// the selection bar): each of its pieces (`shapes`, vertices end to end as `edge_vertices` will give them) fitted
    /// and priced as a new piece of double track is, and each flat crossing on the pieces it runs beside (`beside`) once
    /// more. The lie: the pair crosses at grade what they cross, and nothing else.
    pub fn pair_price(&self, shapes: &[Vec<Pi>], beside: &[u32], kind: TrackKind) -> f64 {
        let mut c = 0.0;
        for v in shapes {
            let f = geom::with_ramps(geom::Ramps::of(0, kind), || self.fit(v));
            let (wet, ground, cross) = self.ground_along(&f, !kind.spec().on_sight);
            c += cost::track_cost_t(f.len, &f.vert, &wet, &ground, 2, kind) + roads::charge(&f.vert, &cross).1;
        }
        let mut on = beside.to_vec();
        on.sort_unstable();
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                if on.binary_search(&x.e1).is_ok() || on.binary_search(&x.e2).is_ok() {
                    c += cost::crossing_cost(level, self.water_mask.is_water(x.x, x.y));
                }
            }
        }
        c
    }

    /// Build cost of everything standing, US$M.
    pub fn total_cost(&self) -> f64 {
        let mut c = 0.0;
        for e in 0..self.edge_count() {
            if self.edge_alive[e] {
                c += self.edge_cost[e];
            }
        }
        for n in 0..self.node_count() {
            if !self.node_alive[n] {
                continue;
            }
            let wet = || self.water_mask.is_water(self.node_x[n], self.node_y[n]);
            if self.platform_len(n as u32) > 0 {
                c += self.station_price(n, wet);
                c += self.upgrades_cost(n);
            }
            if self.priced_ends(n as u32, |_| true) >= 3 {
                c += cost::junction_cost(self.node_level[n], self.node_flying[n], wet());
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                {
                    c += cost::crossing_cost(level, self.water_mask.is_water(x.x, x.y));
                }
            }
        }
        c + self.passages_cost(false) + self.bus_cost(false) + super::building::value(self)
    }

    /// `(total_cost(), built_cost())` in one pass: the same sums in the same order, so equal to the
    /// bit, with a station priced once and the water under a node asked of the mask only when the
    /// node or the mask is new (`node_is_wet`; `total_cost` and `built_cost` ask every time, and the
    /// rows check compares them with this) (T-1540).
    pub fn total_and_built_cost(&self) -> (f64, f64) {
        self.tally(|_| {})
    }

    fn tally(&self, mut item: impl FnMut(Built)) -> (f64, f64) {
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::TotalCost);
        let (mut t, mut b) = (0.0, 0.0);
        for e in 0..self.edge_count() {
            if self.edge_alive[e] {
                t += self.edge_cost[e];
                if self.edge_built[e] {
                    let price = self.built_edge_cost(e as u32);
                    b += price;
                    item(Built::Edge(e, price));
                }
            }
        }
        for n in 0..self.node_count() {
            if !self.node_alive[n] {
                continue;
            }
            let wet = || self.node_is_wet(n);
            if self.platform_len(n as u32) > 0 {
                let station = self.station_price(n, wet);
                let upgrades = self.upgrades_cost(n);
                t += station;
                t += upgrades;
                if self.station_built(n as u32) {
                    let price = self.station_price_built(n, wet);
                    b += price;
                    b += upgrades;
                    item(Built::Station(n, price, upgrades));
                }
            }
            let (all, built) = (self.priced_ends(n as u32, |_| true) >= 3, self.priced_ends(n as u32, |e| self.edge_built[e]) >= 3);
            if all || built {
                let junction = cost::junction_cost(self.node_level[n], self.node_flying[n], wet());
                if all {
                    t += junction;
                }
                if built {
                    b += junction;
                    item(Built::Junction(n, junction));
                }
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                {
                    let wet = self.water_mask.is_water(x.x, x.y);
                    let price = cost::crossing_cost(level, wet);
                    t += price;
                    if self.edge_built[x.e1 as usize] && self.edge_built[x.e2 as usize] {
                        b += price;
                        item(Built::Crossing(level, wet, price));
                    }
                }
            }
        }
        let halls = super::building::value(self);
        let passages = self.passage_prices(true).inspect(|&price| item(Built::Passage(price))).sum::<f64>();
        let (routes, lanes) = self.bus_cost_parts(true, &|l| self.bus_road_m(l));
        item(Built::Buses(routes, lanes));
        (t + self.passages_cost(false) + self.bus_cost(false) + halls, b + passages + (routes + lanes) + halls)
    }

    /// Cost contribution `(total, built)` of the sorted, deduplicated `edges` and `nodes` plus all flat crossings.
    /// Used by `trial` / `trial_light` to price track/station edits in O(touched) instead of scanning the full network.
    pub fn partial_cost(&self, edges: &[u32], nodes: &[u32]) -> (f64, f64) {
        let (mut t, mut b) = (0.0, 0.0);
        for &e in edges {
            let i = e as usize;
            if i < self.edge_count() && self.edge_alive[i] {
                t += self.edge_cost[i];
                if self.edge_built[i] {
                    b += self.built_edge_cost(e);
                }
            }
        }
        for &n in nodes {
            let i = n as usize;
            if i < self.node_count() && self.node_alive[i] {
                let (nt, nb) = self.node_cost_parts(i);
                t += nt[0] + nt[1] + nt[2];
                b += nb[0] + nb[1] + nb[2];
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                let price = cost::crossing_cost(level, self.water_mask.is_water(x.x, x.y));
                t += price;
                if self.edge_built[x.e1 as usize] && self.edge_built[x.e2 as usize] {
                    b += price;
                }
            }
        }
        (t, b)
    }

    pub(crate) fn crossover_built_parts(&self, xo: u32) -> (f64, Vec<u32>) {
        let i = xo as usize;
        let mut value = self.built_edge_cost(xo);
        let mut lost = vec![];
        for n in [self.edge_a[i], self.edge_b[i]] {
            // A shared junction loses its built value only with the last crossover that needs it.
            if self.priced_ends(n, |e| e != i && self.edge_built[e]) < 3 {
                value += self.node_cost_parts(n as usize).1[2];
                lost.push(n);
            }
        }
        (value, lost)
    }

    /// T-4299: node `n`'s parts of `total_and_built_cost`: its station, its upgrades and its junction, to the total and to
    /// the built cost, US$M (0 where none). They read the edges at it.
    pub fn node_cost_parts(&self, n: usize) -> ([f64; 3], [f64; 3]) {
        let (mut t, mut b) = ([0.0; 3], [0.0; 3]);
        if !self.node_alive[n] {
            return (t, b);
        }
        let wet = || self.node_is_wet(n);
        if self.platform_len(n as u32) > 0 {
            t[0] = self.station_price(n, wet);
            t[1] = self.upgrades_cost(n);
            if self.station_built(n as u32) {
                b[0] = self.station_price_built(n, wet);
                b[1] = t[1];
            }
        }
        let (all, built) = (self.priced_ends(n as u32, |_| true) >= 3, self.priced_ends(n as u32, |e| self.edge_built[e]) >= 3);
        if all || built {
            let junction = cost::junction_cost(self.node_level[n], self.node_flying[n], wet());
            if all {
                t[2] = junction;
            }
            if built {
                b[2] = junction;
            }
        }
        (t, b)
    }

    /// T-4299: the parts of `total_and_built_cost` no edge or node holds: the flat crossings, the passages, the bus routes
    /// (`road`: a bus line's road metres) and the station buildings, (total, built), US$M. A pass over each of those.
    pub fn other_cost_parts(&self, road: &dyn Fn(u32) -> f64) -> (f64, f64) {
        let (mut t, mut b) = (0.0, 0.0);
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                {
                    let price = cost::crossing_cost(level, self.water_mask.is_water(x.x, x.y));
                    t += price;
                    if self.edge_built[x.e1 as usize] && self.edge_built[x.e2 as usize] {
                        b += price;
                    }
                }
            }
        }
        let halls = super::building::value(self);
        (t + self.passages_cost(false) + self.bus_cost_by(false, road) + halls, b + self.passages_cost(true) + self.bus_cost_by(true, road) + halls)
    }

    /// Build cost of what is constructed, US$M (SPEC 6.4): constructed edges (less their tracks still in the
    /// blueprint, `planned_cost`) and stations, a
    /// junction once three of its edge ends are constructed, a flat crossing once both its edges
    /// are, a passage once both its stations are, station buildings always (T-2217).
    /// `total_cost() - built_cost()` is what the
    /// blueprint would cost to construct.
    pub fn built_cost(&self) -> f64 {
        let mut c = 0.0;
        for e in 0..self.edge_count() {
            if self.edge_alive[e] && self.edge_built[e] {
                c += self.built_edge_cost(e as u32);
            }
        }
        for n in 0..self.node_count() {
            if !self.node_alive[n] {
                continue;
            }
            let wet = || self.water_mask.is_water(self.node_x[n], self.node_y[n]);
            if self.platform_len(n as u32) > 0 && self.station_built(n as u32) {
                c += self.station_price_built(n, wet);
                c += self.upgrades_cost(n);
            }
            if self.priced_ends(n as u32, |e| self.edge_built[e]) >= 3 {
                c += cost::junction_cost(self.node_level[n], self.node_flying[n], wet());
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                if self.edge_built[x.e1 as usize] && self.edge_built[x.e2 as usize] {
                    c += cost::crossing_cost(level, self.water_mask.is_water(x.x, x.y));
                }
            }
        }
        c + self.passages_cost(true) + self.bus_cost(true) + super::building::value(self)
    }

    /// Ground metres between two nodes in a straight line: a passage's length (T-1281).
    pub fn passage_m(&self, a: u32, b: u32) -> f64 {
        let (a, b) = (a as usize, b as usize);
        let d = crate::track::frame::wrap_dx(self.node_x[a] - self.node_x[b]).hypot(self.node_y[a] - self.node_y[b]);
        if self.frame().scaled() { d / super::frame::merc_k(0.5 * (self.node_y[a] + self.node_y[b])) } else { d }
    }

    /// The passages (the player's links) and their prices, US$M (T-1281): a passage is constructed
    /// once both its stations are.
    pub fn passages(&self) -> impl Iterator<Item = ([u32; 2], f64)> + '_ {
        self.links_live().map(|p| (p, super::upgrades::passage_price(self.passage_m(p[0], p[1]))))
    }

    pub fn passages_cost(&self, built: bool) -> f64 {
        self.passage_prices(built).sum()
    }

    fn passage_prices(&self, built: bool) -> impl Iterator<Item = f64> + '_ {
        self.passages().filter(move |(p, _)| !built || p.iter().all(|&n| self.station_built(n))).map(|x| x.1)
    }

    /// A station's upgrades, US$M (T-1281).
    pub fn upgrades_cost(&self, n: usize) -> f64 {
        let ups = self.station_upgrades(n as u32);
        if ups == 0 {
            return 0.0;
        }
        self.station_upgrades_price(n as u32, ups, self.water_mask.is_water(self.node_x[n], self.node_y[n]))
    }

    /// T-3922: what is bought on stations and pays upkeep, US$M: `[the constructed stations' own upgrades, the
    /// constructed ports', the constructed passages, the buildings]` (`upgrades::UPKEEP_SHARE`).
    pub fn upkept_upgrades_value(&self) -> [f64; 4] {
        let (mut st, mut ports) = (0.0, 0.0);
        for n in 0..self.node_count() {
            if self.node_alive[n] && self.platform_len(n as u32) > 0 && self.station_built(n as u32) && self.station_upgrades(n as u32) != 0 {
                if self.station_berth(n as u32).is_some() { ports += self.upgrades_cost(n) } else { st += self.upgrades_cost(n) }
            }
        }
        [st, ports, self.passages_cost(true), super::building::value(self)]
    }

    /// T-3922: each node's upgrade upkeep a game day, US$M: its own upgrades (a blueprint station's too, for the
    /// Build tab's figure), half of each constructed passage at it and an even share of each building over its
    /// constructed members; then what falls to no constructed station (a building left empty).
    pub fn upgrade_upkeep_by_node(&self) -> (Vec<f64>, f64) {
        let mut v = vec![0.0; self.node_count()];
        for (n, x) in v.iter_mut().enumerate() {
            if self.node_alive[n] && self.platform_len(n as u32) > 0 {
                *x = self.upgrades_cost(n);
            }
        }
        for ([a, b], price) in self.passages() {
            if self.station_built(a) && self.station_built(b) {
                v[a as usize] += price / 2.0;
                v[b as usize] += price / 2.0;
            }
        }
        let mut rest = 0.0;
        for b in self.buildings.iter().flatten() {
            let price = super::upgrades::building_price(super::building::area_m2(self, &b.corners));
            let on: Vec<u32> = super::building::members(self, &b.corners).into_iter().filter(|&m| self.station_built(m)).collect();
            if on.is_empty() {
                rest += price;
            }
            for &m in &on {
                v[m as usize] += price / on.len() as f64;
            }
        }
        (v.into_iter().map(super::upgrades::upkeep).collect(), super::upgrades::upkeep(rest))
    }

    /// Edge ends at a node whose edge is constructed.
    pub fn built_ports(&self, n: u32) -> usize {
        self.priced_ends(n, |e| self.edge_built[e])
    }
}

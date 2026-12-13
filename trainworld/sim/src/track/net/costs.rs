//! Blueprint and built costs.

use super::*;

impl Network {
    /// Unbuilt costs grouped by kind, charged level, track count (`HSR_ROW` for high-speed track, `TRAM_ROW` for tram, `STREET_TRAM_ROW` for street tram),
    /// water and ramp. Seven numbers per row: those five keys, metres/count, US$M. Kind 6 is what
    /// the terrain adds to track (T-1270), its level field holding the terrain class; kind 7 the
    /// roads crossed at ground level, weighted (T-1929).
    pub fn blueprint_cost_items(&self) -> Vec<f64> {
        // the fifth key field is a track row's terrain class (T-1839; a ramp is no price factor, it is
        // charged at its dearer end, so ramps are not told apart), 0 for every other kind
        let mut rows = std::collections::BTreeMap::<(u8, i8, u8, bool, u8), (f64, f64)>::new();
        // T-4754: a row's level is the whole level, its price that of the height
        let mut add = |kind, level: Lv, tracks, wet, class: u8, qty, cost| {
            let r = rows.entry((kind, level.whole(), tracks, wet, class)).or_default();
            r.0 += qty;
            r.1 += cost;
        };
        for e in 0..self.edge_count() {
            if self.edge_alive[e] && !self.edge_built[e] && !self.edge_off[e] {
                // T-4024: three or more rail tracks go in double track's row (their price is their share of it)
                let (tracks, kind) = (self.edge_tracks[e].min(2), self.edge_kind[e]);
                cost::track_cost_parts_s(self.edge_len[e], self.edge_vert(e as u32), self.edge_water(e as u32), self.edge_terrain(e as u32), self.edge_share(e as u32), kind, |level, wet, _ramp, class, m, c| {
                    // T-1839: the whole price, keyed by terrain class (0 where it does not count)
                    let class = if level.blend(|l| cost::terrain_surcharge(l, class)) == 0.0 { 0 } else { class };
                    let row = if kind.is_hsr() { HSR_ROW } else if kind == TrackKind::Tram { TRAM_ROW } else if kind == TrackKind::StreetTram { STREET_TRAM_ROW } else if kind.is_busway() { BUSWAY_ROW } else { tracks };
                    add(0, level, if tracks == 1 && row > 2 && row != BUSWAY_ROW { row + SINGLE_ROW_OFFSET } else { row }, wet, class, m, c);
                });
                // kind 7: roads crossed at ground level (T-1929), a count
                let (n, c) = roads::charge(self.edge_vert(e as u32), self.edge_roads(e as u32));
                if n > 0.0 {
                    add(7, Lv::GROUND, 0, false, 0, n, c);
                }
            } else if self.edge_planned(e as u32) {
                // T-4085: tracks still in the blueprint on constructed track, their share of its track only
                let kind = self.edge_kind[e];
                let row = if kind.is_hsr() { HSR_ROW } else if kind == TrackKind::Tram { TRAM_ROW } else if kind == TrackKind::StreetTram { STREET_TRAM_ROW } else { 2 };
                cost::track_cost_parts_s(self.edge_len[e], self.edge_vert(e as u32), self.edge_water(e as u32), self.edge_terrain(e as u32), self.edge_share(e as u32) - self.built_share(e as u32), kind, |level, wet, _ramp, class, m, c| {
                    let class = if level.blend(|l| cost::terrain_surcharge(l, class)) == 0.0 { 0 } else { class };
                    add(0, level, row, wet, class, m, c);
                });
            }
        }
        for n in 0..self.node_count() {
            if !self.node_alive[n] { continue; }
            // asked only where a price needs it: most nodes need none
            let is_wet = || self.node_is_wet(n);
            let level = self.node_level[n];
            // kind 12: ports (T-2193), a flat price
            if self.platform_len(n as u32) > 0 && !self.station_built(n as u32) && !self.station_off(n as u32) && self.station_berth(n as u32).is_some() {
                add(12, Lv::GROUND, 0, false, 0, 1.0, PORT_COST);
                if self.station_upgrades(n as u32) != 0 {
                    add(8, level, 0, false, 0, 1.0, self.station_upgrades_price(n as u32, self.station_upgrades(n as u32), false));
                }
            } else if self.platform_len(n as u32) > 0 && !self.station_built(n as u32) && !self.station_off(n as u32) && self.station_road(n as u32).is_some() {
                // kind 17: BRT stations (T-3378), a flat price
                add(17, Lv::GROUND, 0, false, 0, 1.0, BRT_STATION_COST);
                let ups = self.station_upgrades(n as u32);
                if ups != 0 {
                    add(8, level, 0, false, 0, ups.count_ones() as f64, self.station_upgrades_price(n as u32, ups, false));
                }
            } else if self.platform_len(n as u32) > 0 && !self.station_built(n as u32) && !self.station_off(n as u32) {
                let (tracks, wet) = (self.priced_tracks(n, self.station_tracks(n as u32), false), is_wet());
                add(1, level, tracks, wet, 0, 1.0, cost::station_cost_k(self.node_kind(n as u32), level, self.platform_len(n as u32), tracks, wet) + self.spread_price(n as u32));
                let ups = self.station_upgrades(n as u32);
                if ups != 0 {
                    add(8, level, 0, wet, 0, ups.count_ones() as f64, self.station_upgrades_price(n as u32, ups, wet));
                }
            } else if self.platform_len(n as u32) > 0 && self.station_built(n as u32) {
                // T-4668: a constructed station beside a track still in the blueprint is paid for the tracks it gains on Construct
                // (T-4829: and one with platform sides held until Construct, at no price too, so Construct All reaches it)
                let owed = self.station_price_owed(n, &is_wet);
                if owed > 1e-9 || self.plan_row(n) {
                    add(8, level, 0, is_wet(), 0, 1.0, owed);
                }
            }
            let nn = n as u32;
            if self.priced_ends(nn, |_| true) >= 3
                && self.priced_ends(nn, |e| self.edge_built[e]) < 3
                && self.priced_ends(nn, |e| self.edge_built[e] || !self.edge_off[e]) >= 3
            {
                let wet = is_wet();
                let base = cost::junction_cost(level, false, wet);
                add(2, level, 0, wet, 0, 1.0, base);
                if self.node_flying[n] {
                    add(3, level, 0, wet, 0, 1.0, cost::junction_cost(level, true, wet) - base);
                }
            }
        }
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                let (e1, e2) = (x.e1 as usize, x.e2 as usize);
                if (!self.edge_built[e1] || !self.edge_built[e2]) && !self.edge_off[e1] && !self.edge_off[e2] {
                    let wet = self.water_mask.is_water(x.x, x.y);
                    add(4, level, 0, wet, 0, 1.0, cost::crossing_cost(level, wet));
                }
            }
        }
        // passages to stations still to be constructed (T-1281), built with them
        for ([a, b], price) in self.passages() {
            let (a, b) = (a as usize, b as usize);
            let ready = |n: usize| self.station_built(n as u32) || !self.station_off(n as u32);
            if !(self.station_built(a as u32) && self.station_built(b as u32)) && ready(a) && ready(b) {
                add(9, Lv::GROUND, 0, false, 0, 1.0, price);
            }
        }
        // bus routes still to be constructed (T-1464): road metres
        for l in self.bus_lines() {
            if self.line_bus[l as usize].as_ref().is_some_and(|r| !r.built) {
                let m = self.bus_road_m(l);
                add(10, Lv::GROUND, 0, false, 0, m, m / 1000.0 * BUS_ROUTE_COST_PER_KM);
            }
        }
        // kind 16: their BRT lanes (T-3907), road metres in town not already constructed for another line (T-3378)
        // Construct builds the blueprint's busways too, and a lane on a built busway is none: the lanes they free
        // come off (a negative row when those outnumber the new ones)
        let all = if self.busway_planned() { self.with_busways_planned(|| self.brt_lane_m(false)) } else { self.brt_lane_m(false) };
        let town = all - self.brt_lane_m(true);
        if town.abs() > 1e-6 {
            add(16, Lv::GROUND, 0, false, 0, town, town / 1000.0 * BRT_COST_PER_KM);
        }
        // kind 14: ferry routes still to be constructed (T-2193): ground metres, free
        for l in self.ferry_lines() {
            if self.line_ferry[l as usize].as_ref().is_some_and(|r| !r.built) {
                add(14, Lv::GROUND, 0, false, 0, self.ferry_m(l), 0.0);
            }
        }
        rows.into_iter().flat_map(|((kind, level, tracks, wet, ramp), (qty, cost))|
            [kind as f64, level as f64, tracks as f64, wet as u8 as f64, ramp as u8 as f64, qty, cost]).collect()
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
                let price = if self.trackless(n as u32) { self.station_price(n, || false) + self.upgrades_cost(n) } else {
                    let wet = is_wet();
                    let ups = self.station_upgrades(n as u32);
                    cost::station_cost_k(self.node_kind(n as u32), level, self.platform_len(n as u32), self.priced_tracks(n, self.station_tracks(n as u32), false), wet) + self.spread_price(n as u32) + if ups != 0 { self.station_upgrades_price(n as u32, ups, wet) } else { 0.0 }
                };
                row(1, n, n, price, !self.station_off(n as u32));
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
                if (!self.edge_built[e1] || !self.edge_built[e2]) {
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
            let (wet, ground, cross) = self.ground_along(&f, kind.spec().road_crossings);
            c += cost::track_cost_t(f.len, &f.vert, &wet, &ground, 2, kind) + roads::charge(&f.vert, &cross).1;
        }
        let mut on = beside.to_vec();
        on.sort_unstable();
        for x in &self.crossings {
            if let CrossKind::Flat(level) = x.kind {
                if (on.binary_search(&x.e1).is_ok() || on.binary_search(&x.e2).is_ok()) {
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
        #[cfg(test)]
        crate::track::scans::note(crate::track::scans::Scan::TotalCost);
        let (mut t, mut b) = (0.0, 0.0);
        for e in 0..self.edge_count() {
            if self.edge_alive[e] {
                t += self.edge_cost[e];
                if self.edge_built[e] {
                    b += self.edge_cost[e] - self.planned_cost(e as u32);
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
                    b += self.station_price_built(n, wet);
                    b += upgrades;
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
                }
            }
        }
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
        (t + self.passages_cost(false) + self.bus_cost(false) + halls, b + self.passages_cost(true) + self.bus_cost(true) + halls)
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
                    b += self.edge_cost[i] - self.planned_cost(e);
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

    pub(crate) fn crossover_built_value(&self, xo: u32) -> f64 {
        let i = xo as usize;
        let mut value = self.edge_cost[i] - self.planned_cost(xo);
        for n in [self.edge_a[i], self.edge_b[i]] {
            // A shared junction loses its built value only with the last crossover that needs it.
            if self.priced_ends(n, |e| e != i && self.edge_built[e]) < 3 {
                value += self.node_cost_parts(n as usize).1[2];
            }
        }
        value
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
                c += self.edge_cost[e] - self.planned_cost(e as u32);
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
        self.passages().filter(|(p, _)| !built || p.iter().all(|&n| self.station_built(n))).map(|x| x.1).sum()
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
        self.node_ports[n as usize].ends().iter().filter(|&&c| self.edge_built[(c >> 1) as usize]).count()
    }
}

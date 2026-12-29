use super::*;

pub(super) struct TripPrice {
    pub base_cut: f32,
    pub rest: f32,
    pub net: f32,
    pub hold: f32,
}

impl FareCurve {
    pub fn held(&self, base: f32, rest: f32, km: f32) -> f32 {
        if let Some((at, rate)) = self.limit {
            let max = at + rate * km;
            if base + rest > max {
                return max / (base + rest);
            }
        }
        1.0
    }
    // The linear rate can exceed a zone price or a stretch of a bent curve. Only then can a trip
    // have less to discount than its hops allow, and `ZoneWork` holds each hop's amount.
    pub(crate) fn floor_needed(&self) -> bool {
        self.per_stop < 0.0 && !self.flat()
    }
    pub(crate) fn settles(&self) -> bool {
        self.limit.is_some() || self.floor_needed()
    }
    // The hops' amounts are held on routes of one length. Where riders split over different lengths,
    // the curve at their mean can be under the mean of their fares.
    pub(crate) fn with_stops(&self, rest: f32, charge: f32) -> f32 {
        if self.floor_needed() { (rest + charge).max(0.0) } else { rest + charge }
    }
    pub(super) fn price(&self, m: f32, km: f32, kmw: f32, extra: f32, charge: f32) -> TripPrice {
        let (base, rest) = (self.base * m, self.rate * kmw + extra);
        let net = self.with_stops(rest, charge);
        let hold = self.held(base, net, km);
        TripPrice { base_cut: base * (hold - 1.0), rest, net, hold }
    }
    pub fn is_line(&self) -> bool {
        self.km.len() < 2
    }
    pub fn flat(&self) -> bool {
        self.is_line() && self.zones.is_empty()
    }
    /// The curve's fare for a trip of `km`, perceived minutes.
    pub fn at(&self, km: f32) -> f32 {
        let (k, m, n) = (&self.km, &self.min, self.km.len());
        if n < 2 {
            return self.base + self.rate * km;
        }
        let i = k.partition_point(|&x| x <= km).clamp(1, n - 1);
        (m[i - 1] + (m[i] - m[i - 1]) * (km - k[i - 1]) / (k[i] - k[i - 1])).max(0.0)
    }
    pub fn extra(&self, km: f32) -> f32 {
        if self.is_line() { 0.0 } else { self.at(km) - self.base - self.rate * km }
    }
}

impl Graph {
    // Keep the ledger's straight rate intact. The search needs enough distance fare
    // on each edge for the discount even when the first part of the curve is flat.
    fn search_fare(&self, r: usize) -> f32 {
        self.fare_curve.discount_rate.map_or(self.rn_fare[r], |rate| self.rn_km[r] * self.fare_mul(r) * rate)
    }

    fn stop_rate(&self, r: usize) -> f32 {
        let c = &self.fare_curve;
        c.per_stop * c.stop_at.get(self.rn_station[r] as usize).copied().unwrap_or(1.0)
    }

    pub(super) fn call_fare(&self, r: usize) -> f32 {
        self.fare_curve.calls[r] * self.stop_rate(r)
    }

    pub(crate) fn stop_charge(&self, r: usize, stays: bool) -> f32 {
        self.stop_charge_at(r, stays, 0.0, 0.0)
    }

    pub(crate) fn stop_charge_at(&self, r: usize, stays: bool, start: f32, end: f32) -> f32 {
        let next = self.rn_next[r] as usize - self.n_st;
        let mut charge = if stays { self.call_fare(next) } else { 0.0 };
        let folded = &self.fare_curve.folded;
        if !folded.is_empty() {
            charge += (folded[r] - start) * self.stop_rate(r) + (folded[next] + end) * self.stop_rate(next);
        }
        crate::shared::stop_charge(charge, self.search_fare(r))
    }

    pub(super) fn strategy_charge<I: Id>(&self, r: usize, next: &[I]) -> f32 {
        self.stop_charge(r, (self.n_st..self.n).contains(&next[self.rn_next[r] as usize].ix()))
    }

    pub(super) fn call_charge(&self, r: usize) -> f32 {
        self.stop_charge(r, true) - self.stop_charge(r, false)
    }

    // Prepay a discount on arrival and return it on alighting. Both edges stay
    // nonnegative, and the choice to leave now sees the saving for staying aboard.
    pub(super) fn search_costs(&self, back: &[u32]) -> Vec<f32> {
        let mut costs: Vec<_> = self.rev_edge.iter().map(|&e| self.adj_cost[e as usize]).collect();
        if self.fare_curve.per_stop != 0.0 {
            let discount = self.fare_curve.per_stop < 0.0;
            for (j, cost) in costs.iter_mut().enumerate() {
                let from = self.rev_from[j] as usize;
                if from < self.n_st { continue; }
                let r = from - self.n_st;
                if self.adj_seg[self.rev_edge[j] as usize] != NONE {
                    if self.fare_curve.discount_rate.is_some() {
                        *cost = (*cost - self.rn_fare[r]) + self.search_fare(r);
                    }
                    *cost += self.stop_charge(r, discount);
                } else if discount && back[r] != NONE {
                    *cost -= self.call_charge(back[r] as usize);
                }
            }
        }
        costs
    }
}

impl Search<'_> {
    // A boarding rides the first hop without the current call's surcharge, so
    // its offer can precede the decision of riders arriving here on this train.
    #[inline]
    pub(super) fn ride_back(&mut self, v: usize, d: f32, x: RnStep) {
        let r = x.prev as usize;
        let ride = d + x.prev_cost;
        self.ride[r] = ride;
        let stay = self.rn[r].stay;
        let done = self.done[self.s + r];
        if x.prev_boards && (done || (stay > 0.0 && !self.chain[r])) {
            self.heap.push(ride + x.prev_left, (self.n + r) as u32);
        }
        if !done {
            self.relax(self.s + r, ride + stay, v as u32);
        }
    }

    // Put each through departure just after its next stop, before stations
    // that could board it early. Forced first hops already go to that next stop.
    pub(super) fn board_order(&mut self) {
        let train = self.s..self.n;
        self.reorder.clear();
        for &id in &self.order {
            let v = id as usize;
            if !train.contains(&v) {
                self.reorder.push(id);
                continue;
            }
            if !train.contains(&(self.next[v] as usize)) {
                self.reorder.push(id);
            }
            let prev = self.rn[v - self.s].prev;
            if prev != NONE && self.next[self.s + prev as usize] == id {
                self.reorder.push((self.s + prev as usize) as u32);
            }
        }
        std::mem::swap(&mut self.order, &mut self.reorder);
    }
}

pub(crate) fn trip_stops(g: &Graph, st: Strategy, dst: usize, zw: &mut ZoneWork, out: &mut Vec<f32>, dep: &mut Vec<(u32, f32)>) {
    if g.fare_curve.floor_needed() {
        if g.fare_curve.zones.is_empty() {
            zw.run(g, st, dst, &g.rn_km, &g.rn_kmw, dep);
        }
        zw.held_stops(g.n_st, out);
        return;
    }
    with_ids!(st, |next, order| {
        let hop = |r: usize| g.strategy_charge(r, next);
        trip_km_in(g, st, dst, next, order, hop, out, dep);
    });
}

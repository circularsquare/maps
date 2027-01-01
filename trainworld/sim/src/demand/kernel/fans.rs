use super::*;
use crate::demand::network::LineKind;

// docs/demand-runtime.md "Ferry fans" (M129–M130).

pub const FAN_RIDE_W: f32 = 0.1;
pub const NO_FAN: u16 = u16::MAX;

/// T-2196: what the ferry fans' rail costs, composed through the ports from the period's skims: a
/// fan's best way from station a to b is the ordinary one or a ride on one ferry, p to q, with the
/// ordinary ways to p and from q (`sk.r`, a change at each), each minute aboard at `FAN_RIDE_W`.
/// One ferry ride a trip, and the cheaper of the two ways (no spread between them).
///
/// Stations are places here (`with_ports`), K of them; only the loads (`CommuteFans::add_rides`) need
/// the ports' own numbers.
pub struct FanCosts {
    /// each station's place (`Places::at`)
    pub at: Vec<u32>,
    /// each port's station, and its place
    pub ports: Vec<u32>,
    pub port_at: Vec<u32>,
    /// K x K: the fan's cost where `via` names a port, else unused
    pub cost: Vec<f32>,
    /// K x K: the port left the ferry at, `NO_FAN` where the ordinary way is as cheap
    pub via: Vec<u16>,
    /// K x ports: for a trip from a leaving the ferry at port j, the port boarded at
    pub first: Vec<u16>,
    /// ports x ports: the ride's boarding and alighting route nodes
    pub ride: Vec<(u32, u32)>,
    pub(crate) stop_fare: Vec<f32>,
    /// stations with any `via` from them (`row`) or to them (`col`)
    pub row: Vec<bool>,
    pub col: Vec<bool>,
}

/// Whether route node `r`'s line is a ferry.
fn on_ferry(g: &Graph, kind: &[LineKind], r: usize) -> bool {
    kind.get(g.rn_line[r] as usize) == Some(&LineKind::Ferry)
}

/// The stations `st` and every ferry's ports: a fan's trip goes to and from the ports, which can be in
/// nobody's access list.
pub fn with_ports(g: &Graph, kind: &[LineKind], st: &[u32]) -> Places<'static> {
    let mut marked = vec![false; g.n_st];
    for &a in st {
        marked[a as usize] = true;
    }
    for r in (0..g.rn_line.len()).filter(|&r| on_ferry(g, kind, r)) {
        marked[g.rn_station[r] as usize] = true;
    }
    Places::of(&marked)
}

impl FanCosts {
    /// `pl`: `with_ports`. `searched`: whether the trips' own strategies are searched to a station. The trip explorer's
    /// `sk` also reaches the stations at its trip's end, and no fan rides to a port by those.
    pub fn new(g: &Graph, p: &Params, sk: &Skims, kind: &[LineKind], pl: &Places, searched: impl Fn(usize) -> bool) -> Option<FanCosts> {
        let (s, nr) = (g.n_st, g.rn_line.len());
        let is_ferry = |r: usize| on_ferry(g, kind, r);
        let mut port_of = vec![NO_FAN; s];
        let mut ports: Vec<u32> = vec![];
        for r in (0..nr).filter(|&r| is_ferry(r)) {
            let st = g.rn_station[r] as usize;
            if port_of[st] == NO_FAN {
                port_of[st] = ports.len() as u16;
                ports.push(st as u32);
            }
        }
        let np = ports.len();
        if np < 2 || np >= NO_FAN as usize {
            return None;
        }
        // the fan's cost from boarding at port i to leaving at port j, one ferry line, its
        // boarding as the search has it (the wait and the change's fixed cost, `rn_left`)
        let mut fr = vec![f32::INFINITY; np * np];
        let mut ride = vec![(NONE, NONE); np * np];
        let curve = &g.fare_curve;
        let mut stop_fare = if curve.per_stop != 0.0 { vec![0.0; np * np] } else { vec![] };
        for r in (0..nr).filter(|&r| is_ferry(r) && g.rn_tph[r] > 0.0) {
            let st = g.rn_station[r] as usize;
            let Some(board) = (g.adj_off[st] as usize..g.adj_off[st + 1] as usize).find(|&e| g.adj_to[e] as usize == s + r) else {
                continue;
            };
            let i = port_of[st] as usize;
            let mut c = g.adj_cost[board] + g.rn_left[r];
            let mut x = r;
            let (mut stops, mut distance) = (0f32, 0f32);
            for _ in 0..nr {
                let node = s + x;
                let Some(e) = (g.adj_off[node] as usize..g.adj_off[node + 1] as usize).find(|&e| g.adj_seg[e] as usize == node) else {
                    break;
                };
                c += FAN_RIDE_W * (g.adj_cost[e] - g.rn_fare[x]) + g.rn_fare[x];
                let prev = x;
                x = g.adj_to[e] as usize - s;
                let to = g.rn_station[x] as usize;
                let j = port_of[to] as usize;
                let priced = curve.per_stop != 0.0;
                let can_leave = !priced || (g.adj_off[s + x]..g.adj_off[s + x + 1]).any(|e| g.adj_to[e as usize] as usize == to);
                let price = if priced { c + stops } else { c };
                if j != i && can_leave && price < fr[i * np + j] {
                    fr[i * np + j] = price;
                    if priced {
                        stop_fare[i * np + j] = stops;
                    }
                    ride[i * np + j] = (r as u32, x as u32);
                }
                if priced {
                    distance += g.rn_fare[prev];
                    stops = (stops + g.stop_charge(prev, true)).max(-distance);
                }
                if x == r {
                    break;
                }
            }
        }
        // per station a and port j, the best way to leave the ferry at j: the ordinary way to a
        // port i (none from i itself, whose boarding is the first and so has no change cost)
        let chg = p.change_min();
        let has_base_at = !g.st_base_at.is_empty();
        let k = pl.len();
        let port_at: Vec<u32> = ports.iter().map(|&p| pl.at[p as usize]).collect();
        let mut to_j = vec![f32::INFINITY; k * np];
        let mut first = vec![NO_FAN; k * np];
        for (ia, &a) in pl.st.iter().enumerate() {
            let a = a as usize;
            for (i, &pi) in ports.iter().enumerate() {
                let p_st = pi as usize;
                let to = if a == p_st {
                    -chg
                } else if !searched(p_st) {
                    continue;
                } else {
                    // Strip the partial route's station base delta; the full trip's (a, b) base is added below
                    let mut c = sk.cost(a, p_st);
                    if has_base_at && c.is_finite() {
                        c -= base_extra(g, g.base_pair(a, p_st));
                    }
                    c
                };
                if !to.is_finite() {
                    continue;
                }
                for j in 0..np {
                    let v = to + fr[i * np + j];
                    if v < to_j[ia * np + j] {
                        to_j[ia * np + j] = v;
                        first[ia * np + j] = i as u16;
                    }
                }
            }
        }
        let mut cost = vec![0f32; k * k];
        let mut via = vec![NO_FAN; k * k];
        let (mut row, mut col) = (vec![false; k], vec![false; k]);
        let mut js: Vec<(usize, usize, f32)> = vec![];
        for (ia, &a) in pl.st.iter().enumerate() {
            let a = a as usize;
            js.clear();
            js.extend((0..np).filter(|&j| to_j[ia * np + j].is_finite()).map(|j| (j, ports[j] as usize, to_j[ia * np + j])));
            if js.is_empty() {
                continue;
            }
            for (ib, &b) in pl.st.iter().enumerate().filter(|e| e.0 != ia) {
                let b = b as usize;
                let slot = sk.slot[b];
                let mut best = sk.cost_at(a, slot);
                if !best.is_finite() {
                    continue;
                }
                let trip_base = if has_base_at { base_extra(g, g.base_pair(a, b)) } else { 0.0 };
                let mut bj = NO_FAN;
                for &(j, q, v) in &js {
                    let v = if b == q {
                        v + trip_base
                    } else {
                        let onward = sk.cost_at(q, slot) - if has_base_at { base_extra(g, g.base_pair(q, b)) } else { 0.0 };
                        v + chg + onward + trip_base
                    };
                    if v < best {
                        best = v;
                        bj = j as u16;
                    }
                }
                if bj != NO_FAN {
                    cost[ia * k + ib] = best;
                    via[ia * k + ib] = bj;
                    row[ia] = true;
                    col[ib] = true;
                }
            }
        }
        if !row.contains(&true) {
            return None;
        }
        Some(FanCosts { at: pl.at.to_vec(), ports, port_at, cost, via, first, ride, stop_fare, row, col })
    }
    pub(crate) fn add_fare(&self, ij: usize, riders: f32, fare: &mut [f32]) {
        if let Some(&x) = self.stop_fare.get(ij) {
            fare[self.ride[ij].0 as usize] += x * riders;
        }
    }
    pub fn np(&self) -> usize {
        self.ports.len()
    }
    /// K.
    pub fn width(&self) -> usize {
        self.row.len()
    }
    /// A fan's trips `x` from place a to b by the ferry (`via` set): the ordinary rides to the
    /// port boarded and from the port left go into `od`, the ride itself into `rides` (per port
    /// pair: riders, those whose trip starts at the port boarded, those whose trip ends at the
    /// port left).
    #[inline]
    pub fn route(&self, a: usize, b: usize, x: f32, od: &mut [f32], rides: &mut [[f32; 3]]) {
        let (k, np) = (self.width(), self.np());
        let j = self.via[a * k + b] as usize;
        let fi = self.first[a * np + j] as usize;
        let (pp, qq) = (self.port_at[fi] as usize, self.port_at[j] as usize);
        if a != pp {
            od[a * k + pp] += x;
        }
        if b != qq {
            od[qq * k + b] += x;
        }
        let r = &mut rides[fi * np + j];
        r[0] += x;
        if a == pp {
            r[1] += x;
        }
        if b == qq {
            r[2] += x;
        }
    }
}

/// T-3892: the commute's fans (`mode_choice`): the fans' costs, and per station the stations
/// a fan reaches cheaper by a ferry from it, with that cost.
pub struct CommuteFans {
    pub fc: FanCosts,
    pub share: f32,
    pub off: Vec<u32>,
    pub to: Vec<u32>,
    pub cost: Vec<f32>,
}

impl CommuteFans {
    /// `searched` as `FanCosts::new` has it; `way_back`: `rides_back`'s.
    #[allow(clippy::too_many_arguments)]
    pub fn new(g: &Graph, p: &Params, sk: &Skims, kind: &[LineKind], pl: &Places, way_back: &[u32], searched: impl Fn(usize) -> bool) -> Option<CommuteFans> {
        let mut fc = FanCosts::new(g, p, sk, kind, pl, &searched)?;
        let s = pl.len();
        // the trip home rides the legs back, towards the port left and the home station: a pair
        // whose way back reaches a station no strategy was searched to goes the ordinary way, and one
        // with no way back at any time of the day goes neither
        let np = fc.np();
        let (mut row, mut col) = (vec![false; s], vec![false; s]);
        for a in (0..s).filter(|&a| fc.row[a]) {
            let home_searched = searched(pl.st[a] as usize);
            for b in 0..s {
                let j = fc.via[a * s + b];
                if j == NO_FAN {
                    continue;
                }
                let fi = fc.first[a * np + j as usize] as usize;
                let (pp, qq) = (fc.port_at[fi] as usize, fc.port_at[j as usize] as usize);
                // (the port boarded is searched to, or is the home station with a ferry back)
                let home = home_searched || a == pp && fc.ride[j as usize * np + fi].0 != NONE;
                let back = rides_back(way_back, pl.st[a] as usize, pl.st[b] as usize);
                if (b == qq || searched(fc.ports[j as usize] as usize)) && home && back {
                    row[a] = true;
                    col[b] = true;
                } else {
                    fc.via[a * s + b] = NO_FAN;
                }
            }
        }
        (fc.row, fc.col) = (row, col);
        if !fc.row.contains(&true) {
            return None;
        }
        let (mut off, mut to, mut cost) = (Vec::with_capacity(s + 1), vec![], vec![]);
        off.push(0);
        for a in 0..s {
            if fc.row[a] {
                for t in 0..s {
                    if fc.via[a * s + t] != NO_FAN {
                        to.push(t as u32);
                        cost.push(fc.cost[a * s + t]);
                    }
                }
            }
            off.push(to.len() as u32);
        }
        Some(CommuteFans { fc, share: crate::demand::purpose::WORK_ROW.fan_share, off, to, cost })
    }
    /// Place a's places reached cheaper by a ferry, and the fan's cost to each.
    #[inline]
    pub fn of(&self, a: usize) -> (&[u32], &[f32]) {
        let r = self.off[a] as usize..self.off[a + 1] as usize;
        (&self.to[r.clone()], &self.cost[r])
    }
    /// The fans' home -> work trips by the ferry (`ModeOut::od_fan`) as their rides to and from
    /// the ports, into `od`; their ferry rides by port pair, home -> work.
    pub fn route_all(&self, od_fan: &[f32], od: &mut [f32]) -> Vec<[f32; 3]> {
        let (s, np) = (self.fc.width(), self.fc.np());
        let mut rides = vec![[0f32; 3]; np * np];
        for a in (0..s).filter(|&a| self.fc.row[a]) {
            for &t in self.of(a).0 {
                let x = od_fan[a * s + t as usize];
                if x > 0.0 {
                    self.fc.route(a, t as usize, x, od, &mut rides);
                }
            }
        }
        rides
    }
    /// The rides both ways, as `DemandApi::pass` mixes the trips home (`fw` of each station pair's
    /// home -> work trips and `fh` of the reverse pair's): a return ride is the ride back from the
    /// port left to the port boarded, or where the ferry has none, the ordinary way between the
    /// two ports (into `od`, already mixed).
    pub fn both_ways(&self, rides: &[[f32; 3]], fw: f32, fh: f32, od: &mut [f32]) -> Vec<[f32; 3]> {
        let (s, np) = (self.fc.width(), self.fc.np());
        let mut out = vec![[0f32; 3]; np * np];
        for i in 0..np {
            for j in 0..np {
                let [x, from, to] = rides[i * np + j];
                if x == 0.0 {
                    continue;
                }
                let o = &mut out[i * np + j];
                o[0] += fw * x;
                o[1] += fw * from;
                o[2] += fw * to;
                if self.fc.ride[j * np + i].0 != NONE {
                    let o = &mut out[j * np + i];
                    o[0] += fh * x;
                    o[1] += fh * to;
                    o[2] += fh * from;
                } else {
                    let (p, q) = (self.fc.port_at[i] as usize, self.fc.port_at[j] as usize);
                    od[q * s + p] += fh * x;
                }
            }
        }
        out
    }
    /// The rides (`both_ways`) on the ferry's route nodes, the ports' entries and exits set right
    /// (the rides to and from the ports counted a trip each), as the outings' `add_fan_rides`.
    pub fn add_rides(&self, g: &Graph, rides: &[[f32; 3]], l: &mut Loads) {
        let s = g.n_st;
        let np = self.fc.np();
        for (ij, &[x, from, to]) in rides.iter().enumerate() {
            if x == 0.0 {
                continue;
            }
            let (p, q) = (self.fc.ports[ij / np] as usize, self.fc.ports[ij % np] as usize);
            let (rb, ra) = (self.fc.ride[ij].0 as usize, self.fc.ride[ij].1 as usize);
            self.fc.add_fare(ij, x, &mut l.rn_fare_x);
            l.board[p] += x;
            l.rn_board[rb] += x;
            let mut r = rb;
            while r != ra {
                l.seg[r] += x;
                l.pax_min += (x * g.rn_ride[r]) as f64;
                r = g.rn_next[r] as usize - s;
            }
            l.alight[q] += x;
            l.rn_alight[ra] += x;
            l.entry[p] += from;
            l.exit[p] = (l.exit[p] - (x - from)).max(0.0);
            l.exit[q] += to;
            l.entry[q] = (l.entry[q] - (x - to)).max(0.0);
        }
    }
}

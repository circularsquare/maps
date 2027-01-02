use super::*;
use crate::demand::network::LineKind;

// ---------------------------------------------------------------------------------------------
// 6. Assignment

#[derive(Clone)]
pub struct Loads {
    /// Riders per period on the segment starting at each route node.
    pub seg: Vec<f32>,
    /// Boardings and alightings per station, transfers included.
    pub board: Vec<f32>,
    pub alight: Vec<f32>,
    /// The same per route node: riders boarding or leaving that line, direction and stop.
    pub rn_board: Vec<f32>,
    pub rn_alight: Vec<f32>,
    /// Rail trips starting (first boarding) and ending (last alighting) at each station: entries
    /// and exits, transfers not counted.
    pub entry: Vec<f32>,
    pub exit: Vec<f32>,
    pub pax_min: f64,
    /// Trips taken towards a station the strategy search never reached (`Skims::slot` is `NONE`): they are in
    /// `entry` and `exit` but walked nowhere, so no rail trip is made of them. Nonzero means a lost flow (T-3923).
    pub dropped: f64,
    /// Distance and zone adjustments after the limit, in perceived minutes.
    pub rn_fare_x: Vec<f32>,
    /// Income shares the base adjustment after the limit across lines in the base pool.
    pub rn_base_x: Vec<f32>,
}

impl Loads {
    pub fn zero(n_st: usize, n_rn: usize) -> Loads {
        Loads { seg: vec![0.0; n_rn], board: vec![0.0; n_st], alight: vec![0.0; n_st], rn_board: vec![0.0; n_rn], rn_alight: vec![0.0; n_rn], entry: vec![0.0; n_st], exit: vec![0.0; n_st], pax_min: 0.0, dropped: 0.0, rn_fare_x: vec![0.0; n_rn], rn_base_x: vec![0.0; n_rn] }
    }
    /// Every figure times `k` (T-1538's estimate of one period from another).
    pub fn scaled(&self, k: f32) -> Loads {
        let s = |v: &[f32]| v.iter().map(|x| x * k).collect::<Vec<f32>>();
        Loads { seg: s(&self.seg), board: s(&self.board), alight: s(&self.alight), rn_board: s(&self.rn_board), rn_alight: s(&self.rn_alight), entry: s(&self.entry), exit: s(&self.exit), pax_min: self.pax_min * k as f64, dropped: self.dropped * k as f64, rn_fare_x: s(&self.rn_fare_x), rn_base_x: s(&self.rn_base_x) }
    }
    /// Round-average the three per-route-node line load vectors (`seg`, `rn_board`, `rn_alight`).
    pub fn msa_lines(&mut self, new: &Loads, round: usize) {
        msa(&mut self.seg, &new.seg, round);
        msa(&mut self.rn_board, &new.rn_board, round);
        msa(&mut self.rn_alight, &new.rn_alight, round);
    }
    /// Round-average every load vector (`pax_min` and `dropped` are left to callers).
    pub fn msa(&mut self, new: &Loads, round: usize) {
        self.msa_lines(new, round);
        msa(&mut self.board, &new.board, round);
        msa(&mut self.alight, &new.alight, round);
        msa(&mut self.entry, &new.entry, round);
        msa(&mut self.exit, &new.exit, round);
        msa(&mut self.rn_fare_x, &new.rn_fare_x, round);
        msa(&mut self.rn_base_x, &new.rn_base_x, round);
    }
}

#[cfg(test)]
thread_local! {
    /// T-3923: a test thread may drop trips only after `KNOWN_DROPS` is set (the cases that do are listed in notes/T-3923.md).
    pub static KNOWN_DROPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Every (station, trips) dropped on this thread.
    pub static DROP_LOG: std::cell::RefCell<Vec<(usize, f64)>> = const { std::cell::RefCell::new(vec![]) };
}

/// A destination's trips found no strategy: counted in `Loads::dropped`, and in a test build also logged, and a
/// panic unless the test is a known case, so every demand test is a check that nothing is dropped.
#[inline(never)]
pub fn note_dropped(dst: usize, trips: f64) {
    #[cfg(test)]
    {
        DROP_LOG.with(|l| l.borrow_mut().push((dst, trips)));
        if !KNOWN_DROPS.with(|k| k.get()) && trips > 0.0 {
            panic!("T-3923: {trips} trips taken towards station {dst}, which was not searched, were dropped");
        }
    }
    let _ = (dst, trips);
}

/// Each destination's strategy is walked from its farthest nodes towards it. Station flow
/// splits over useful departures; route flow follows its best ride/alight/walking-transfer edge.
/// Work is O(edges) per destination, independent of the number of OD pairs carrying flow.
/// `od`: the trips by start and end station, each by its place in `pl`. With `xf` the period's transfers
/// are added into its table too (laid out by its index, T-176): counted beside the loads, never mixed in.
pub fn assign_od(g: &Graph, sk: &Skims, pl: &Places, od: &[f32], mut xf: Option<(&XferIndex, &mut [f32])>) -> Loads {
    debug_assert!(xf.as_ref().is_none_or(|(ix, x)| x.len() == ix.len));
    let k = pl.len();
    let mut a = DestAssign::new(g, sk.most_change_nodes(), xf.is_some());
    for (j, &dst) in pl.st.iter().enumerate() {
        let dst = dst as usize;
        let taken = a.take(dst, |src| match pl.at[src] {
            NONE => [0.0],
            i => [od[i as usize * k + j]],
        });
        if !taken { continue; }
        let slot = sk.slot[dst] as usize;
        if slot == NONE as usize {
            a.l[0].dropped += a.taken();
            note_dropped(dst, a.taken());
            continue;
        }
        a.walk(g, dst, sk.strategy(slot), xf.as_mut().map(|(ix, x)| (*ix, &mut **x)));
    }
    let [l] = a.l;
    l
}

/// `assign_od` on a table of every pair of stations.
#[cfg(test)]
pub fn assign(g: &Graph, sk: &Skims, od: &[f32]) -> Loads {
    assign_od(g, sk, &Places::all(g.n_st), od, None)
}

#[cfg(test)]
pub fn assign_with_transfers(g: &Graph, sk: &Skims, od: &[f32], ix: &XferIndex, xfer: &mut [f32]) -> Loads {
    assign_od(g, sk, &Places::all(g.n_st), od, Some((ix, xfer)))
}

/// Where transfers are counted (T-176): one slot per (arriving edge, departure) pair a rider can
/// change between. An arriving edge is a route node's edge to a station: alighting at its own
/// station, or a walking transfer to one nearby; the departures are that station's boarding
/// edges. So a slot is a pair of route nodes (line, direction and stop in, and out), which is
/// platform to platform. Depends only on the graph's edges, the same in every period and round.
pub struct XferIndex {
    /// Per edge: for an arriving edge, its first slot (its station's departures follow in edge
    /// order); `NONE` for every other edge.
    pub at: Vec<u32>,
    pub len: usize,
}

pub fn xfer_index(g: &Graph) -> XferIndex {
    let s = g.n_st;
    let mut at = vec![NONE; g.adj_to.len()];
    let mut len = 0usize;
    for v in s..g.n {
        for e in g.adj_off[v] as usize..g.adj_off[v + 1] as usize {
            let to = g.adj_to[e] as usize;
            if to < s {
                at[e] = len as u32;
                len += (g.adj_off[to + 1] - g.adj_off[to]) as usize;
            }
        }
    }
    XferIndex { at, len }
}

/// The transfers in `xfer` (laid out by `ix`) added up by the route node riders board at after
/// changing: `transfer_pairs` with every node marked, summed by its second node (T-1530).
pub fn transfers_in(g: &Graph, ix: &XferIndex, xfer: &[f32]) -> Vec<f32> {
    let s = g.n_st;
    let mut out = vec![0.0f32; g.n - s];
    if xfer.len() != ix.len {
        return out;
    }
    for v in s..g.n {
        for e in g.adj_off[v] as usize..g.adj_off[v + 1] as usize {
            let slot = ix.at[e];
            if slot == NONE {
                continue;
            }
            let to = g.adj_to[e] as usize;
            for (k, d) in (g.adj_off[to] as usize..g.adj_off[to + 1] as usize).enumerate() {
                let x = xfer[slot as usize + k];
                if x > 0.0 {
                    out[g.adj_to[d] as usize - s] += x;
                }
            }
        }
    }
    out
}

/// The transfers in `xfer` (laid out by `ix`) with either end at a route node marked in `sel`
/// (one byte per route node), as triples (route node in, route node out, riders), appended to
/// `out`. Route nodes are indices from 0 (node - n_st), the order of `Loads::seg`.
pub fn transfer_pairs(g: &Graph, ix: &XferIndex, xfer: &[f32], sel: &[u8], out: &mut Vec<f32>) {
    let s = g.n_st;
    if xfer.len() != ix.len || sel.len() != g.n - s {
        return;
    }
    for v in s..g.n {
        let a = sel[v - s] != 0;
        for e in g.adj_off[v] as usize..g.adj_off[v + 1] as usize {
            let slot = ix.at[e];
            if slot == NONE {
                continue;
            }
            let to = g.adj_to[e] as usize;
            for (k, d) in (g.adj_off[to] as usize..g.adj_off[to + 1] as usize).enumerate() {
                let x = xfer[slot as usize + k];
                let w = g.adj_to[d] as usize - s;
                if x > 0.0 && (a || sel[w] != 0) {
                    out.extend([(v - s) as f32, w as f32, x]);
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct FareWork {
    km: Vec<f32>,
    kmw: Vec<f32>,
    fx: Vec<f32>,
    mb: Vec<f32>,
    zw: ZoneWork,
    stops: Vec<f32>,
}

impl FareWork {
    pub fn needed(g: &Graph) -> bool {
        g.fare_curve.per_stop != 0.0 || !g.fare_curve.flat() || !g.rn_base_mul.is_empty() || g.fare_curve.limit.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spread(&mut self, g: &Graph, st: Strategy, dst: usize, col: impl Fn(usize) -> f32 + Copy, counting: bool, dep: &mut Vec<(u32, f32)>, fare: &mut [f32], base: &mut [f32]) {
        let Self { km, kmw, mb, fx, zw, stops } = self;
        let curve = &g.fare_curve;
        let zoned = !curve.zones.is_empty();
        let weighed = !g.rn_kmw.is_empty();
        let hops = if weighed { &g.rn_kmw } else { &g.rn_km };
        let based = !g.rn_base_mul.is_empty();
        let settle = curve.settles();
        let reduced = curve.floor_needed();
        if zoned || reduced {
            zw.run(g, st, dst, &g.rn_km, &g.rn_kmw, dep);
        }
        if reduced {
            zw.trips(g.n_st, km, kmw, stops);
        } else if !curve.flat() || based || settle {
            trip_km(g, st, dst, km, dep);
        }
        if !zoned && !reduced && !curve.flat() {
            board_extra(g, st, dst, col, km, dep, fx, fare);
        }
        if based {
            trip_base_mul(g, st, dst, mb, dep);
            board_base(g, st, dst, col, km, mb, dep, fx, base);
        }
        if settle && weighed && !reduced {
            trip_km_on(g, st, dst, hops, kmw, dep);
        }
        if settle && curve.per_stop != 0.0 && !reduced {
            trip_stops(g, st, dst, zw, stops, dep);
        }
        let weighted = if weighed { &*kmw } else { &*km };
        let price = |src: usize, zones: &ZoneWork| {
            let (k, w) = (km[src], weighted[src]);
            let m = g.base_pair(src, dst) * if based { mb[src] } else { 1.0 };
            let extra = if zoned { zones.extra(src) } else { curve.extra(k) * fare_mul_of(k, w) };
            curve.price(m, k, w, extra, stops.get(src).copied().unwrap_or_default())
        };
        if zoned || reduced {
            zw.spread(g, st, dst, col, hops, if counting { g.xfer_fare } else { 0.0 }, dep, fare, |src, zones| { let p = price(src, zones); p.net * p.hold });
        }
        with_ids!(st, |next, order| {
            if curve.per_stop != 0.0 && !reduced {
                let riders = |src| {
                    let f = col(src);
                    if settle && f != 0.0 { f * price(src, zw).hold } else { f }
                };
                board_hops(g, st, dst, next, order, riders, |r| g.strategy_charge(r, next), dep, fx, fare);
            }
            if settle && !reduced {
                let delta = |src| {
                    let p = price(src, zw);
                    p.rest * (p.hold - 1.0)
                };
                board_extra_in(g, st, dst, next, order, col, weighted, delta, hops, dep, fx, fare);
            }
            if curve.limit.is_some() {
                let fixed = |src| price(src, zw).base_cut;
                board_extra_in(g, st, dst, next, order, col, km, fixed, &g.rn_km, dep, fx, base);
            }
        });
    }
}

/// The fare curve's extra on the trips towards `dst` (`col(src)` riders from each station), each
/// trip's at its station pair's expected km (`trip_km`, already in `km`): the curve's part of the
/// fare that the base and rate leave out, perceived minutes. It is added into `out` per route node
/// by the km ridden from it, so each line a trip rides takes its share by km and none goes below
/// its base and rate (T-1516): each trip's extra a km goes along its strategy as `assign` splits
/// the riders and as `trip_km` counts the km. `q`: scratch.
pub fn board_extra(g: &Graph, st: Strategy, dst: usize, col: impl Fn(usize) -> f32, km: &[f32], dep: &mut Vec<(u32, f32)>, q: &mut Vec<f32>, out: &mut [f32]) {
    let hops = if g.rn_kmw.is_empty() { &g.rn_km } else { &g.rn_kmw };
    with_ids!(st, |next, order| board_extra_in(g, st, dst, next, order, col, km, |src| g.fare_curve.extra(km[src]), hops, dep, q, out))
}

/// T-3578: the base multiplier's part of the trips towards `dst` (`base_extra` on each start
/// station's multiplier in `mb`, `trip_base_mul`), into `out` as `board_extra` puts the curve's: by
/// the plain km ridden from each route node, so a line at 0 still takes its share.
#[allow(clippy::too_many_arguments)]
pub fn board_base(g: &Graph, st: Strategy, dst: usize, col: impl Fn(usize) -> f32, km: &[f32], mb: &[f32], dep: &mut Vec<(u32, f32)>, q: &mut Vec<f32>, out: &mut [f32]) {
    with_ids!(st, |next, order| board_extra_in(g, st, dst, next, order, col, km, |src| g.base_pair(src, dst) * base_extra(g, mb[src]), &g.rn_km, dep, q, out))
}

/// Each trip's `extra(src)` spread along its strategy by `hops` a km of its `km`.
#[allow(clippy::too_many_arguments)]
pub(super) fn board_extra_in<I: Id>(g: &Graph, st: Strategy, dst: usize, next: &[I], order: &[I], col: impl Fn(usize) -> f32, km: &[f32], extra: impl Fn(usize) -> f32, hops: &[f32], dep: &mut Vec<(u32, f32)>, q: &mut Vec<f32>, out: &mut [f32]) {
    let amount = |src: usize| {
        let f = col(src);
        if f == 0.0 || !(km[src] > 0.0) { 0.0 } else { f * extra(src) / km[src] }
    };
    board_hops(g, st, dst, next, order, amount, |r| hops.get(r).copied().unwrap_or(0.0), dep, q, out);
}

#[allow(clippy::too_many_arguments)]
fn board_hops<I: Id>(g: &Graph, st: Strategy, dst: usize, next: &[I], order: &[I], amount: impl Fn(usize) -> f32, hop: impl Fn(usize) -> f32, dep: &mut Vec<(u32, f32)>, q: &mut Vec<f32>, out: &mut [f32]) {
    let (s, n) = (g.n_st, g.n);
    let end = n + st.change.len();
    q.clear();
    q.resize(end, 0.0);
    let mut any = false;
    for src in 0..s {
        if src != dst {
            q[src] = amount(src);
            any |= q[src] != 0.0;
        }
    }
    if !any {
        return;
    }
    let on_train = |v: usize| (s..n).contains(&next[v].ix());
    // the reverse of the settle order: every node is reached after all that feed it
    for &id in order.iter().rev() {
        let id = id.ix();
        let v = q[id];
        if v == 0.0 || id == dst {
            continue;
        }
        if id < s || id >= n {
            departures(g, st.board, st.change, st.share, id, dep);
            let sum: f32 = dep.iter().map(|d| d.1).sum();
            if !(sum > 0.0) {
                continue;
            }
            for &(e, a) in dep.iter() {
                let r = g.adj_to[e as usize] as usize - s;
                let w = v * a / sum;
                if on_train(s + r) {
                    q[s + r] += w;
                } else {
                    // a boarding rides a stop first (T-1055)
                    out[r] += w * hop(r);
                    let nx = g.rn_next[r] as usize;
                    if nx < end {
                        q[nx] += w;
                    }
                }
            }
        } else {
            let nx = next[id].ix();
            if nx >= end {
                continue;
            }
            if on_train(id) {
                out[id - s] += v * hop(id - s);
            }
            q[nx] += v;
        }
    }
}


/// `assign`'s work one destination at a time, each destination's strategy handed in (T-761):
/// destinations taken in station order give `assign`'s loads to the bit. `L` columns (lanes) go in one walk, each
/// with its own loads, those a walk of its own would give, to the bit.
pub struct DestAssign<const L: usize = 1> {
    pub l: [Loads; L],
    pub(super) flow: Vec<[f32; L]>,
    /// T-4041: per station, the riders of the column taken whose first boarding is an inter-city
    /// trip's (`take_entry`), boarded by `Strategy::entry_dep`; empty while none is taken.
    pub(super) eflow: Vec<[f32; L]>,
    // T-176: riders arriving at each station towards this destination, as a list per station
    // and change node (first record, then each record's next): the arriving edge's first slot and
    // the riders, all lanes' together. A station is walked after every node that feeds it, so its list is whole by then.
    pub(super) head: Vec<u32>,
    pub(super) rec: Vec<(u32, f32, u32)>,
    pub(super) use_k: Vec<(u32, f32)>,
    pub(super) dep: Vec<(u32, f32)>,
    pub(super) counting: bool,
    /// The riders the last `take` took (all stations' and lanes' columns together).
    pub(super) taken: f64,
    /// Whether the fare curve's extra is put on the loads (`Loads::rn_fare_x`); on by default.
    pub fares: bool,
    fare_work: FareWork,
}

impl<const L: usize> DestAssign<L> {
    /// `change_nodes`: the most change nodes of a destination to come (more grows the tables);
    /// `counting`: transfers will be counted.
    pub fn new(g: &Graph, change_nodes: usize, counting: bool) -> DestAssign<L> {
        let (s, n) = (g.n_st, g.n);
        DestAssign {
            l: std::array::from_fn(|_| Loads::zero(s, n - s)),
            flow: vec![[0.0; L]; n + change_nodes],
            eflow: vec![],
            head: if counting { vec![NONE; s + change_nodes] } else { vec![] },
            rec: vec![],
            use_k: vec![],
            dep: vec![],
            counting,
            taken: 0.0,
            fares: true,
            fare_work: FareWork::default(),
        }
    }
    /// The riders the last `take` took.
    pub fn taken(&self) -> f64 {
        self.taken
    }
    /// Take destination `dst`'s column of the OD, `col(src)` riders from each station; false
    /// when nobody rides there (there is nothing to walk).
    #[inline(always)]
    pub fn take(&mut self, dst: usize, col: impl Fn(usize) -> [f32; L]) -> bool {
        self.flow.fill([0.0; L]);
        self.eflow.clear();
        self.taken = 0.0;
        let Self { l, flow, taken, .. } = self;
        take_column(l, flow, taken, dst, col)
    }
    /// T-4041: add to the column `take` took towards `dst` the inter-city trips `col(src)`, whose
    /// first boarding is at the planned waits (`Strategy::entry_dep`); false when it adds none.
    pub fn take_entry(&mut self, dst: usize, col: impl Fn(usize) -> [f32; L]) -> bool {
        self.eflow.resize(self.l[0].entry.len(), [0.0; L]);
        let Self { l, eflow, taken, .. } = self;
        take_column(l, eflow, taken, dst, col)
    }
    /// Walk the column taken towards `dst` along its strategy.
    pub fn walk(&mut self, g: &Graph, dst: usize, st: Strategy, xf: Option<(&XferIndex, &mut [f32])>) {
        let (s, n) = (g.n_st, g.n);
        let np = st.change.len();
        if self.flow.len() < n + np {
            self.flow.resize(n + np, [0.0; L]);
        }
        if self.counting {
            if self.head.len() < s + np {
                self.head.resize(s + np, NONE);
            }
            self.head.fill(NONE);
            self.rec.clear();
        }
        // T-3718: riders whose trip starts with a walk board at the station walked to (their entry
        // stays where the trip starts, as an exit after a walk is counted where it ends)
        st.fold_start(&mut self.flow);
        let entering = !self.eflow.is_empty();
        if entering {
            st.fold_start(&mut self.eflow);
            // (the fares below spread an inter-city start's along the plain strategy: a lie in where
            // income lands, not in what a trip pays)
            for (f, e) in self.flow.iter_mut().zip(&self.eflow) {
                add_lanes(f, e);
            }
        }
        if self.fares && FareWork::needed(g) {
            let flow = &self.flow;
            for (i, l) in self.l.iter_mut().enumerate() {
                self.fare_work.spread(g, st, dst, |src| flow[src][i], xf.is_some(), &mut self.dep, &mut l.rn_fare_x, &mut l.rn_base_x);
            }
        }
        if entering {
            self.board_entries(g, st);
        }
        let mut w = DestWalk { g, s, n, dst, bits: st.board, cn: st.change, sh: st.share, flow: &mut self.flow, l: &mut self.l, head: &mut self.head, rec: &mut self.rec, use_k: &mut self.use_k, dep: &mut self.dep, xf };
        match (st.next, st.order) {
            (NodeIds::Short(next), NodeIds::Short(order)) => w.run(next, order),
            (NodeIds::Long(next), NodeIds::Long(order)) => w.run(next, order),
            _ => unreachable!("a destination's ids in two widths"),
        }
    }

    /// T-4041: the inter-city starts in `eflow` (also in `flow`) boarded where the strategy's
    /// planned-wait departures differ from its own, as the walk boards a station's riders.
    fn board_entries(&mut self, g: &Graph, st: Strategy) {
        let s = g.n_st;
        let next = |v: usize| match st.next {
            NodeIds::Short(x) => x[v].ix(),
            NodeIds::Long(x) => x[v].ix(),
        };
        for v in st.entry_dep.st.iter() {
            let f = std::mem::replace(&mut self.eflow[v], [0.0; L]);
            if f == [0.0; L] {
                continue;
            }
            add_lanes(&mut self.flow[v], &f.map(|f| -f));
            for (l, f) in self.l.iter_mut().zip(f) {
                l.board[v] += f;
            }
            for (r, sh) in st.entry_dep.of(v).unwrap() {
                let x = f.map(|f| f * sh);
                let nx = next(s + r);
                let rides = nx >= s && nx < g.n;
                // a boarding rides a stop first (T-1055)
                add_lanes(&mut self.flow[if rides { s + r } else { g.rn_next[r] as usize }], &x);
                for (l, x) in self.l.iter_mut().zip(x) {
                    l.rn_board[r] += x;
                    l.pax_min -= (x * g.stay_min(r)) as f64;
                    if !rides {
                        l.seg[r] += x;
                        l.pax_min += (x * g.rn_ride[r]) as f64;
                    }
                }
            }
        }
        self.eflow.clear();
    }
}

#[inline(always)]
pub(crate) fn add_lanes<const L: usize>(a: &mut [f32; L], b: &[f32; L]) {
    for k in 0..L {
        a[k] += b[k];
    }
}

/// A column of riders by station, each lane's own, added to `flow` and to the lanes' entries and exits.
#[inline(always)]
fn take_column<const L: usize>(l: &mut [Loads; L], flow: &mut [[f32; L]], taken: &mut f64, dst: usize, col: impl Fn(usize) -> [f32; L]) -> bool {
    let mut total = [0.0; L];
    for src in 0..l[0].entry.len() {
        let v = col(src);
        add_lanes(&mut flow[src], &v);
        add_lanes(&mut total, &v);
        for (l, v) in l.iter_mut().zip(v) {
            l.entry[src] += v;
        }
    }
    for (l, t) in l.iter_mut().zip(total) {
        l.exit[dst] += t;
        *taken += t as f64;
    }
    total != [0.0; L]
}

/// One destination's part of `assign_od`: its flows walked back along the settle order.
pub(super) struct DestWalk<'a, const L: usize> {
    pub(super) g: &'a Graph,
    pub(super) s: usize,
    pub(super) n: usize,
    pub(super) dst: usize,
    pub(super) bits: &'a [u64],
    pub(super) cn: &'a ChangeNodes,
    pub(super) sh: &'a Shares,
    pub(super) flow: &'a mut [[f32; L]],
    pub(super) l: &'a mut [Loads; L],
    pub(super) head: &'a mut [u32],
    pub(super) rec: &'a mut Vec<(u32, f32, u32)>,
    pub(super) use_k: &'a mut Vec<(u32, f32)>,
    /// The departures a station or change node accepts, (edge, trains an hour), in edge order.
    pub(super) dep: &'a mut Vec<(u32, f32)>,
    pub(super) xf: Option<(&'a XferIndex, &'a mut [f32])>,
}

/// The departures station or change node `v` accepts towards a destination, (boarding edge, the
/// share of its riders that take it, T-4041) in edge order, into `dep`; returns the station. The
/// other edges' shares are 0 and add nothing, so these alone give the sums over every edge, to the
/// bit (T-581).
#[inline(always)]
pub(crate) fn departures(g: &Graph, bits: &[u64], cn: &ChangeNodes, sh: &Shares, v: usize, dep: &mut Vec<(u32, f32)>) -> usize {
    let s = g.n_st;
    if v < s {
        station_departures(g, bits, sh, v, dep);
        v
    } else {
        dep.clear();
        let k = v - g.n;
        let st = cn.station(k);
        let e0 = g.adj_off[st] as usize;
        for (w, &b) in cn.words(k).iter().enumerate() {
            let mut b = b;
            while b != 0 {
                let e = e0 + 64 * w + b.trailing_zeros() as usize;
                b &= b - 1;
                dep.push((e as u32, 1.0));
            }
        }
        put_shares(g, sh, v, dep);
        st
    }
}

/// `departures` at station `v`.
#[inline(always)]
pub(crate) fn station_departures(g: &Graph, bits: &[u64], sh: &Shares, v: usize, dep: &mut Vec<(u32, f32)>) {
    let s = g.n_st;
    dep.clear();
    for e in g.adj_off[v] as usize..g.adj_off[v + 1] as usize {
        if accepted(bits, g, g.adj_to[e] as usize - s) != 0.0 {
            dep.push((e as u32, 1.0));
        }
    }
    put_shares(g, sh, v, dep);
}

/// Node `v`'s departures in `dep` given their shares, where it accepts more than one; a share of 0
/// (a line never first) is left out.
#[inline(always)]
fn put_shares(g: &Graph, sh: &Shares, v: usize, dep: &mut Vec<(u32, f32)>) {
    if dep.len() < 2 {
        return;
    }
    match sh.first(v) {
        Some(i) => {
            for (j, x) in dep.iter_mut().enumerate() {
                x.1 = sh.val[i + j];
            }
            dep.retain(|x| x.1 > 0.0);
        }
        None => {
            // a strategy made with no shares: by trains an hour
            debug_assert!(sh.is_empty(), "T-4041: node {v} accepts {} departures and has no shares", dep.len());
            for x in dep.iter_mut() {
                x.1 = g.rn_tph[g.adj_to[x.0 as usize] as usize - g.n_st];
            }
        }
    }
}

impl<const L: usize> DestWalk<'_, L> {
    #[inline(always)]
    pub(super) fn run<I: Id>(&mut self, next: &[I], order: &[I]) {
        let DestWalk { g, s, n, dst, bits, cn, sh, ref mut flow, ref mut l, ref mut head, ref mut rec, ref mut use_k, ref mut dep, ref mut xf } = *self;
        let end = n + cn.len();
        for &v in order.iter().skip(1).rev() {
            let v = v.ix();
            let f = flow[v];
            if f == [0.0; L] { continue; }
            if v < s || v >= n {
                // a station, or a change node boarding at its station (head slot s + k)
                let st = departures(g, bits, cn, sh, v, dep);
                let hx = if v < s { v } else { s + v - n };
                let sum: f32 = dep.iter().map(|x| x.1).sum();
                if sum == 0.0 { continue; }
                for (l, f) in l.iter_mut().zip(f) {
                    l.board[st] += f;
                }
                for &(e, a) in dep.iter() {
                    let to = g.adj_to[e as usize] as usize;
                    let r = to - s;
                    let share = f.map(|f| f * a / sum);
                    let nx = next[to].ix();
                    let rides = nx >= s && nx < n;
                    // riders on board leave here, but a boarding rides a stop first (T-1055)
                    add_lanes(&mut flow[if rides { to } else { g.rn_next[r] as usize }], &share);
                    for (l, x) in l.iter_mut().zip(share) {
                        l.rn_board[r] += x;
                        // M211: who boards here doesn't pay the stop's extra time, in `rn_ride` for everyone aboard
                        l.pax_min -= (x * g.stay_min(r)) as f64;
                        if !rides {
                            l.seg[r] += x;
                            l.pax_min += (x * g.rn_ride[r]) as f64;
                        }
                    }
                }
                if head.get(hx).is_some_and(|&h| h != NONE) {
                    // the riders who arrived here leave by the departures as everyone here does
                    // (only the useful ones: about half go the wrong way for this destination)
                    use_k.clear();
                    for &(e, b) in dep.iter() {
                        if b > 0.0 {
                            use_k.push((e - g.adj_off[st], b / sum));
                        }
                    }
                    let x = &mut xf.as_mut().unwrap().1;
                    let mut i = head[hx];
                    while i != NONE {
                        let (at, fin, nx) = rec[i as usize];
                        for &(k, share) in use_k.iter() {
                            x[(at + k) as usize] += fin * share;
                        }
                        i = nx;
                    }
                }
            } else {
                let to = next[v].ix();
                if to >= end { continue; }
                add_lanes(&mut flow[to], &f);
                if to >= s && to < n {
                    for (l, f) in l.iter_mut().zip(f) {
                        l.seg[v - s] += f;
                        l.pax_min += (f * g.rn_ride[v - s]) as f64;
                    }
                } else {
                    // Walking transfers alight at the route node's station, not the walk's end.
                    for (l, f) in l.iter_mut().zip(f) {
                        l.alight[g.rn_station[v - s] as usize] += f;
                        l.rn_alight[v - s] += f;
                    }
                    let (st, hx) = if to < s { (to, to) } else { (cn.station(to - n), s + to - n) };
                    if st != dst {
                        if let Some((ix, _)) = xf.as_ref() {
                            let e = (g.adj_off[v] as usize..g.adj_off[v + 1] as usize).find(|&e| g.adj_to[e] as usize == st).unwrap();
                            rec.push((ix.at[e], f.iter().sum(), head[hx]));
                            head[hx] = (rec.len() - 1) as u32;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 7. Crowding

pub struct CrowdStats {
    pub segs_over_seats: usize,
    pub segs: usize,
    pub max_load_of_crush: f32,
    /// Rider-weighted percentiles of the penalty factor minus one.
    pub p50: f32,
    pub p90: f32,
}

/// Penalty per segment: 1 + alpha x(1+x)/2, x = max(load - start, 0) / (rated - start), per hour
/// at the peak hour, start the larger of the seats and `crowd_start` x the rated load (a bus's start
/// is `network::BUS_CROWD_START`, over the span a train's has, T-2922) (T-710:
/// riders mind crowding only near full). The same curve runs on past the rated load to crush,
/// 1.5 times rated (T-2186): 3 at rated, about 10.8 at crush at the default start. Never saturates
/// (memory note on crowding).
pub fn crowd_factors(g: &Graph, net: &Network, loads: &Loads, p: &Params) -> (Vec<f32>, CrowdStats) {
    let nr = g.rn_line.len();
    let mut fac = vec![1.0f32; nr];
    let mut st = CrowdStats { segs_over_seats: 0, segs: 0, max_load_of_crush: 0.0, p50: 0.0, p90: 0.0 };
    let mut wv: Vec<(f32, f32)> = vec![];
    for r in 0..nr {
        if g.rn_ride[r] == 0.0 {
            continue;
        }
        st.segs += 1;
        let l = g.rn_line[r] as usize;
        let tph = net.line_tph(l, p.period);
        let seats = tph * net.line_seats[l];
        let crush = tph * net.line_crush[l];
        let hour = loads.seg[r] / p.period_hours * p.peak_hour_factor;
        // Excess demand for a cabin costs waiting time only. Nobody stands aboard.
        if net.line_kind.get(l) != Some(&LineKind::Cable) {
            let rated = tph * net.rated(l);
            let (start, span) = if net.bus_line(l) {
                (seats.max(crate::demand::network::BUS_CROWD_START * rated), (1.0 - p.crowd_start) * rated)
            } else {
                let start = seats.max(p.crowd_start * rated);
                (start, rated - start)
            };
            let x = ((hour - start) / span).max(0.0);
            fac[r] = 1.0 + p.crowd_alpha * x * (1.0 + x) / 2.0;
        }
        if hour > seats {
            st.segs_over_seats += 1;
        }
        st.max_load_of_crush = st.max_load_of_crush.max(hour / crush);
        if loads.seg[r] > 0.0 {
            wv.push((fac[r] - 1.0, loads.seg[r] * g.rn_ride[r]));
        }
    }
    wv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let tot: f32 = wv.iter().map(|e| e.1).sum();
    let (mut acc, mut p50, mut p90) = (0.0f32, None, None);
    for &(v, w) in &wv {
        acc += w;
        if p50.is_none() && acc >= 0.5 * tot {
            p50 = Some(v);
        }
        if p90.is_none() && acc >= 0.9 * tot {
            p90 = Some(v);
        }
    }
    st.p50 = p50.unwrap_or(0.0);
    st.p90 = p90.unwrap_or(0.0);
    (fac, st)
}

/// Method of successive averages: `avg += (new - avg) / (round + 1)`.
pub fn msa(avg: &mut [f32], new: &[f32], round: usize) {
    msa_w(avg, new, 1.0 / (round as f32 + 1.0));
}

/// `msa` at weight `w` for the new pass.
pub fn msa_w(avg: &mut [f32], new: &[f32], w: f32) {
    for (a, &n) in avg.iter_mut().zip(new) {
        *a += (n - *a) * w;
    }
}

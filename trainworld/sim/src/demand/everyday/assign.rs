//! The outings' assignment: every purpose's trips in one walk of each destination's strategy, a lane a purpose.
use super::NONE;
use crate::demand::kernel::*;

/// One lane per purpose kind in the everyday assignment (T-433), `KIND_COUNT` of them.
pub(super) const LANES: usize = 8;
type Lanes = [f32; LANES];
const ZERO: Lanes = [0.0; LANES];

/// Each purpose's station-pair trips by destination station (T-433): for kind k and destination
/// b, entries `off[k][b]..off[k][b + 1]` of `src[k]` and `trips[k]`, origins ascending. `off[k]` is
/// empty for a kind with no trips.
pub(super) struct Columns {
    pub(super) off: Vec<Vec<u32>>,
    pub(super) src: Vec<Vec<u32>>,
    pub(super) trips: Vec<Vec<f32>>,
    /// The origin rows of `od` written since the last `pack`.
    pub(super) rows: Vec<bool>,
}

impl Columns {
    pub(super) fn new(kinds: usize, k: usize) -> Columns {
        Columns { off: vec![vec![]; kinds], src: vec![vec![]; kinds], trips: vec![vec![]; kinds], rows: vec![false; k] }
    }
    /// Moves one kind's trips out of `od`, by start and end place in `pl`, leaving it zero. Counted, then placed
    /// in arrays of the kind's own exact length, so packing copies nothing: the everyday pass sets
    /// a solving worker's peak (T-3160).
    ///
    /// Both passes test `to_bits() != 0` (integer comparison) rather than `!= 0.0`: on 32-bit ARM
    /// WebAssembly, an auto-vectorised `f32x4.ne` (NEON) flushes subnormals to zero while scalar
    /// `f32.ne` (VFP) keeps them, making the placing pass write past the counted length (T-4390).
    pub(super) fn pack(&mut self, od: &mut [f32], pl: &Places, kind: usize) {
        debug_assert!(self.off[kind].is_empty(), "the pairs are stored purpose by purpose");
        let (s, k) = (pl.at.len(), pl.len());
        let mut off = vec![0u32; s + 1];
        for (a, row) in od.chunks_exact(k).enumerate() {
            if self.rows[a] {
                for (v, &b) in row.iter().zip(pl.st.iter()) {
                    off[b as usize + 1] += (v.to_bits() != 0) as u32;
                }
            }
        }
        for b in 0..s {
            off[b + 1] += off[b];
        }
        let n = off[s] as usize;
        let (mut src, mut trips) = (vec![0u32; n], vec![0f32; n]);
        let mut at = off.clone();
        for ((a, row), &from) in od.chunks_exact_mut(k).enumerate().zip(pl.st.iter()) {
            if !std::mem::take(&mut self.rows[a]) {
                continue;
            }
            for (v, &b) in row.iter_mut().zip(pl.st.iter()) {
                if v.to_bits() != 0 {
                    let j = at[b as usize] as usize;
                    (src[j], trips[j]) = (from, *v);
                    at[b as usize] += 1;
                    *v = 0.0;
                }
            }
        }
        (self.off[kind], self.src[kind], self.trips[kind]) = (off, src, trips);
    }
}

/// `Loads` with a lane per purpose kind.
pub(super) struct LaneLoads {
    seg: Vec<Lanes>,
    board: Vec<Lanes>,
    alight: Vec<Lanes>,
    rn_board: Vec<Lanes>,
    rn_alight: Vec<Lanes>,
    entry: Vec<Lanes>,
    exit: Vec<Lanes>,
    pax_min: [f64; LANES],
    dropped: [f64; LANES],
    /// `Loads::rn_fare_x` of every purpose together
    pub(super) rn_fare_x: Vec<f32>,
    /// `Loads::rn_base_x` of every purpose together
    pub(super) rn_base_x: Vec<f32>,
}

impl LaneLoads {
    fn zero(s: usize, nr: usize) -> LaneLoads {
        LaneLoads { seg: vec![ZERO; nr], board: vec![ZERO; s], alight: vec![ZERO; s], rn_board: vec![ZERO; nr], rn_alight: vec![ZERO; nr], entry: vec![ZERO; s], exit: vec![ZERO; s], pax_min: [0.0; LANES], dropped: [0.0; LANES], rn_fare_x: vec![0.0; nr], rn_base_x: vec![0.0; nr] }
    }
    pub(super) fn lane(&self, k: usize) -> Loads {
        let f = |v: &[Lanes]| v.iter().map(|x| x[k]).collect();
        Loads { seg: f(&self.seg), board: f(&self.board), alight: f(&self.alight), rn_board: f(&self.rn_board), rn_alight: f(&self.rn_alight), entry: f(&self.entry), exit: f(&self.exit), pax_min: self.pax_min[k], dropped: self.dropped[k], rn_fare_x: vec![0.0; self.seg.len()], rn_base_x: vec![0.0; self.seg.len()] }
    }
}

trait NodeIx: Copy {
    fn ix(self) -> usize;
}
impl NodeIx for u16 {
    #[inline(always)]
    fn ix(self) -> usize {
        self as usize
    }
}
impl NodeIx for u32 {
    #[inline(always)]
    fn ix(self) -> usize {
        self as usize
    }
}

/// `kernel::assign_od` for every purpose in one walk of each destination's strategy
/// (T-433): each lane does the kernel's `DestWalk` arithmetic in its order, so lane k is the
/// assignment of kind k's trips alone to the bit (`lanes_match_the_kernel_assignment` checks it;
/// a change to `DestWalk` is made here too). The transfers count every purpose's riders together,
/// their lanes summed before the split onto departures (DECISIONS.md, T-433).
pub(super) fn assign_lanes(g: &Graph, sk: &Skims, cols: &Columns, ix: &XferIndex, xfer: &mut [f32]) -> LaneLoads {
    let (s, n) = (sk.s, sk.n);
    let mut l = LaneLoads::zero(s, n - s);
    let np = sk.most_change_nodes();
    let mut flow = vec![ZERO; n + np];
    let mut head = vec![NONE; s + np];
    let mut rec: Vec<(u32, f32, u32)> = vec![];
    let mut use_k: Vec<(u32, f32)> = vec![];
    let mut dep: Vec<(u32, f32)> = vec![];
    let mut fare_work = FareWork::default();
    let fares = FareWork::needed(g);
    let used: Vec<(usize, &[u32], &[u32], &[f32])> = cols.off.iter().enumerate().filter(|(_, o)| !o.is_empty()).map(|(k, o)| (k, &o[..], &cols.src[k][..], &cols.trips[k][..])).collect();
    for dst in 0..s {
        let mut total = ZERO;
        for &(k, off, srcs, trips) in &used {
            for j in off[dst] as usize..off[dst + 1] as usize {
                let (src, v) = (srcs[j] as usize, trips[j]);
                flow[src][k] = v;
                l.entry[src][k] += v;
                total[k] += v;
            }
        }
        add_lanes(&mut l.exit[dst], &total);
        let slot = sk.slot[dst];
        if slot == NONE {
            for k in 0..LANES {
                l.dropped[k] += total[k] as f64;
            }
            note_dropped(dst, total.iter().map(|&x| x as f64).sum());
        }
        if total != ZERO && slot != NONE {
            let slot = slot as usize;
            head.fill(NONE);
            rec.clear();
            // T-3718: as the kernel's `DestAssign::walk`, riders starting with a walk board where it ends
            // (all taken before any is put, so none walks on from a station that walks too)
            let start = &sk.start[slot];
            if !start.is_empty() {
                let took: Vec<Lanes> = start.iter().map(|&(a, _)| std::mem::replace(&mut flow[a as usize], ZERO)).collect();
                for (&(_, b), f) in start.iter().zip(&took) {
                    add_lanes(&mut flow[b as usize], f);
                }
            }
            if fares {
                fare_work.spread(g, sk.strategy(slot), dst, |src| flow[src].iter().sum(), true, &mut dep, &mut l.rn_fare_x, &mut l.rn_base_x);
            }
            let mut w = LaneWalk { g, s, n, dst, bits: &sk.board[slot][..], cn: &sk.change[slot], sh: &sk.share[slot], flow: &mut flow, l: &mut l, head: &mut head, rec: &mut rec, use_k: &mut use_k, dep: &mut dep, ix, xfer: &mut *xfer };
            match (&sk.next[slot], &sk.order[slot]) {
                (NodeIds::Short(next), NodeIds::Short(order)) => w.run(next, order),
                (NodeIds::Long(next), NodeIds::Long(order)) => w.run(next, order),
                _ => unreachable!("a destination's ids in two widths"),
            }
        }
        // the walk leaves zero every node it took flow from; the rest set here
        flow[dst] = ZERO;
        for &(_, off, srcs, _) in &used {
            for j in off[dst] as usize..off[dst + 1] as usize {
                flow[srcs[j] as usize] = ZERO;
            }
        }
        debug_assert!(flow.iter().all(|f| *f == ZERO));
    }
    l
}

struct LaneWalk<'a> {
    g: &'a Graph,
    s: usize,
    n: usize,
    dst: usize,
    bits: &'a [u64],
    cn: &'a ChangeNodes,
    sh: &'a Shares,
    flow: &'a mut [Lanes],
    l: &'a mut LaneLoads,
    head: &'a mut [u32],
    rec: &'a mut Vec<(u32, f32, u32)>,
    use_k: &'a mut Vec<(u32, f32)>,
    dep: &'a mut Vec<(u32, f32)>,
    ix: &'a XferIndex,
    xfer: &'a mut [f32],
}

impl LaneWalk<'_> {
    #[inline(always)]
    fn run<I: NodeIx>(&mut self, next: &[I], order: &[I]) {
        let LaneWalk { g, s, n, dst, bits, cn, sh, ref mut flow, ref mut l, ref mut head, ref mut rec, ref mut use_k, ref mut dep, ix, ref mut xfer } = *self;
        let end = n + cn.len();
        for &v in order.iter().skip(1).rev() {
            let v = v.ix();
            let f = flow[v];
            if f == ZERO {
                continue;
            }
            flow[v] = ZERO;
            if v < s || v >= n {
                let st = departures(g, bits, cn, sh, v, dep);
                let hx = if v < s { v } else { s + v - n };
                let sum: f32 = dep.iter().map(|x| x.1).sum();
                if sum == 0.0 {
                    continue;
                }
                add_lanes(&mut l.board[st], &f);
                for &(e, a) in dep.iter() {
                    let to = g.adj_to[e as usize] as usize;
                    let share: Lanes = std::array::from_fn(|k| f[k] * a / sum);
                    add_lanes(&mut l.rn_board[to - s], &share);
                    let stay = g.stay_min(to - s);
                    for k in 0..LANES {
                        l.pax_min[k] -= (share[k] * stay) as f64;
                    }
                    let nx = next[to].ix();
                    if nx >= s && nx < n {
                        add_lanes(&mut flow[to], &share);
                    } else {
                        // as the kernel's DestWalk: a boarding rides a stop first (T-1055)
                        let r = to - s;
                        add_lanes(&mut flow[g.rn_next[r] as usize], &share);
                        add_lanes(&mut l.seg[r], &share);
                        let ride = g.rn_ride[r];
                        for k in 0..LANES {
                            l.pax_min[k] += (share[k] * ride) as f64;
                        }
                    }
                }
                if head[hx] != NONE {
                    use_k.clear();
                    for &(e, b) in dep.iter() {
                        if b > 0.0 {
                            use_k.push((e - g.adj_off[st], b / sum));
                        }
                    }
                    let mut i = head[hx];
                    while i != NONE {
                        let (at, fin, nx) = rec[i as usize];
                        for &(k, share) in use_k.iter() {
                            xfer[(at + k) as usize] += fin * share;
                        }
                        i = nx;
                    }
                }
            } else {
                let to = next[v].ix();
                if to >= end {
                    continue;
                }
                add_lanes(&mut flow[to], &f);
                if to >= s && to < n {
                    add_lanes(&mut l.seg[v - s], &f);
                    let ride = g.rn_ride[v - s];
                    for k in 0..LANES {
                        l.pax_min[k] += (f[k] * ride) as f64;
                    }
                } else {
                    add_lanes(&mut l.alight[g.rn_station[v - s] as usize], &f);
                    add_lanes(&mut l.rn_alight[v - s], &f);
                    let (st, hx) = if to < s { (to, to) } else { (cn.station(to - n), s + to - n) };
                    if st != dst {
                        let e = (g.adj_off[v] as usize..g.adj_off[v + 1] as usize).find(|&e| g.adj_to[e] as usize == st).unwrap();
                        rec.push((ix.at[e], f.iter().fold(0.0, |a, &b| a + b), head[hx]));
                        head[hx] = (rec.len() - 1) as u32;
                    }
                }
            }
        }
    }
}

/// T-2196: the fans' rides on the ferries (`FanCosts`), per purpose kind and port pair: riders, those
/// whose trip starts at the port boarded and those whose trip ends at the port left. Their rides
/// to and from the ports are in the assignment's station pairs; here each ride is put on the ferry's
/// route nodes, and the stations' entries and exits are set right (the rides to and from the ports
/// counted a trip each).
pub(super) fn add_fan_rides(g: &Graph, fc: &FanCosts, rides: &[[f32; 3]], l: &mut LaneLoads) {
    let s = g.n_st;
    let np = fc.np();
    for (at, &[x, from, to]) in rides.iter().enumerate() {
        if x == 0.0 {
            continue;
        }
        let (k, ij) = (at / (np * np), at % (np * np));
        let (p, q) = (fc.ports[ij / np] as usize, fc.ports[ij % np] as usize);
        let (rb, ra) = (fc.ride[ij].0 as usize, fc.ride[ij].1 as usize);
        fc.add_fare(ij, x, &mut l.rn_fare_x);
        l.board[p][k] += x;
        l.rn_board[rb][k] += x;
        let mut r = rb;
        while r != ra {
            l.seg[r][k] += x;
            l.pax_min[k] += (x * g.rn_ride[r]) as f64;
            r = g.rn_next[r] as usize - s;
        }
        l.alight[q][k] += x;
        l.rn_alight[ra][k] += x;
        l.entry[p][k] += from;
        l.exit[p][k] = (l.exit[p][k] - (x - from)).max(0.0);
        l.exit[q][k] += to;
        l.entry[q][k] = (l.entry[q][k] - (x - to)).max(0.0);
    }
}

// docs/demand-runtime.md "Fare calculation" and docs/demand-runtime.md "Ferry fans".
#[test]
fn stop_fares_on_fans_sailings() {
    use crate::demand::api::FareInputs;
    let mut net = common_test_net(&[&[0, 1, 2]], &[12.], &[30.]);
    net.line_kind = vec![crate::demand::network::LineKind::Ferry];
    let p = Params { xfer_walk_m: 0., fare_w: 1., fare_min: 2., ..Params::default() };
    let pl = Places::of(&[true; 4]);
    for (rate, first, last, change) in [
        (0., 1., 1., 0.), (-0.25, 1., 1., -0.25), (0.5, 1., 1., 0.5),
        (-10., 2., 0., -2.), (-10., 1., 1., -1.), (-10., 1., 10., -1.),
    ] {
        let mut g = service_graph(&net, &p, rate != 0., None);
        let zones = FareZones { st: vec![257; 4], off: vec![0, 0], ..Default::default() };
        FareInputs { per_stop: rate, per_km: 1., km: vec![first, last, 0., last, first, 0.], base_mul: vec![2.; 6],
            curve: vec![0., 2., 1., 3., 2., 3., 3., 5.], zones, ..Default::default() }.put(&mut g, &p);
        set_crowding(&mut g, &[1.; 6]);
        let sk = skims(&g, &p);
        let fans = CommuteFans::new(&g, &p, &sk, &net.line_kind, &pl, &[], |_| true).expect("fans");
        let fc = &fans.fc;
        let mut rides = vec![[0.; 3]; fc.np() * fc.np()];
        rides[2] = [1.; 3];
        let mut work = Loads::zero(4, 6);
        fans.add_rides(&g, &rides, &mut work);
        let mut other = LaneLoads::zero(4, 6);
        add_fan_rides(&g, fc, &rides, &mut other);
        assert!((fc.cost[2] - (2.5 + 60. * 0.1 + first + last + change)).abs() < 0.001, "{}", fc.cost[2]);
        for paid in [work.rn_fare_x, other.rn_fare_x] {
            assert_eq!(paid.iter().sum::<f32>(), change);
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test switch (T-433): every pass also assigns each purpose alone with the kernel and
    /// compares.
    pub(super) static CHECK_LANES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Lane k of `lanes` against `kernel::assign` of kind k's trips alone, to the bit; the transfers
/// against the kernel's, purpose after purpose, to f32 rounding.
#[cfg(test)]
pub(super) fn check_lanes(g: &Graph, sk: &Skims, cols: &Columns, ix: &XferIndex, lanes: &LaneLoads, xfer: &[f32]) {
    let s = sk.s;
    let mut want = vec![0.0f32; ix.len];
    for (k, off) in cols.off.iter().enumerate() {
        if off.is_empty() {
            continue;
        }
        let mut od = vec![0.0f32; s * s];
        for b in 0..s {
            for j in off[b] as usize..off[b + 1] as usize {
                od[cols.src[k][j] as usize * s + b] = cols.trips[k][j];
            }
        }
        let r = assign_with_transfers(g, sk, &od, ix, &mut want);
        let got = lanes.lane(k);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (name, a, b) in [("seg", &r.seg, &got.seg), ("board", &r.board, &got.board), ("alight", &r.alight, &got.alight), ("rn_board", &r.rn_board, &got.rn_board), ("rn_alight", &r.rn_alight, &got.rn_alight), ("entry", &r.entry, &got.entry), ("exit", &r.exit, &got.exit)] {
            assert_eq!(bits(a), bits(b), "kind {k}: {name}");
        }
        assert_eq!(r.pax_min.to_bits(), got.pax_min.to_bits(), "kind {k}: pax_min");
    }
    for (a, b) in want.iter().zip(xfer) {
        assert!((a - b).abs() <= 1e-5 * a.abs().max(1e-3), "transfers {a} against {b}");
    }
}

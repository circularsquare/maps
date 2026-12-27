use super::*;
use super::market::{end_shares, PairEnd, Shares};
use std::sync::Arc;

pub(super) struct Shown {
    pub(super) sig: String,
    pub(super) mask: u32,
    pub(super) periods: [Option<RailFigures>; PERIODS],
    pub(super) tables: Option<Box<PairTables>>,
}

pub(super) struct RailFigures {
    pub(super) pair_rail: Arc<Vec<f32>>,
    pub(super) c_frac: Arc<Vec<f32>>,
    pub(super) e_frac: Arc<Vec<f32>>,
}

pub(super) struct PairTables {
    pub(super) pairs: Vec<Pair>,
    pub(super) served: Vec<usize>,
    pub(super) served_at: Vec<u32>,
    pub(super) served_comp: Vec<Vec<u32>>,
    pub(super) cpairs: Vec<CPair>,
    pub(super) epairs: Vec<EPairOn>,
    chunk: f64,
}

/// The rail figures an answer reads, with the pairs they index: the network's in hand or the kept final's.
pub(super) struct RailView<'a> {
    pub(super) mask: u32,
    pub(super) pairs: &'a [Pair],
    pub(super) served: &'a [usize],
    pub(super) served_at: &'a [u32],
    pub(super) served_comp: &'a [Vec<u32>],
    pub(super) cpairs: &'a [CPair],
    pub(super) epairs: &'a [EPairOn],
    pub(super) chunk: f64,
    pub(super) periods: [Option<RailShares<'a>>; PERIODS],
}

#[derive(Clone, Copy)]
pub(super) struct RailShares<'a> {
    pub(super) pair_rail: &'a [f32],
    pub(super) c_frac: &'a [f32],
    pub(super) e_frac: &'a [f32],
}

impl RailView<'_> {
    /// Everyday pair `i`'s share by rail in a period.
    pub(super) fn e_share(&self, per: RailShares<'_>, i: usize) -> f64 {
        per.e_frac.get(setup::epair_of(self.epairs, i) as usize).copied().unwrap_or(0.) as f64
    }
}

impl IntercityApi {
    pub(super) fn rail_view<'a>(&'a self, shown: Option<&'a Shown>) -> RailView<'a> {
        let periods = std::array::from_fn(|q| match shown {
            Some(h) => h.periods[q].as_ref().map(|p| RailShares { pair_rail: &p.pair_rail, c_frac: &p.c_frac, e_frac: &p.e_frac }),
            None => self.per(q).map(|p| RailShares { pair_rail: &p.pair_rail, c_frac: &p.c_frac, e_frac: &p.e_frac }),
        });
        let mask = shown.map_or_else(|| self.solved_mask(), |h| h.mask);
        match shown.and_then(|h| h.tables.as_deref()) {
            Some(t) => RailView {
                mask, periods, pairs: &t.pairs, served: &t.served, served_at: &t.served_at, served_comp: &t.served_comp,
                cpairs: &t.cpairs, epairs: &t.epairs, chunk: t.chunk,
            },
            None => RailView {
                mask, periods, pairs: &self.pairs, served: &self.served, served_at: &self.served_at, served_comp: &self.served_comp,
                cpairs: &self.cpairs, epairs: &self.epairs, chunk: self.chunk,
            },
        }
    }

    // The kept figures use the live indices until the first rebuild.
    pub(super) fn displace_pairs(&mut self) {
        use std::mem::take;
        let Some(h) = self.shown.as_mut().filter(|h| h.tables.is_none()) else { return };
        h.tables = Some(Box::new(PairTables {
            pairs: take(&mut self.pairs), served: take(&mut self.served), served_at: take(&mut self.served_at),
            served_comp: take(&mut self.served_comp), cpairs: take(&mut self.cpairs), epairs: take(&mut self.epairs),
            chunk: self.chunk,
        }));
    }
}

/// A longer trip's legs, there and back (the app's `LONG_LEGS`): `zone_legs` is in legs, a selection's
/// answer in trips.
pub(super) const LEGS_OF_LONG: f64 = 2.;

/// T-2747: a far zone's numbers in a selection's answer: (all, rail) of the longer trips starting
/// in the selection and of those ending there, the same of the commutes, then per `E_CROSS` kind
/// (legs, rail legs, walking legs) at the home end and at the activity end; then, from `SEL_HOL`, the
/// holiday part of the first four.
pub(super) const SEL_Z: usize = SEL_HOL + 4;
pub(super) const SEL_HOL: usize = 8 + 6 * E_CROSS.len();

/// T-2747: numbers by global zone, only the zones an answer reaches.
pub(super) struct ByGid<const W: usize> {
    slot: HashMap<u32, u32>,
    gid: Vec<u32>,
    v: Vec<[f64; W]>,
}
impl<const W: usize> ByGid<W> {
    fn new() -> Self {
        ByGid { slot: HashMap::new(), gid: vec![], v: vec![] }
    }
    fn reserve(&mut self, n: usize) {
        self.slot.reserve(n);
        self.gid.reserve(n);
        self.v.reserve(n);
    }
    fn at(&mut self, g: usize) -> usize {
        let n = self.v.len() as u32;
        let s = *self.slot.entry(g as u32).or_insert(n);
        if s == n {
            self.gid.push(g as u32);
            self.v.push([0.; W]);
        }
        s as usize
    }
    fn get(&self, g: usize) -> Option<&[f64; W]> {
        self.slot.get(&(g as u32)).map(|&s| &self.v[s as usize])
    }
    /// The zone count, then per zone with any number not zero, by global zone ascending: its
    /// global zone, x, y and place (`Market::gid_xy`), its `W` numbers.
    fn pack(&self, m: &Market, out: &mut Vec<f64>) {
        let mut keep: Vec<usize> = (0..self.v.len()).filter(|&i| self.v[i].iter().any(|&x| x != 0.)).collect();
        keep.sort_unstable_by_key(|&i| self.gid[i]);
        out.reserve(1 + keep.len() * (4 + W));
        out.push(keep.len() as f64);
        for i in keep {
            let g = self.gid[i] as usize;
            out.push(g as f64);
            out.extend(m.gid_xy(g));
            out.extend(self.v[i]);
        }
    }
    #[cfg(test)]
    fn unpack(v: &[f64]) -> Self {
        let mut z = Self::new();
        for r in v[1..].chunks_exact(4 + W).take(v[0] as usize) {
            let s = z.at(r[0] as usize);
            z.v[s].copy_from_slice(&r[4..]);
        }
        z
    }
}

/// T-2747: a selection's longer trips, commutes and everyday outings: `head` holds the matched
/// share, then 8 numbers per place at the far end (trips starting in the selection that end there:
/// all modes, by rail, all-mode trips times far x and y; then the same for trips ending in the
/// selection), then the commutes 4 per place (all and rail of residents, then of workers), then
/// (`hol_at`) the holiday part of the longer trips 4 per place (all and rail of starts, then of
/// ends). `zones` holds the far zones (`SEL_Z`).
pub(super) struct Selection {
    head: Vec<f64>,
    zones: ByGid<SEL_Z>,
}
impl Selection {
    pub(super) fn head_len(np: usize) -> usize {
        Self::hol_at(np) + 4 * np
    }
    pub(super) fn hol_at(np: usize) -> usize {
        1 + 12 * np
    }
    fn empty(np: usize) -> Self {
        Selection { head: vec![0.; Self::head_len(np)], zones: ByGid::new() }
    }
    /// What the app is sent: `head`, then the zones as `ByGid::pack`.
    pub(super) fn pack(&self, m: &Market) -> Vec<f64> {
        let mut out = self.head.clone();
        self.zones.pack(m, &mut out);
        out
    }
    /// Dense layout for tests: every global zone, each with its x, y and place; the holiday part left out.
    #[cfg(test)]
    pub(super) fn dense(&self, m: &Market) -> Vec<f64> {
        let (np, ng) = (m.places.len(), m.n_gid);
        let head = 1 + 8 * np;
        let tail = head + 7 * ng;
        let etail = tail + 4 * np + 4 * ng;
        let mut out = vec![0.; etail + E_CROSS.len() * 6 * ng];
        out[..head].copy_from_slice(&self.head[..head]);
        out[tail..tail + 4 * np].copy_from_slice(&self.head[head..head + 4 * np]);
        m.write_zone_xy(&mut out[head + 4 * ng..tail]);
        for (&g, v) in self.zones.gid.iter().zip(&self.zones.v) {
            let g = g as usize;
            out[head + 4 * g..head + 4 * g + 4].copy_from_slice(&v[..4]);
            out[tail + 4 * np + 4 * g..tail + 4 * np + 4 * g + 4].copy_from_slice(&v[4..8]);
            for ki in 0..E_CROSS.len() {
                let o = etail + ki * 6 * ng + 6 * g;
                out[o..o + 6].copy_from_slice(&v[8 + 6 * ki..14 + 6 * ki]);
            }
        }
        out
    }
}

/// T-2747: a station's longer-trip rail riders: `head` holds 6 per place in blocks of `np` (riders
/// starting here bound for it, riders ending here from it, starts x, starts y, ends x, ends y);
/// `zones` holds per far zone the riders starting, then ending.
pub(super) struct StationSel {
    head: Vec<f64>,
    zones: ByGid<2>,
}
impl StationSel {
    pub(super) fn pack(&self, m: &Market) -> Vec<f64> {
        let mut out = self.head.clone();
        self.zones.pack(m, &mut out);
        out
    }
    #[cfg(test)]
    fn dense(&self, m: &Market) -> Vec<f64> {
        let (np, ng) = (m.places.len(), m.n_gid);
        let head = 6 * np;
        let mut out = vec![0.; head + 5 * ng];
        out[..head].copy_from_slice(&self.head);
        for (&g, v) in self.zones.gid.iter().zip(&self.zones.v) {
            out[head + g as usize] = v[0];
            out[head + ng + g as usize] = v[1];
        }
        m.write_zone_xy(&mut out[head + 2 * ng..]);
        out
    }
}

impl IntercityApi {
    pub fn station_map(&self) -> Vec<u32> {
        self.svc.as_ref().map_or(vec![], |s| s.st_map.clone())
    }
    pub fn exits(&self, q: usize) -> Vec<f32> {
        self.per(q).map_or(vec![], |s| s.avg.exit.clone())
    }
}
#[cfg(test)]
impl IntercityApi {
    /// Combined `selection_all_day` + `selection_rail_day` on a kind of day, in dense layout.
    pub(super) fn selection_flows_day(&self, market: u32, xy: &[f32], share: &[f32], day: u32) -> Vec<f64> {
        let all = self.unpack_selection(&self.selection_all_day(market, xy, share, &[], day, self.solved_mask()));
        let rail = self.unpack_rail(&self.selection_rail_day(market, xy, share, &[], day));
        all.into_iter().zip(rail).map(|(a, r)| a + r).collect()
    }
    /// `selection_flows_day` on a weekday.
    pub(super) fn selection_flows(&self, market: u32, xy: &[f32], share: &[f32]) -> Vec<f64> {
        self.selection_flows_day(market, xy, share, WEEKDAY as u32)
    }
    /// `station_flows_day` on a weekday, in dense layout.
    pub(super) fn station_flows(&self, station: u32) -> Vec<f64> {
        self.unpack_station(&self.station_flows_day(station, WEEKDAY as u32))
    }
    /// T-2747: a `selection_all_day` or `selection_rail_day` answer in dense layout.
    pub(super) fn unpack_selection(&self, v: &[f64]) -> Vec<f64> {
        let h = Selection::head_len(self.m.places.len());
        Selection { head: v[..h].to_vec(), zones: ByGid::unpack(&v[h..]) }.dense(&self.m)
    }
    /// `unpack_selection` of a `selection_rail_day` answer, its zones' x, y and place zero (they
    /// are not rail's, so an answer and a part's rail add up to the whole).
    pub(super) fn unpack_rail(&self, v: &[f64]) -> Vec<f64> {
        let (np, ng) = (self.m.places.len(), self.m.n_gid);
        let mut out = self.unpack_selection(v);
        out[1 + 8 * np + 4 * ng..1 + 8 * np + 7 * ng].fill(0.);
        out
    }
    /// T-2747: a `station_flows_day` answer in dense layout.
    pub(super) fn unpack_station(&self, v: &[f64]) -> Vec<f64> {
        if v.is_empty() {
            return vec![];
        }
        let h = 6 * self.m.places.len();
        StationSel { head: v[..h].to_vec(), zones: ByGid::unpack(&v[h..]) }.dense(&self.m)
    }
}
impl IntercityApi {
    /// Every corridor with longer trips or commutes (`with_trips` and `commute` merged, corridor ascending):
    /// `f(corridor, a, b, trips, commute)`. A plain loop over the two sorted lists, for the passes over every row of a
    /// load (`table_summary`, millions of rows), where the iterator and a search a row cost a tenth (T-4182).
    pub(super) fn each_table_row(&self, mut f: impl FnMut(usize, usize, usize, f64, f64)) {
        let cw = &*self.m.cw;
        let np = self.m.places.len();
        let commute: &[(u32, f64)] = if cw.commuters > 0. { &cw.commute } else { &[] };
        // (a: the first place of the corridor last given)
        let table = self.m.table();
        let (mut kc, mut kt, mut a) = (0usize, 0usize, 0usize);
        let mut row = |i: usize, t: f64, c: f64| {
            if t > 0. || c > 0. {
                while a + 1 < np && tri(np, a + 1, a + 1) <= i {
                    a += 1;
                }
                f(i, a, a + i - tri(np, a, a), t, c);
            }
        };
        for (k, &w) in table.has_trips.iter().enumerate() {
            let mut w = w;
            while w != 0 {
                let i = 64 * k + w.trailing_zeros() as usize;
                w &= w - 1;
                let t = table.trips[kt] as f64;
                kt += 1;
                while kc < commute.len() && (commute[kc].0 as usize) < i {
                    row(commute[kc].0 as usize, 0., commute[kc].1);
                    kc += 1;
                }
                let c = if kc < commute.len() && commute[kc].0 as usize == i {
                    kc += 1;
                    commute[kc - 1].1
                } else {
                    0.
                };
                row(i, t, c);
            }
        }
        for &(i, c) in &commute[kc..] {
            row(i as usize, 0., c);
        }
    }
    /// Matched share and what the selection holds of each of its zones, zone ascending.
    pub(super) fn selected_weights(m: &Market, market: usize, xy: &[f32], share: &[f32]) -> (f64, Vec<(usize, Shares)>) {
        let mut by: BTreeMap<usize, Shares> = BTreeMap::new();
        let mut matched = 0.;
        for (i, &f) in share.iter().enumerate() {
            let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market);
            let Some(c) = m.site_at(key) else { continue };
            matched += 1.;
            let e = by.entry(m.cell_zone[c]).or_default();
            *e = e.plus(m.square_shares(c, (f as f64).clamp(0., 1.)));
        }
        let mshare = if share.is_empty() { 1. } else { matched / share.len() as f64 };
        (mshare, by.into_iter().filter(|(_, w)| w.any()).collect())
    }
    /// Selected airport terminal weights by zone, zone ascending (`selection_all`'s `air`).
    fn selected_air(m: &Market, market: usize, air: &[f32]) -> Vec<(usize, f64)> {
        let mut by: HashMap<usize, (f64, f64)> = HashMap::new();
        for a in air.chunks_exact(4) {
            let key = ((a[0] / SITE_M).floor() as i32, (a[1] / SITE_M).floor() as i32, market);
            let Some(c) = m.site_at(key) else { continue };
            let e = by.entry(m.cell_zone[c]).or_default();
            e.0 += a[2].max(0.) as f64;
            e.1 += a[3].max(0.) as f64;
        }
        let mut out: Vec<(usize, f64)> = by.into_iter().filter(|(_, (t, s))| *t > 0. && *s > 0.).map(|(z, (t, s))| (z, (s / t).min(1.))).collect();
        out.sort_unstable_by_key(|e| e.0);
        out
    }
    /// T-2762: all-mode pass for `selection_all_day` (rail zero): sums period shares once and streams each
    /// selected zone's row directly into per-zone accumulators without keeping rows or per-period loops.
    /// `air`: four numbers per 600 m square holding airport terminals (T-3500): its x, y, its
    /// terminals' weight and the selected part of that weight. Airport trips from across a zone line
    /// end at the terminals, so a zone's share of them is its terminals' share selected, not its
    /// attraction's; with none given the selection holds none of them at that end.
    pub(super) fn selection_all(&self, market: u32, xy: &[f32], share: &[f32], air: &[f32], day: u32, mask: u32) -> Selection {
        let m = &self.m;
        let day = day as usize;
        let np = m.places.len();
        let mut sel = Selection::empty(np);
        if xy.len() != 2 * share.len() || market as usize >= np {
            return sel;
        }
        let (head, zones) = (&mut sel.head, &mut sel.zones);
        let (tail, htail) = (1 + 8 * np, Selection::hol_at(np));
        let (mshare, sel_z) = Self::selected_weights(m, market as usize, xy, share);
        head[0] = mshare;
        if mask == 0 {
            return sel;
        }
        let air_w = Self::selected_air(m, market as usize, air);
        let nz = m.zones.len();
        let longer: Vec<(usize, [f64; 2])> = sel_z.iter().map(|&(z, w)| (z, w.longer())).filter(|(_, w)| w[0] > 0. || w[1] > 0.).collect();
        if !longer.is_empty() {
            let share_sum: f64 = (0..PERIODS).filter(|&q| mask >> q & 1 != 0).map(|q| share_out(day, LONGER, q) as f64).sum();
            let closed: Vec<usize> = (0..np).filter(|&p| m.places[p].has && !m.places[p].open).collect();
            let closed_rules = m.closed_places(market as usize, &closed);
            // (trips starting, ending, then the holidays among each)
            let mut by_kept = vec![[0f64; 4]; nz];
            let mut has_kept = vec![false; nz];
            let mut by_lump = vec![[0f64; 4]; nz];
            for &(z, w) in &longer {
                let za = &m.zones[z];
                // the lumped pairs of the far place being scanned, by end, then the holidays among each
                let lumped = std::cell::Cell::new([0f64; 4]);
                m.zone_row_each(
                    z,
                    |b, t, res, hol, kept| {
                        let zb = &m.zones[b];
                        let by_end = end_shares(res).map(|s| t * s);
                        let into = if kept {
                            has_kept[b] = true;
                            &mut by_kept[b]
                        } else {
                            let l = lumped.get();
                            lumped.set([l[0] + by_end[0], l[1] + by_end[1], l[2] + by_end[0] * hol[0], l[3] + by_end[1] * hol[1]]);
                            &mut by_lump[b]
                        };
                        for dir in 0..2 {
                            if w[dir] > 0. {
                                let all = w[dir] * by_end[dir] * share_sum * m.day_weight(day, dir, za, Some(zb), zb.place);
                                into[dir] += all;
                                into[2 + dir] += all * hol[dir];
                            }
                        }
                    },
                    |p, _| {
                        let by_end = lumped.replace([0.; 4]);
                        let pl = &m.places[p];
                        for dir in 0..2 {
                            if w[dir] > 0. {
                                let k = m.day_weight(day, dir, za, None, p);
                                let all = w[dir] * by_end[dir] * share_sum * k;
                                head[htail + 4 * p + 2 * dir] += w[dir] * by_end[2 + dir] * share_sum * k;
                                let o = 1 + 8 * p + 4 * dir;
                                head[o] += all;
                                head[o + 2] += all * pl.x as f64;
                                head[o + 3] += all * pl.y as f64;
                            }
                        }
                    },
                );
                for c in &closed_rules {
                    let (p, trips, res, hol) = c.eachway(m, za);
                    if trips > 0. {
                        let pl = &m.places[p];
                        for dir in 0..2 {
                            if w[dir] > 0. {
                                let all = w[dir] * trips * end_shares(res)[dir] * share_sum * m.day_weight(day, dir, za, None, p);
                                head[htail + 4 * p + 2 * dir] += all * hol[dir];
                                let o = 1 + 8 * p + 4 * dir;
                                head[o] += all;
                                head[o + 2] += all * pl.x as f64;
                                head[o + 3] += all * pl.y as f64;
                            }
                        }
                    }
                }
            }
            let n_far = (0..nz).filter(|&b| has_kept[b] || LEGS_OF_LONG * (by_lump[b][0] + by_lump[b][1]) >= 0.5).count();
            zones.reserve(n_far);
            for b in 0..nz {
                if has_kept[b] {
                    let zb = &m.zones[b];
                    let k = by_kept[b];
                    for dir in 0..2 {
                        let all = k[dir];
                        let o = 1 + 8 * zb.place + 4 * dir;
                        head[o] += all;
                        head[o + 2] += all * zb.x as f64;
                        head[o + 3] += all * zb.y as f64;
                        head[htail + 4 * zb.place + 2 * dir] += k[2 + dir];
                    }
                    let s = zones.at(zb.gid as usize);
                    for dir in 0..2 {
                        zones.v[s][2 * dir] += k[dir] + by_lump[b][dir];
                        zones.v[s][SEL_HOL + 2 * dir] += k[2 + dir] + by_lump[b][2 + dir];
                    }
                } else {
                    let l = by_lump[b];
                    if LEGS_OF_LONG * (l[0] + l[1]) >= 0.5 {
                        let s = zones.at(m.zones[b].gid as usize);
                        for dir in 0..2 {
                            zones.v[s][2 * dir] += l[dir];
                            zones.v[s][SEL_HOL + 2 * dir] += l[2 + dir];
                        }
                    }
                }
            }
        }
        // commutes (all modes)
        let c_legs: f64 = (0..PERIODS).filter(|&q| mask >> q & 1 != 0).map(|q| (share_out(day, WORK, q) + share_ret(day, WORK, q)) as f64).sum();
        if c_legs > 0. {
            for end in 0..2usize {
                let (off, items) = if end == 0 { &m.c_home } else { &m.c_work };
                for (z, w) in sel_z.iter().map(|&(z, w)| (z, w.commutes()[end])).filter(|e| e.1 > 0.) {
                    for &c in &items[off[z] as usize..off[z + 1] as usize] {
                        let (h, wg, n) = m.commutes[c as usize];
                        let far = if end == 0 { wg as usize } else { m.zones[h as usize].gid as usize };
                        let all = w * n as f64 * c_legs;
                        let p = m.gid_place[far] as usize;
                        head[tail + 4 * p + 2 * end] += all;
                        let s = zones.at(far);
                        zones.v[s][4 + 2 * end] += all;
                    }
                }
            }
        }
        // everyday outings (all modes, no rail: walking is the pair's own)
        let e_legs_sum: [f64; E_CROSS.len()] = std::array::from_fn(|ki| {
            let purp = everyday_purpose(E_CROSS[ki]);
            (0..PERIODS).filter(|&q| mask >> q & 1 != 0).map(|q| (share_out(day, purp, q) + share_ret(day, purp, q)) as f64).sum()
        });
        for end in 0..2usize {
            let (off, items) = if end == 0 { &m.e_home } else { &m.e_act };
            for (z, w) in sel_z.iter().map(|&(z, w)| (z, w.outings()[end])).filter(|e| e.1 > 0.) {
                for &i in &items[off[z] as usize..off[z + 1] as usize] {
                    let pair = &m.everyday[i as usize];
                    let k = pair.kind as usize;
                    let Some(ki) = E_CROSS.iter().position(|&c| c == k) else { continue };
                    if end == 1 && k == E_AIRPORT {
                        continue;
                    }
                    let far = if end == 0 { pair.a as usize } else { m.zones[pair.h as usize].gid as usize };
                    let legs = w * pair.trips as f64 * e_legs_sum[ki];
                    let s = zones.at(far);
                    let e = &mut zones.v[s][8 + 6 * ki + 3 * end..8 + 6 * ki + 3 * end + 3];
                    e[0] += legs;
                    e[2] += legs * pair.walk as f64;
                }
            }
        }
        if !air_w.is_empty() {
            let ki = E_CROSS.iter().position(|&c| c == E_AIRPORT).unwrap();
            let (off, items) = &m.e_act;
            for &(z, w) in &air_w {
                for &i in &items[off[z] as usize..off[z + 1] as usize] {
                    let pair = &m.everyday[i as usize];
                    if pair.kind as usize != E_AIRPORT {
                        continue;
                    }
                    let legs = w * pair.trips as f64 * e_legs_sum[ki];
                    let s = zones.at(m.zones[pair.h as usize].gid as usize);
                    let e = &mut zones.v[s][8 + 6 * ki + 3..8 + 6 * ki + 6];
                    e[0] += legs;
                    e[2] += legs * pair.walk as f64;
                }
            }
        }
        sel
    }
    /// T-2762: rail-only pass for `selection_rail_day`, added on top of `selection_all` (its rail trips
    /// and the everyday walkers rail takes, negative): skips non-rail zones and unserved selected zones.
    fn selection_rail(&self, shown: Option<&Shown>, market: u32, xy: &[f32], share: &[f32], air: &[f32], day: u32) -> Selection {
        let m = &self.m;
        let day = day as usize;
        let np = m.places.len();
        let mut sel = Selection::empty(np);
        let RailView { mask, pairs, served, served_at, served_comp, cpairs, epairs, chunk, periods } = self.rail_view(shown);
        if xy.len() != 2 * share.len() || market as usize >= np || mask == 0 || (pairs.is_empty() && cpairs.is_empty() && epairs.is_empty()) {
            return sel;
        }
        let (head, zones) = (&mut sel.head, &mut sel.zones);
        let (tail, htail) = (1 + 8 * np, Selection::hol_at(np));
        let (_, sel_z) = Self::selected_weights(m, market as usize, xy, share);
        let air_w = Self::selected_air(m, market as usize, air);
        // the parts of a pair's longer trips at the selection's two ends, as `selection_all` splits them, and
        // each end's holiday share
        let at_ends = |here: &Zone, b: usize| (end_shares(m.residents(here, &m.zones[b])), m.holiday_parts(PairEnd::Zone(here), PairEnd::Zone(&m.zones[b])).0);
        // longer trips rail: only selected zones that are served in this market part
        if !pairs.is_empty() {
            let served_sel: Vec<(usize, [f64; 2])> = sel_z
                .iter()
                .map(|&(z, w)| (z, w.longer()))
                .filter(|&(z, w)| (w[0] > 0. || w[1] > 0.) && served_at.get(z).copied().unwrap_or(u32::MAX) != u32::MAX)
                .collect();
            if !served_sel.is_empty() {
                // all selected zones belong to `market`, so their zone indices lie in a small contiguous span
                let z_lo = served_sel[0].0;
                let z_hi = served_sel.last().unwrap().0 + 1;
                let mut sel_slot = vec![u32::MAX; z_hi - z_lo];
                for (slot, &(z, _)) in served_sel.iter().enumerate() {
                    sel_slot[z - z_lo] = slot as u32;
                }
                let slot_of = |x: usize| if x >= z_lo && x < z_hi { sel_slot[x - z_lo] } else { u32::MAX };
                // `pairs` is sorted by `(a, b)` with `a < b`, so pushing partners in pair order keeps `adj[s]` ascending in partner
                let mut adj: Vec<Vec<(u32, u32, u32)>> = vec![vec![]; served_sel.len()];
                for k in 0..pairs.len() / 2 {
                    let (a, b) = (pairs[2 * k].a as usize, pairs[2 * k].b as usize);
                    let (out_i, in_i) = ((2 * k) as u32, (2 * k + 1) as u32);
                    let sa = slot_of(a);
                    if sa != u32::MAX {
                        adj[sa as usize].push((b as u32, out_i, in_i));
                    }
                    let sb = slot_of(b);
                    if sb != u32::MAX {
                        adj[sb as usize].push((a as u32, in_i, out_i));
                    }
                }
                if chunk <= 0. {
                    // (the same every period, so worked out once a pair)
                    let ends: Vec<Vec<([f64; 2], [f64; 2])>> = served_sel.iter().zip(&adj).map(|(&(z, _), row)| row.iter().map(|e| at_ends(&m.zones[z], e.0 as usize)).collect()).collect();
                    for q in 0..PERIODS {
                        let Some(RailShares { pair_rail, .. }) = periods[q] else { continue };
                        let f = load_factor(day, LONGER, q) as f64;
                        for dir in 0..2usize {
                            for (slot, &(z, w_arr)) in served_sel.iter().enumerate() {
                                let w = w_arr[dir];
                                if w <= 0. {
                                    continue;
                                }
                                let za = &m.zones[z];
                                for (&(b, out_i, in_i), (at_end, hol)) in adj[slot].iter().zip(&ends[slot]) {
                                    let pair_r = pair_rail[if dir == 0 { out_i } else { in_i } as usize];
                                    if pair_r == 0. {
                                        continue;
                                    }
                                    let zb = &m.zones[b as usize];
                                    let r = w * pair_r as f64 * f * m.day_weight(day, dir, za, Some(zb), zb.place) * at_end[dir];
                                    head[1 + 8 * zb.place + 4 * dir + 1] += r;
                                    head[htail + 4 * zb.place + 2 * dir + 1] += r * hol[dir];
                                    let s = zones.at(zb.gid as usize);
                                    zones.v[s][2 * dir + 1] += r;
                                    zones.v[s][SEL_HOL + 2 * dir + 1] += r * hol[dir];
                                }
                            }
                        }
                    }
                } else {
                    // T-780: spread each (z, place)'s sampled rail over the place's solvable served zones by trips;
                    // solvable zones and their trip sum do not depend on period or direction, so cache per (slot, place)
                    let mut served_spans = vec![(0usize, 0usize); np];
                    let mut i = 0;
                    while i < served.len() {
                        let p = m.zones[served[i]].place;
                        let lo = i;
                        while i < served.len() && m.zones[served[i]].place == p {
                            i += 1;
                        }
                        served_spans[p] = (lo, i);
                    }
                    let mut solvable_cache: HashMap<(usize, usize), (f64, Vec<(usize, f64, ([f64; 2], [f64; 2]))>)> = HashMap::new();
                    let mut spread_r: Vec<(usize, f64)> = vec![];
                    for q in 0..PERIODS {
                        let Some(RailShares { pair_rail, .. }) = periods[q] else { continue };
                        let f = load_factor(day, LONGER, q) as f64;
                        for dir in 0..2usize {
                            for (slot, &(z, w_arr)) in served_sel.iter().enumerate() {
                                let w = w_arr[dir];
                                if w <= 0. || adj[slot].is_empty() {
                                    continue;
                                }
                                spread_r.clear();
                                for &(b, out_i, in_i) in &adj[slot] {
                                    let pr = pair_rail[if dir == 0 { out_i } else { in_i } as usize] as f64;
                                    if pr == 0. {
                                        continue;
                                    }
                                    let p = m.zones[b as usize].place;
                                    match spread_r.last_mut() {
                                        Some(e) if e.0 == p => e.1 += pr,
                                        _ => spread_r.push((p, pr)),
                                    }
                                }
                                let za = &m.zones[z];
                                let zi = served_at[z] as usize;
                                for &(p, r_sum) in &spread_r {
                                    if r_sum == 0. {
                                        continue;
                                    }
                                    let (t_sum, list) = solvable_cache.entry((slot, p)).or_insert_with(|| {
                                        let (lo, hi) = served_spans[p];
                                        if lo >= hi || !m.pr(za.place, p).solved() {
                                            return (0., vec![]);
                                        }
                                        let r = m.pr(za.place, p);
                                        let curves = if r.near { None } else { Some(m.curves(za, &m.zones[served[lo]])) };
                                        let mut ts = 0.;
                                        let mut v = vec![];
                                        let min = m.rule.min_trips;
                                        for k in lo..hi {
                                            let b = served[k];
                                            if b == z || !served_comp[zi].iter().any(|c| served_comp[k].binary_search(c).is_ok()) {
                                                continue;
                                            }
                                            let zb = &m.zones[b];
                                            let trips = match curves {
                                                Some(cv) => m.eachway_with(za, zb, cv),
                                                None => m.eachway(za, zb),
                                            };
                                            if trips >= min {
                                                ts += trips;
                                                v.push((b, trips, at_ends(za, b)));
                                            }
                                        }
                                        (ts, v)
                                    });
                                    if *t_sum <= 0. {
                                        continue;
                                    }
                                    let o = 1 + 8 * p + 4 * dir + 1;
                                    for &(b, trips, (at_end, hol)) in list.iter() {
                                        let zb = &m.zones[b];
                                        let pair_r = (r_sum * trips / *t_sum) as f32;
                                        let r = w * pair_r as f64 * f * m.day_weight(day, dir, za, Some(zb), zb.place) * at_end[dir];
                                        head[o] += r;
                                        head[htail + 4 * p + 2 * dir + 1] += r * hol[dir];
                                        let s = zones.at(zb.gid as usize);
                                        zones.v[s][2 * dir + 1] += r;
                                        zones.v[s][SEL_HOL + 2 * dir + 1] += r * hol[dir];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // commutes rail: resolve `cpair_of` once outside the period loop
        if !cpairs.is_empty() {
            let mut cm: [Vec<(u32, usize, f64)>; 2] = [vec![], vec![]];
            for end in 0..2usize {
                let (off, items) = if end == 0 { &m.c_home } else { &m.c_work };
                for (z, w) in sel_z.iter().map(|&(z, w)| (z, w.commutes()[end])).filter(|e| e.1 > 0.) {
                    for &c in &items[off[z] as usize..off[z + 1] as usize] {
                        let ci = setup::cpair_of(cpairs, c as usize);
                        if ci == u32::MAX {
                            continue;
                        }
                        let (h, wg, n) = m.commutes[c as usize];
                        let far = if end == 0 { wg as usize } else { m.zones[h as usize].gid as usize };
                        cm[end].push((ci, far, w * n as f64));
                    }
                }
            }
            if !cm[0].is_empty() || !cm[1].is_empty() {
                for q in 0..PERIODS {
                    let Some(RailShares { c_frac, .. }) = periods[q] else { continue };
                    let rail_legs = (TO_WORK[q] + TO_HOME[q]) as f64 * load_factor(day, WORK, q) as f64;
                    for (end, list) in cm.iter().enumerate() {
                        for &(ci, far, wn) in list {
                            let frac = c_frac.get(ci as usize).copied().unwrap_or(0.) as f64;
                            if frac == 0. {
                                continue;
                            }
                            let r = wn * rail_legs * frac;
                            let p = m.gid_place[far] as usize;
                            head[tail + 4 * p + 2 * end + 1] += r;
                            let s = zones.at(far);
                            zones.v[s][4 + 2 * end + 1] += r;
                        }
                    }
                }
            }
        }
        // everyday rail: resolve `epair_of` once outside the period loop
        if !epairs.is_empty() {
            let mut em: [Vec<(u32, u32, usize, usize, f64)>; 2] = [vec![], vec![]];
            for end in 0..2usize {
                let (off, items) = if end == 0 { &m.e_home } else { &m.e_act };
                for (z, w) in sel_z.iter().map(|&(z, w)| (z, w.outings()[end])).filter(|e| e.1 > 0.) {
                    for &i in &items[off[z] as usize..off[z + 1] as usize] {
                        let pair = &m.everyday[i as usize];
                        let k = pair.kind as usize;
                        let Some(ki) = E_CROSS.iter().position(|&c| c == k) else { continue };
                        if end == 1 && k == E_AIRPORT {
                            continue;
                        }
                        let ei = setup::epair_of(epairs, i as usize);
                        if ei == u32::MAX {
                            continue;
                        }
                        let far = if end == 0 { pair.a as usize } else { m.zones[pair.h as usize].gid as usize };
                        em[end].push((ei, i, ki, far, w));
                    }
                }
            }
            let air_ki = E_CROSS.iter().position(|&c| c == E_AIRPORT).unwrap();
            let mut am: Vec<(u32, u32, usize, f64)> = vec![];
            if !air_w.is_empty() {
                let (off, items) = &m.e_act;
                for &(z, w) in &air_w {
                    for &i in &items[off[z] as usize..off[z + 1] as usize] {
                        let pair = &m.everyday[i as usize];
                        if pair.kind as usize != E_AIRPORT {
                            continue;
                        }
                        let ei = setup::epair_of(epairs, i as usize);
                        if ei == u32::MAX {
                            continue;
                        }
                        am.push((ei, i, m.zones[pair.h as usize].gid as usize, w));
                    }
                }
            }
            if !em[0].is_empty() || !em[1].is_empty() || !am.is_empty() {
                for q in 0..PERIODS {
                    let Some(RailShares { e_frac, .. }) = periods[q] else { continue };
                    for (end, list) in em.iter().enumerate() {
                        for &(ei, i, ki, far, w) in list {
                            let frac = e_frac.get(ei as usize).copied().unwrap_or(0.) as f64;
                            if frac == 0. {
                                continue;
                            }
                            let pair = &m.everyday[i as usize];
                            let k = pair.kind as usize;
                            let rail = w * pair.trips as f64 * (OUTWARD[k][q] + RETURN[k][q]) as f64 * load_factor(day, everyday_purpose(k), q) as f64 * frac;
                            let s = zones.at(far);
                            let e = &mut zones.v[s][8 + 6 * ki + 3 * end..8 + 6 * ki + 3 * end + 3];
                            e[1] += rail;
                            e[2] += -(rail * pair.walk as f64);
                        }
                    }
                    for &(ei, i, far, w) in &am {
                        let frac = e_frac.get(ei as usize).copied().unwrap_or(0.) as f64;
                        if frac == 0. {
                            continue;
                        }
                        let pair = &m.everyday[i as usize];
                        let rail = w * pair.trips as f64 * (OUTWARD[E_AIRPORT][q] + RETURN[E_AIRPORT][q]) as f64 * load_factor(day, everyday_purpose(E_AIRPORT), q) as f64 * frac;
                        let s = zones.at(far);
                        let e = &mut zones.v[s][8 + 6 * air_ki + 3..8 + 6 * air_ki + 6];
                        e[1] += rail;
                        e[2] += -(rail * pair.walk as f64);
                    }
                }
            }
        }
        sel
    }
    /// T-2747: `station_flows_day`'s numbers, by far zone only where the station reaches; None with no
    /// such station.
    fn station_sel(&self, station: u32, day: u32) -> Option<StationSel> {
        let svc = self.svc.as_ref()?;
        let s = *svc.st_map.get(station as usize)?;
        let m = &self.m;
        let np = m.places.len();
        let mut head = vec![0.; 6 * np];
        let mut zones = ByGid::<2>::new();
        let ns = self.served.len();
        // T-1373, T-1374, T-5958: a day's riders lean by their places and zones (`Market::day_weight`),
        // the station's the zone's that reaches it most
        let day = day as usize;
        let leans = lean_sign(day) != 0. || tour_tilt(day, LONGER) != 0.;
        let here = if leans { self.station_zone(s as usize).map(|z| &m.zones[z]) } else { None };
        // T-4094: a stop of a merged group answers for its share of the group's riders
        let share = svc.fold.as_ref().map_or(1.0, |f| f.share(station as usize)) as f64;
        for q in 0..PERIODS {
            let Some(per) = self.per(q) else { continue };
            let f = load_factor(day, LONGER, q) as f64 * share;
            let pat = &self.st_pat;
            if (s as usize) + 1 < pat.off.len() && per.st.len() == pat.col.len() {
                for i in pat.row(s as usize) {
                    let k = pat.col.get(i);
                    let (end, k) = if k < ns { (0, k) } else { (1, k - ns) };
                    let zone = &m.zones[self.served[k]];
                    let w = here.map_or(1., |h| m.day_weight(day, end, h, Some(zone), zone.place));
                    let z = zones.at(zone.gid as usize);
                    zones.v[z][end] += per.st[i] as f64 * f * w;
                }
            }
        }
        for d in 0..2 {
            for &z in &self.served {
                let zone = &m.zones[z];
                let Some(v) = zones.get(zone.gid as usize) else { continue };
                let v = v[d];
                head[d * np + zone.place] += v;
                head[(2 + 2 * d) * np + zone.place] += v * zone.x as f64;
                head[(3 + 2 * d) * np + zone.place] += v * zone.y as f64;
            }
        }
        Some(StationSel { head, zones })
    }
}
#[wasm_bindgen]
impl IntercityApi {
    /// T-409: rail numbers of a selection (what a market part adds to `selection_all_day`), packed as `selection_all_day`.
    pub fn selection_rail_day(&self, market: u32, xy: &[f32], share: &[f32], air: &[f32], day: u32) -> Vec<f64> {
        self.selection_rail(None, market, xy, share, air, day).pack(&self.m)
    }

    pub fn keep_shown(&mut self, sig: String) {
        self.shown = Some(Shown {
            sig, mask: self.solved_mask(), tables: None,
            periods: std::array::from_fn(|q| self.per(q).map(|p| RailFigures {
                pair_rail: p.pair_rail.clone(), c_frac: p.c_frac.clone(), e_frac: p.e_frac.clone(),
            })),
        });
    }

    pub fn drop_shown(&mut self) {
        self.shown = None;
    }

    pub fn shown_sig(&self) -> String {
        self.shown.as_ref().map_or_else(String::new, |h| h.sig.clone())
    }

    pub fn shown_mask(&self) -> u32 {
        self.shown.as_ref().map_or(0, |h| h.mask)
    }

    pub fn shown_selection_rail_day(&self, market: u32, xy: &[f32], share: &[f32], air: &[f32], day: u32) -> Vec<f64> {
        let Some(h) = &self.shown else { return vec![] };
        self.selection_rail(Some(h), market, xy, share, air, day).pack(&self.m)
    }
    /// A station's longer-trip rail riders on a kind of day (T-260): each period weighed by the market's load factor.
    /// T-2747: packed, the 6 numbers per place, then the far zones the station reaches as
    /// `selection_all_day`'s, each with the riders starting, then ending; empty with no such station.
    pub fn station_flows_day(&self, station: u32, day: u32) -> Vec<f64> {
        self.station_sel(station, day).map_or(vec![], |s| s.pack(&self.m))
    }
    /// `station_flows_day` of a station this network does not hold but the whole one does (T-326).
    pub fn no_station_flows(&self) -> Vec<f64> {
        StationSel { head: vec![0.; 6 * self.m.places.len()], zones: ByGid::new() }.pack(&self.m)
    }
    pub fn load_of_crush(&self, q: usize) -> Vec<f32> {
        self.per(q).map_or(vec![], |s| {
            let v: Vec<f32> = s.avg
                .seg
                .iter()
                .enumerate()
                .map(|(r, &v)| {
                    let l = s.g.rn_line[r] as usize;
                    let cap = s.net.line_tph(l, q) * s.net.line_crush[l];
                    if cap > 0. {
                        v / s.p.period_hours * s.p.peak_hour_factor / cap
                    } else {
                        0.
                    }
                })
                .collect();
            self.svc().out_load(v)
        })
    }
    /// The network solved on; a period's result implies one.
    pub(crate) fn svc(&self) -> &crate::demand::api::Service {
        self.svc.as_ref().expect("a solved period has a network")
    }
}

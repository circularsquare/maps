use super::*;
use super::market::{end_shares, holiday_share, PairEnd};
use std::sync::Arc;

pub(super) struct Shown {
    pub(super) sig: String,
    mask: u32,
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
struct RailView<'a> {
    mask: u32,
    pairs: &'a [Pair],
    served: &'a [usize],
    served_at: &'a [u32],
    served_comp: &'a [Vec<u32>],
    cpairs: &'a [CPair],
    epairs: &'a [EPairOn],
    chunk: f64,
    periods: [Option<RailShares<'a>>; PERIODS],
}

#[derive(Clone, Copy)]
struct RailShares<'a> {
    pair_rail: &'a [f32],
    c_frac: &'a [f32],
    e_frac: &'a [f32],
}

impl RailView<'_> {
    /// Everyday pair `i`'s share by rail in a period.
    fn e_share(&self, per: RailShares<'_>, i: usize) -> f64 {
        per.e_frac.get(setup::epair_of(self.epairs, i) as usize).copied().unwrap_or(0.) as f64
    }
}

impl IntercityApi {
    fn rail_view<'a>(&'a self, shown: Option<&'a Shown>) -> RailView<'a> {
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
/// `zone_legs`' kinds, past the everyday ones: of the longer trips the holidays alone, or the rest alone
/// (neither or both: all of them).
pub(super) const LONG_HOLIDAYS: u32 = 1 << (2 + KIND_COUNT);
pub(super) const LONG_REST: u32 = LONG_HOLIDAYS << 1;
/// Of `whole` longer trips, `holidays` of them holidays, those `kinds` asks for.
fn long_part(kinds: u32, whole: f64, holidays: impl FnOnce() -> f64) -> f64 {
    match (kinds & LONG_HOLIDAYS != 0, kinds & LONG_REST != 0) {
        (true, false) => holidays(),
        (false, true) => whole - holidays(),
        _ => whole,
    }
}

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
/// share, 8 numbers per place (as `selection_flows`), the commutes 4 per place, then (`hol_at`) the
/// holiday part of the longer trips 4 per place: all and rail of those starting in the selection and of those
/// ending there. `zones` holds the far zones (`SEL_Z`).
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
    /// `selection_flows`'s layout: every global zone, each with its x, y and place; the holiday part left out.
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

/// T-2747: a station's longer-trip rail riders: `head` per place (6 numbers, as `station_flows`),
/// `zones` per far zone the riders starting, then ending.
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
    /// Per corridor (place pair): its two places, longer trips in period `q` and their rail trips.
    pub fn corridor_summary(&self, q: usize) -> Vec<f64> {
        self.per(q).map_or(vec![], |s| {
            let m = &self.m;
            let mut out: Vec<f64> = m.each_corridor().flat_map(|(a, b)| [a as f64, b as f64, 0., 0.]).collect();
            for (c, t) in m.table().with_trips() {
                out[4 * c + 2] = t * SHARES[q] as f64;
            }
            for (k, c) in m.open_corridors() {
                out[4 * c + 3] = s.corridors.get(k);
            }
            out
        })
    }
    /// T-1008: the corridors' two places each, in `corridor_summary`'s order. With
    /// `corridor_trips`, `commute_base` and `corridor_modes` the part of the corridors no network or
    /// period changes, which the main thread is sent once.
    pub fn corridor_pairs(&self) -> Vec<u32> {
        self.m.each_corridor().flat_map(|(a, b)| [a as u32, b as u32]).collect()
    }
    /// T-1008: per corridor, the commutes between zones that `commute_corridors` counts, before the
    /// period's legs (`corridor_shares(q)[1]`); empty where it gives none.
    pub fn commute_base(&self) -> Vec<f64> {
        let m = &self.m;
        if m.cw.commuters <= 0. {
            return vec![];
        }
        let mut out = vec![0f64; m.n_corridors()];
        for &(c, n) in &m.cw.commute {
            out[c as usize] = n;
        }
        out
    }
    pub fn exits(&self, q: usize) -> Vec<f32> {
        self.per(q).map_or(vec![], |s| s.avg.exit.clone())
    }
    /// `selection_flows` on a kind of day (T-260, `days.rs`): that day's trips and period shares.
    pub fn selection_flows_day(&self, market: u32, xy: &[f32], share: &[f32], day: u32) -> Vec<f64> {
        self.selection(market, xy, share, &[], day, self.solved_mask(), true).dense(&self.m)
    }
    /// `station_flows` on a kind of day, every global zone listed (the app's answer is `station_flows_day`).
    pub fn station_flows_dense(&self, station: u32, day: u32) -> Vec<f64> {
        self.station_sel(station, day).map_or(vec![], |s| s.dense(&self.m))
    }
    /// T-2747: a `selection_all_day` or `selection_rail_day` answer in `selection_flows`'s layout.
    #[cfg(test)]
    pub(super) fn unpack_selection(&self, v: &[f64]) -> Vec<f64> {
        let h = Selection::head_len(self.m.places.len());
        Selection { head: v[..h].to_vec(), zones: ByGid::unpack(&v[h..]) }.dense(&self.m)
    }
    /// `unpack_selection` of a `selection_rail_day` answer, its zones' x, y and place zero (they
    /// are not rail's, so an answer and a part's rail add up to the whole).
    #[cfg(test)]
    pub(super) fn unpack_rail(&self, v: &[f64]) -> Vec<f64> {
        let (np, ng) = (self.m.places.len(), self.m.n_gid);
        let mut out = self.unpack_selection(v);
        out[1 + 8 * np + 4 * ng..1 + 8 * np + 7 * ng].fill(0.);
        out
    }
    /// T-2747: a `station_flows_day` answer in `station_flows`'s layout.
    #[cfg(test)]
    pub(super) fn unpack_station(&self, v: &[f64]) -> Vec<f64> {
        if v.is_empty() {
            return vec![];
        }
        let h = 6 * self.m.places.len();
        StationSel { head: v[..h].to_vec(), zones: ByGid::unpack(&v[h..]) }.dense(&self.m)
    }
}
impl IntercityApi {
    /// How many `table_rows` there are (each column is sized to them exactly, T-2122).
    pub(super) fn n_rows(&self) -> usize {
        *self.m.cw.rows.get_or_init(|| self.table_rows().count())
    }
    /// T-2122: the corridors `corridor_trips` or `commute_base` gives more than 0, as (corridor, its
    /// two places, its trips), in corridor order: `with_trips` and `commute` merged (each sorted by
    /// corridor), not every corridor of the world walked (T-1849).
    pub(super) fn table_rows(&self) -> impl Iterator<Item = (usize, usize, usize, f64)> + '_ {
        let cw = &*self.m.cw;
        let np = self.m.places.len();
        let commute: &[(u32, f64)] = if cw.commuters > 0. { &cw.commute } else { &[] };
        // (a: the first place of the corridor last given)
        let (mut trips, mut kc, mut a) = (self.m.table().with_trips().peekable(), 0, 0);
        std::iter::from_fn(move || loop {
            let ti = trips.peek().map_or(usize::MAX, |e| e.0);
            let ci = commute.get(kc).map_or(usize::MAX, |e| e.0 as usize);
            let i = ti.min(ci);
            if i == usize::MAX {
                return None;
            }
            let t = if ti == i { trips.next().unwrap().1 } else { 0. };
            let c = ci == i && { kc += 1; commute[kc - 1].1 > 0. };
            if t > 0. || c {
                while a + 1 < np && tri(np, a + 1, a + 1) <= i {
                    a += 1;
                }
                return Some((i, a, a + i - tri(np, a, a), t));
            }
        })
    }
    /// `table_rows` with each row's commute legs a day (`Corridors::commute_of`'s): `f(corridor, a, b, trips,
    /// commute)`, in the same order. A plain loop over the two sorted lists, for the passes over every row of a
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
    /// `air`: four numbers per 600 m square holding airport terminals (T-3500): its x, y, its
    /// terminals' weight and the selected part of that weight. Airport trips from across a zone line
    /// end at the terminals, so a zone's share of them is its terminals' share selected, not its
    /// attraction's; with none given the selection holds none of them at that end.
    pub(super) fn selection(&self, market: u32, xy: &[f32], share: &[f32], air: &[f32], day: u32, mask: u32, with_rail: bool) -> Selection {
        let m = &self.m;
        let day = day as usize;
        let np = m.places.len();
        let mut sel = Selection::empty(np);
        let (head, zones) = (&mut sel.head, &mut sel.zones);
        let (tail, htail) = (1 + 8 * np, Selection::hol_at(np));
        if xy.len() != 2 * share.len() || market as usize >= np {
            return sel;
        }
        let nz = m.zones.len();
        let (mut pop_w, mut attr_w, mut job_w) = (vec![0f64; nz], vec![0f64; nz], vec![0f64; nz]);
        let mut matched = 0.;
        for (i, &f) in share.iter().enumerate() {
            let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
            let Some(c) = m.site_at(key) else { continue };
            let f = (f as f64).clamp(0., 1.);
            matched += 1.;
            let z = m.cell_zone[c];
            let (g, ci) = m.site(c);
            let zz = &m.zones[z];
            pop_w[z] += f * g.city.pop[ci] as f64 / zz.pop.max(1e-12);
            attr_w[z] += f * g.city.jobs[ci] as f64 / zz.w_attr.max(1e-12);
            if zz.jobs > 0. {
                job_w[z] += f * ((g.city.jobs[ci] - g.city.pop[ci]) as f64 / 2.).max(0.) / zz.jobs;
            }
        }
        head[0] = if share.is_empty() { 1. } else { matched / share.len() as f64 };
        if mask == 0 {
            return sel;
        }
        let mut air_w: Vec<(usize, f64)> = {
            let mut by: HashMap<usize, (f64, f64)> = HashMap::new();
            for a in air.chunks_exact(4) {
                let key = ((a[0] / SITE_M).floor() as i32, (a[1] / SITE_M).floor() as i32, market as usize);
                let Some(c) = m.site_at(key) else { continue };
                let e = by.entry(m.cell_zone[c]).or_default();
                e.0 += a[2].max(0.) as f64;
                e.1 += a[3].max(0.) as f64;
            }
            by.into_iter().filter(|(_, (t, s))| *t > 0. && *s > 0.).map(|(z, (t, s))| (z, (s / t).min(1.))).collect()
        };
        air_w.sort_unstable_by_key(|e| e.0);
        let per_of = |q: usize| if mask >> q & 1 == 0 { None } else { Some(if with_rail { self.per(q) } else { None }) };
        // each selected zone's pairs with every other open zone (and the far zone's slot in
        // `zones`), and with each place not open; a far place's pairs under `min_trips` join that
        // list as one figure a place with no rail (T-4759, `Market::lumped`)
        // (T-1373, T-1374, T-5958: a day's trips lean by their places and zones, `Market::day_weight`)
        // T-4759: a far zone's pairs with the selection under `min_trips` too (`Market::lumped`), added up per far zone
        // as the zone row is scanned, so no row is kept; the periods' shares and the lean are the same for every
        // pair of a zone, so they are summed once (`by_far`: trips starting, ending, then the holidays among each)
        // starting are the selection's residents' share of a pair's trips each way, ending the others'
        // (`Market::residents`); a far place's are held per end
        let share_sum: f64 = (0..PERIODS).filter(|&q| mask >> q & 1 != 0).map(|q| share_out(day, LONGER, q) as f64).sum();
        let mut by_far = vec![[0f64; 4]; nz];
        const NONE: u32 = u32::MAX;
        let closed: Vec<usize> = (0..np).filter(|&p| m.places[p].has && !m.places[p].open).collect();
        let closed_rules = m.closed_places(market as usize, &closed);
        let mut rows: HashMap<usize, (Vec<(u32, u32, u32, f64, usize, f64, [f64; 2])>, Vec<(usize, [f64; 4])>)> = HashMap::new();
        for z in (0..nz).filter(|&z| pop_w[z] > 0. || attr_w[z] > 0.) {
            let at = |a: usize, b: usize| self.pair_at(a, b);
            let mut lumped_by: HashMap<usize, [f64; 4]> = HashMap::new();
            let (kept, lumps) = m.zone_row(z, |b, t, res, hol| {
                let by = lumped_by.entry(m.zones[b].place).or_default();
                for ((dir, w), part) in [(0, pop_w[z]), (1, attr_w[z])].into_iter().zip(end_shares(res)) {
                    by[dir] += t * part;
                    by[2 + dir] += t * part * hol[dir];
                    if w > 0. {
                        let all = w * t * part * share_sum * m.day_weight(day, dir, &m.zones[z], Some(&m.zones[b]), m.zones[b].place);
                        by_far[b][dir] += all;
                        by_far[b][2 + dir] += all * hol[dir];
                    }
                }
            });
            let row: Vec<_> = kept.into_iter().map(|(b, trips, res, hol)| (b as u32, at(z, b), at(b, z), trips, zones.at(m.zones[b].gid as usize), res, hol)).collect();
            let shut: Vec<_> = closed_rules.iter().map(|c| c.eachway(m, &m.zones[z])).filter(|f| f.1 > 0.).collect();
            let mut far: Vec<(usize, [f64; 4])> = shut
                .iter()
                .map(|&(p, t, res, hol)| {
                    let [x, y] = end_shares(res).map(|s| t * s);
                    (p, [x, y, x * hol[0], y * hol[1]])
                })
                .collect();
            far.extend(lumps.iter().map(|&(p, _)| (p, lumped_by[&p])));
            rows.insert(z, (row, far));
        }
        // a far zone with no pair over the cut joins the answer only where its bubble is drawn (0.5 trips, the app's
        // `shownCount`), so the answer stays as long as the selection's far zones with trips
        for (b, t) in by_far.iter().enumerate().filter(|(_, t)| t[0] + t[1] > 0.) {
            let g = m.zones[b].gid as usize;
            if LEGS_OF_LONG * (t[0] + t[1]) >= 0.5 || zones.get(g).is_some() {
                let s = zones.at(g);
                for dir in 0..2 {
                    zones.v[s][2 * dir] += t[dir];
                    zones.v[s][SEL_HOL + 2 * dir] += t[2 + dir];
                }
            }
        }
        let rail = |per: Option<&Period>, i: u32| match per {
            Some(p) if i != NONE => p.pair_rail[i as usize],
            _ => 0.,
        };
        // T-780: with sampled pairs a zone's rail with a place is its sampled pairs', spread over the
        // place's zones it could ride to by their trips, so no far zone shows more rail than trips
        let mut spread = vec![(0f64, 0f64); if self.chunk > 0. { np } else { 0 }];
        for q in 0..PERIODS {
            let Some(per) = per_of(q) else { continue };
            let sh = share_out(day, LONGER, q) as f64;
            let f = load_factor(day, LONGER, q) as f64;
            for (dir, weights) in [(0usize, &pop_w), (1usize, &attr_w)] {
                for (z, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.) {
                    let (row, far) = &rows[&z];
                    if !spread.is_empty() {
                        spread.fill((0., 0.));
                        for &(b, out_i, in_i, trips, ..) in row {
                            let e = &mut spread[m.zones[b as usize].place];
                            e.0 += rail(per, if dir == 0 { out_i } else { in_i }) as f64;
                            e.1 += if self.solvable(z, b as usize) { trips } else { 0. };
                        }
                    }
                    for &(b, out_i, in_i, trips, s, res, hol) in row {
                        let zb = &m.zones[b as usize];
                        let k = m.day_weight(day, dir, &m.zones[z], Some(zb), zb.place) * end_shares(res)[dir];
                        let all = w * trips * sh * k;
                        let pair_r = match spread.get(zb.place) {
                            Some(&(r, t)) if t > 0. && self.solvable(z, b as usize) => (r * trips / t) as f32,
                            Some(_) => 0.,
                            None => rail(per, if dir == 0 { out_i } else { in_i }),
                        };
                        let r = w * pair_r as f64 * f * k;
                        let o = 1 + 8 * zb.place + 4 * dir;
                        head[o] += all;
                        head[o + 1] += r;
                        head[o + 2] += all * zb.x as f64;
                        head[o + 3] += all * zb.y as f64;
                        zones.v[s][2 * dir] += all;
                        zones.v[s][2 * dir + 1] += r;
                        for (k, x) in [all, r].into_iter().enumerate() {
                            head[htail + 4 * zb.place + 2 * dir + k] += x * hol[dir];
                            zones.v[s][SEL_HOL + 2 * dir + k] += x * hol[dir];
                        }
                    }
                    for &(p, trips) in far {
                        let k = m.day_weight(day, dir, &m.zones[z], None, p);
                        let all = w * trips[dir] * sh * k;
                        head[htail + 4 * p + 2 * dir] += w * trips[2 + dir] * sh * k;
                        let o = 1 + 8 * p + 4 * dir;
                        head[o] += all;
                        head[o + 2] += all * m.places[p].x as f64;
                        head[o + 3] += all * m.places[p].y as f64;
                    }
                }
            }
        }
        // T-276: the commutes between zones, per far place, then per far zone: legs a day of the
        // commuters living in the selection, by where they work, and rail legs; then the same for
        // the commuters working in the selection, by where they live
        let mut add = |far_gid: usize, side: usize, all: f64, rail: f64| {
            let p = m.gid_place[far_gid] as usize;
            head[tail + 4 * p + 2 * side] += all;
            head[tail + 4 * p + 2 * side + 1] += rail;
            let s = zones.at(far_gid);
            zones.v[s][4 + 2 * side] += all;
            zones.v[s][4 + 2 * side + 1] += rail;
        };
        for q in 0..PERIODS {
            let Some(per) = per_of(q) else { continue };
            let legs = (share_out(day, WORK, q) + share_ret(day, WORK, q)) as f64;
            let rail_legs = (TO_WORK[q] + TO_HOME[q]) as f64 * load_factor(day, WORK, q) as f64;
            let frac = |c: u32| match (per, self.cpair_of(c as usize)) {
                (Some(per), i) if i != u32::MAX => per.c_frac.get(i as usize).copied().unwrap_or(0.) as f64,
                _ => 0.,
            };
            for (end, weights) in [(0usize, &pop_w), (1usize, &job_w)] {
                let (off, items) = if end == 0 { &m.c_home } else { &m.c_work };
                for (z, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.) {
                    for &c in &items[off[z] as usize..off[z + 1] as usize] {
                        let (h, wg, n) = m.commutes[c as usize];
                        let far = if end == 0 { wg as usize } else { m.zones[h as usize].gid as usize };
                        let n = w * n as f64;
                        add(far, end, n * legs, n * rail_legs * frac(c));
                    }
                }
            }
        }
        // T-1229: the everyday outings across a zone line, by purpose and far zone (home end:
        // outings of the selection's residents by where they go; activity end: by where they live):
        // legs a day, rail legs and walking legs. Without rail (`with_rail` off) the walking legs are
        // the pairs' own, and with it the walkers rail takes, negative.
        let view = self.rail_view(None);
        for q in 0..PERIODS {
            let Some(per) = per_of(q) else { continue };
            let share = |i: u32| per.and(view.periods[q]).map(|p| view.e_share(p, i as usize));
            for (end, weights) in [(0usize, &pop_w), (1usize, &attr_w)] {
                let (off, items) = if end == 0 { &m.e_home } else { &m.e_act };
                for (z, &w) in weights.iter().enumerate().filter(|(_, w)| **w > 0.) {
                    for &i in &items[off[z] as usize..off[z + 1] as usize] {
                        let pair = &m.everyday[i as usize];
                        let k = pair.kind as usize;
                        let Some(ki) = E_CROSS.iter().position(|&c| c == k) else { continue };
                        if end == 1 && k == E_AIRPORT {
                            continue;
                        }
                        let far = if end == 0 { pair.a as usize } else { m.zones[pair.h as usize].gid as usize };
                        let v = self.e_legs(i as usize, w, day, q, share(i));
                        let s = zones.at(far);
                        let e = &mut zones.v[s][8 + 6 * ki + 3 * end..8 + 6 * ki + 3 * end + 3];
                        e[0] += v[0];
                        e[1] += v[1];
                        e[2] += v[2];
                    }
                }
            }
            // T-3500: airport trips at the airports' end, by the terminals selected
            let ki = E_CROSS.iter().position(|&c| c == E_AIRPORT).unwrap();
            let (off, items) = &m.e_act;
            for &(z, w) in &air_w {
                for &i in &items[off[z] as usize..off[z + 1] as usize] {
                    let pair = &m.everyday[i as usize];
                    if pair.kind as usize != E_AIRPORT {
                        continue;
                    }
                    let v = self.e_legs(i as usize, w, day, q, share(i));
                    let s = zones.at(m.zones[pair.h as usize].gid as usize);
                    let e = &mut zones.v[s][8 + 6 * ki + 3..8 + 6 * ki + 6];
                    e[0] += v[0];
                    e[1] += v[1];
                    e[2] += v[2];
                }
            }
        }
        sel
    }
    /// Matched share and each selected zone's (pop, attr, job) weights, zone ascending.
    fn selected_weights(m: &Market, market: usize, xy: &[f32], share: &[f32]) -> (f64, Vec<(usize, [f64; 3])>) {
        let mut by: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        let mut matched = 0.;
        for (i, &f) in share.iter().enumerate() {
            let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market);
            let Some(c) = m.site_at(key) else { continue };
            let f = (f as f64).clamp(0., 1.);
            matched += 1.;
            let z = m.cell_zone[c];
            let (g, ci) = m.site(c);
            let zz = &m.zones[z];
            let e = by.entry(z).or_default();
            e[0] += f * g.city.pop[ci] as f64 / zz.pop.max(1e-12);
            e[1] += f * g.city.jobs[ci] as f64 / zz.w_attr.max(1e-12);
            if zz.jobs > 0. {
                e[2] += f * ((g.city.jobs[ci] - g.city.pop[ci]) as f64 / 2.).max(0.) / zz.jobs;
            }
        }
        let mshare = if share.is_empty() { 1. } else { matched / share.len() as f64 };
        let sel = by.into_iter().filter(|(_, w)| w[0] > 0. || w[1] > 0. || w[2] > 0.).collect();
        (mshare, sel)
    }
    /// Selected airport terminal weights by zone, zone ascending (`selection`'s `air`).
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
        if sel_z.iter().any(|(_, w)| w[0] > 0. || w[1] > 0.) {
            let share_sum: f64 = (0..PERIODS).filter(|&q| mask >> q & 1 != 0).map(|q| share_out(day, LONGER, q) as f64).sum();
            let closed: Vec<usize> = (0..np).filter(|&p| m.places[p].has && !m.places[p].open).collect();
            let closed_rules = m.closed_places(market as usize, &closed);
            // (trips starting, ending, then the holidays among each)
            let mut by_kept = vec![[0f64; 4]; nz];
            let mut has_kept = vec![false; nz];
            let mut by_lump = vec![[0f64; 4]; nz];
            for &(z, w) in &sel_z {
                if w[0] <= 0. && w[1] <= 0. {
                    continue;
                }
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
            for (end, w_idx) in [(0usize, 0usize), (1, 2)] {
                let (off, items) = if end == 0 { &m.c_home } else { &m.c_work };
                for &(z, w_arr) in &sel_z {
                    let w = w_arr[w_idx];
                    if w <= 0. {
                        continue;
                    }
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
            for &(z, w_arr) in &sel_z {
                let w = w_arr[end];
                if w <= 0. {
                    continue;
                }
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
    /// T-2762: rail-only pass for `selection_rail_day`: skips `zone_row`, closed places, non-rail zones and
    /// unserved selected zones, matching `selection` + `rail_only` to the bit.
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
                .filter(|&&(z, w)| (w[0] > 0. || w[1] > 0.) && served_at.get(z).copied().unwrap_or(u32::MAX) != u32::MAX)
                .map(|&(z, w)| (z, [w[0], w[1]]))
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
            for (end, w_idx) in [(0usize, 0usize), (1, 2)] {
                let (off, items) = if end == 0 { &m.c_home } else { &m.c_work };
                for &(z, w_arr) in &sel_z {
                    let w = w_arr[w_idx];
                    if w <= 0. {
                        continue;
                    }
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
                for &(z, w_arr) in &sel_z {
                    let w = w_arr[end];
                    if w <= 0. {
                        continue;
                    }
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
    /// T-1229: everyday pair `i`'s legs in period `q` of a kind of day at weight `w`: legs, rail
    /// legs and walking legs. Without `share` (all modes) the walking legs are the pair's own with no
    /// rail; with it (the pair's by rail) the walking legs are the walkers rail takes, negative.
    fn e_legs(&self, i: usize, w: f64, day: usize, q: usize, share: Option<f64>) -> [f64; 3] {
        let pair = &self.m.everyday[i];
        let k = pair.kind as usize;
        let n = w * pair.trips as f64;
        let legs = n * (share_out(day, everyday_purpose(k), q) + share_ret(day, everyday_purpose(k), q)) as f64;
        match share {
            None => [legs, 0., legs * pair.walk as f64],
            Some(frac) => {
                let rail = n * (OUTWARD[k][q] + RETURN[k][q]) as f64 * load_factor(day, everyday_purpose(k), q) as f64 * frac;
                [legs, rail, -(rail * pair.walk as f64)]
            }
        }
    }
    /// T-3500: the airport trips across zone lines at points `xy` (market metres) of place
    /// `market`, at end `end` (0 the homes, 1 the airports), on a kind of day over the periods of
    /// `mask`: each point's zone's legs, rail legs and walking legs (as `selection`'s blocks: all
    /// modes without `rail`, its rail with it, its legs then zero) times the point's
    /// weight `w` over its zone's points'. Three numbers a point.
    #[allow(clippy::too_many_arguments)]
    fn airport_legs(&self, market: u32, end: u32, xy: &[f32], w: &[f32], day: u32, mask: u32, rail: Option<&RailView<'_>>) -> Vec<f64> {
        let m = &self.m;
        let (n, day) = (w.len(), day as usize);
        let mut out = vec![0.; 3 * n];
        if xy.len() != 2 * n || market as usize >= m.places.len() || end > 1 {
            return out;
        }
        let zone: Vec<Option<usize>> = (0..n)
            .map(|i| {
                let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
                m.site_at(key).map(|c| m.cell_zone[c]).filter(|_| w[i] > 0.)
            })
            .collect();
        let mut by: HashMap<usize, (f64, [f64; 3])> = HashMap::new();
        for (i, z) in zone.iter().enumerate() {
            if let Some(z) = z {
                by.entry(*z).or_default().0 += w[i] as f64;
            }
        }
        let (off, items) = if end == 0 { &m.e_home } else { &m.e_act };
        for (&z, (_, e)) in by.iter_mut() {
            for q in (0..PERIODS).filter(|&q| mask >> q & 1 == 1) {
                if rail.is_some_and(|v| v.periods[q].is_none()) {
                    continue;
                }
                for &i in &items[off[z] as usize..off[z + 1] as usize] {
                    if m.everyday[i as usize].kind as usize != E_AIRPORT {
                        continue;
                    }
                    let v = self.e_legs(i as usize, 1., day, q, rail.and_then(|v| Some(v.e_share(v.periods[q]?, i as usize))));
                    e[0] += v[0];
                    e[1] += v[1];
                    e[2] += v[2];
                }
            }
        }
        for (i, z) in zone.iter().enumerate() {
            let Some(z) = z else { continue };
            let (t, e) = by[z];
            let f = w[i] as f64 / t;
            out[3 * i] = if rail.is_some() { 0. } else { e[0] * f };
            out[3 * i + 1] = e[1] * f;
            out[3 * i + 2] = e[2] * f;
        }
        out
    }
    /// T-3503: the regional layer's legs at 600 m squares `xy` (market metres) of place `market` on a
    /// kind of day over the periods of `mask`, as the zone figures count them: with other places, and
    /// (T-3509) the longer trips and long commutes between the place's own zones. Eight numbers a square: at
    /// the home end (longer trips, commutes and everyday outings of the
    /// people living there, there and back) legs, rail legs and walking legs, then the same at the destination end
    /// (other zones' people's longer trips there, commutes of the people working there, outings coming there; airports'
    /// left out, spread by their terminals instead, `airport_legs`). T-3987: eight numbers a square, a fourth at each
    /// end: the legs with no way at all, between zones with no car (on two landmasses, T-2216) and no plane, which
    /// the rest of the figures count as driving (rail's, negative, takes back what rail carries of them). A square takes its zone's legs by
    /// its site's share of the zone's people, attraction or jobs, as `selection` weighs them. `kinds`:
    /// bit 0 longer trips (with `LONG_HOLIDAYS` or `LONG_REST` only that part of them), bit 1 commutes, bit 2 + k
    /// everyday kind k. Without `rail` all modes and
    /// the walking with no rail; with it its rail legs and the walkers rail takes
    /// (negative), the legs zero.
    #[allow(clippy::too_many_arguments)]
    fn zone_legs(&self, market: u32, xy: &[f32], day: u32, mask: u32, kinds: u32, rail: Option<&RailView<'_>>) -> Vec<f64> {
        let m = &self.m;
        let (n, day) = (xy.len() / 2, day as usize);
        let mut out = vec![0f64; 8 * n];
        if market as usize >= m.places.len() {
            return out;
        }
        let nz = m.zones.len();
        // each square's zone and its shares of the zone's people, attraction and jobs
        let sq: Vec<Option<(usize, [f64; 3])>> = (0..n)
            .map(|i| {
                let key = ((xy[2 * i] / SITE_M).floor() as i32, (xy[2 * i + 1] / SITE_M).floor() as i32, market as usize);
                let c = m.site_at(key)?;
                let z = m.cell_zone[c];
                let (g, ci) = m.site(c);
                let zz = &m.zones[z];
                let jobs = if zz.jobs > 0. { ((g.city.jobs[ci] - g.city.pop[ci]) as f64 / 2.).max(0.) / zz.jobs } else { 0. };
                Some((z, [g.city.pop[ci] as f64 / zz.pop.max(1e-12), g.city.jobs[ci] as f64 / zz.w_attr.max(1e-12), jobs]))
            })
            .collect();
        let mut need = vec![false; nz];
        for &(z, _) in sq.iter().flatten() {
            need[z] = true;
        }
        // per zone: longer leaving, longer arriving, commutes of residents, of workers, outings of
        // residents, to here; four numbers each (legs, rail, walking, no way)
        let mut zl = vec![[0f64; 24]; nz];
        let add = |zl: &mut Vec<[f64; 24]>, z: usize, cat: usize, v: [f64; 4]| {
            for (e, x) in zl[z][4 * cat..4 * cat + 4].iter_mut().zip(v) {
                *e += x;
            }
        };
        let periods: Vec<usize> = (0..PERIODS).filter(|&q| mask >> q & 1 == 1 && rail.is_none_or(|v| v.periods[q].is_some())).collect();
        if kinds & 1 != 0 {
            if rail.is_none() {
                let sh: f64 = periods.iter().map(|&q| share_out(day, LONGER, q) as f64).sum();
                self.zone_longer_all(&need, sh, day, |z, dir, [v, nw], [hol, hol_nw]| {
                    add(&mut zl, z, dir, [long_part(kinds, v, || hol), 0., 0., long_part(kinds, nw, || hol_nw)])
                });
            } else if let Some(view) = rail {
                for &q in &periods {
                    let per = view.periods[q].unwrap();
                    let f = load_factor(day, LONGER, q) as f64;
                    for p in 0..view.pairs.len() {
                        let r = per.pair_rail.get(p).copied().unwrap_or(0.) as f64;
                        if r <= 0. {
                            continue;
                        }
                        let base = &view.pairs[p & !1];
                        let (a, b) = if p & 1 == 0 { (base.a as usize, base.b as usize) } else { (base.b as usize, base.a as usize) };
                        let (za, zb) = (&m.zones[a], &m.zones[b]);
                        if !need[a] && !need[b] {
                            continue;
                        }
                        let none = m.zone_pair_noway(za, zb);
                        // a's residents' trips among these, there and back: at their home and at the other end
                        let theirs = LEGS_OF_LONG * m.residents(za, zb) * r * f;
                        let theirs = long_part(kinds, theirs, || theirs * m.holiday_parts(PairEnd::Zone(za), PairEnd::Zone(zb)).0[0]);
                        for (end, z, here, there) in [(0, a, za, zb), (1, b, zb, za)] {
                            if need[z] {
                                let v = theirs * m.day_weight(day, end, here, Some(there), there.place);
                                add(&mut zl, z, end, [0., v, 0., if none { -v } else { 0. }]);
                            }
                        }
                    }
                }
            }
        }
        if kinds & 2 != 0 {
            for &q in &periods {
                let legs = (share_out(day, WORK, q) + share_ret(day, WORK, q)) as f64;
                let rail_legs = (TO_WORK[q] + TO_HOME[q]) as f64 * load_factor(day, WORK, q) as f64;
                if let Some(view) = rail {
                    let per = view.periods[q].unwrap();
                    for (i, cp) in view.cpairs.iter().enumerate() {
                        let (h, wg, nc) = m.commutes[cp.c as usize];
                        let (h, w) = (h as usize, m.comp_of_gid[wg as usize]);
                        if w == u32::MAX {
                            continue;
                        }
                        let r = nc as f64 * rail_legs * per.c_frac.get(i).copied().unwrap_or(0.) as f64;
                        let none = if cp.trip.apart { -r } else { 0. };
                        if need[h] {
                            add(&mut zl, h, 2, [0., r, 0., none]);
                        }
                        if need[w as usize] {
                            add(&mut zl, w as usize, 3, [0., r, 0., none]);
                        }
                    }
                } else {
                    for (end, (off, items)) in [(0usize, &m.c_home), (1, &m.c_work)] {
                        for z in (0..nz).filter(|&z| need[z]) {
                            for &c in &items[off[z] as usize..off[z + 1] as usize] {
                                let (h, wg, nc) = m.commutes[c as usize];
                                let v = nc as f64 * legs;
                                add(&mut zl, z, 2 + end, [v, 0., 0., if m.everyday_apart(h as u32, wg as u32) { v } else { 0. }]);
                            }
                        }
                    }
                }
            }
        }
        if (kinds & !(LONG_HOLIDAYS | LONG_REST)) >> 2 != 0 {
            let want = |k: usize| kinds >> (2 + k) & 1 == 1;
            let same = |pair: &EPair| m.gid_place[pair.a as usize] as usize == m.zones[pair.h as usize].place;
            for &q in &periods {
                if let Some(view) = rail {
                    let per = view.periods[q].unwrap();
                    for ep in view.epairs {
                        let pair = &m.everyday[ep.e as usize];
                        let k = pair.kind as usize;
                        if !want(k) || same(pair) {
                            continue;
                        }
                        let v = self.e_legs(ep.e as usize, 1., day, q, Some(view.e_share(per, ep.e as usize)));
                        let (h, a) = (pair.h as usize, m.comp_of_gid[pair.a as usize]);
                        let none = if ep.trip.apart { -v[1] } else { 0. };
                        if need[h] {
                            add(&mut zl, h, 4, [0., v[1], v[2], none]);
                        }
                        if a != u32::MAX && need[a as usize] && k != E_AIRPORT {
                            add(&mut zl, a as usize, 5, [0., v[1], v[2], none]);
                        }
                    }
                } else {
                    for (end, (off, items)) in [(0usize, &m.e_home), (1, &m.e_act)] {
                        for z in (0..nz).filter(|&z| need[z]) {
                            for &i in &items[off[z] as usize..off[z + 1] as usize] {
                                let pair = &m.everyday[i as usize];
                                let k = pair.kind as usize;
                                if !want(k) || same(pair) || (end == 1 && k == E_AIRPORT) {
                                    continue;
                                }
                                let v = self.e_legs(i as usize, 1., day, q, None);
                                add(&mut zl, z, 4 + end, [v[0], v[1], v[2], if m.everyday_apart(pair.h, pair.a) { v[0] } else { 0. }]);
                            }
                        }
                    }
                }
            }
        }
        for (i, s) in sq.iter().enumerate() {
            let Some((z, [pop, attr, jobs])) = *s else { continue };
            let v = &zl[z];
            for j in 0..4 {
                out[8 * i + j] = pop * (v[j] + v[8 + j] + v[16 + j]);
                out[8 * i + 4 + j] = attr * (v[4 + j] + v[20 + j]) + jobs * v[12 + j];
            }
            if rail.is_some() {
                out[8 * i] = 0.;
                out[8 * i + 4] = 0.;
            }
        }
        out
    }
    /// T-3503: every zone in `need`'s longer trips a day with its own place's other zones (T-3509)
    /// and other places' zones, all modes, at
    /// `sh` (the periods' outward shares summed), in legs: `f(zone, 0, its residents')` and
    /// `f(zone, 1, others' to it)` (`Market::residents`), each as all of them and those with no way, then the
    /// holidays among the two; the no way part (T-3987) those with zones it pairs one to one (`zone_pair_noway`).
    /// Its own and near places' open zones pair zone to zone as `zone_row`; every other place by the zone's share
    /// (`zone_place_eachway`), which for far places is linear in the zone's normalisers, so off a
    /// rush day their sum is worked out once for the zone's place (T-5958: the touristy tilt is
    /// linear in each end's touristiness, so a second sum weighted by the far places' takes it).
    fn zone_longer_all(&self, need: &[bool], sh: f64, day: usize, mut f: impl FnMut(usize, usize, [f64; 2], [f64; 2])) {
        let m = &self.m;
        let np = m.places.len();
        let spans = m.place_spans();
        let mut span_of = vec![None; np];
        for &(p, a, b) in &spans {
            span_of[p] = Some((a, b));
        }
        let rush = lean_sign(day) != 0.;
        let tilt = tour_tilt(day, LONGER) as f64;
        // per own place, once: its near places, its far places' rules both ways, and their sums, then the same
        // weighted by each far place's touristiness. A sum is the coefficients of a zone's rates (`pair_rates`):
        // out by `g` and `t`, back by `a` and `ta`; the holidays out by `g` and `t`; and the part of the two back
        // from abroad, where the holidays among them have another `HOLIDAY_B` and draw
        struct Own {
            near: Vec<usize>,
            far: Vec<(usize, PairRule, PairRule)>,
            sums: [[f64; 8]; 2],
        }
        let mut own: HashMap<usize, Own> = HashMap::new();
        for (z, zz) in m.zones.iter().enumerate().filter(|(z, _)| need[*z]) {
            let i = zz.place;
            let o = own.entry(i).or_insert_with(|| {
                let mut o = Own { near: vec![], far: vec![], sums: [[0.; 8]; 2] };
                for j in (0..np).filter(|&j| j != i && m.places[j].has) {
                    let r = m.pr(i, j);
                    if r.near {
                        o.near.push(j);
                        continue;
                    }
                    let (q, bk) = (&m.places[j], m.pr(j, i));
                    let (g, t) = (m.rule.ground(r.km), m.rule.tail(r.km));
                    let (wg, wt) = (r.bg, r.bt);
                    let (wbg, wbt) = (bk.bg, bk.bt);
                    let there = q.pair_rates();
                    let (abroad, extra) = (m.abroad(i, j), q.holiday_rates(m.abroad(i, j)));
                    let hol = |whole: f64, extra: f64| whole * holiday_share(abroad, whole, extra);
                    let (out_g, out_t, back_g, back_t) = (wg * g * there.a, wt * t * there.ta, wbg * g * there.g, wbt * t * there.t);
                    let from_abroad = if abroad { [back_g, back_t] } else { [0.; 2] };
                    let s = [out_g, out_t, back_g, back_t, hol(out_g, wg * g * extra.a), hol(out_t, wt * t * extra.ta), from_abroad[0], from_abroad[1]];
                    let [sums, toured] = &mut o.sums;
                    for k in 0..8 {
                        sums[k] += s[k];
                        toured[k] += s[k] * q.tour as f64;
                    }
                    if rush {
                        o.far.push((j, r, bk));
                    }
                }
                o
            });
            let (mut out, mut back, mut nw_out, mut nw_back) = (0f64, 0f64, 0f64, 0f64);
            // (the holidays among each)
            let (mut h_out, mut h_back, mut h_nw_out, mut h_nw_back) = (0f64, 0f64, 0f64, 0f64);
            // the zone's own place's other zones (T-3509: they count in its figures too), then near places'
            for (a, b) in span_of[i].into_iter().chain(o.near.iter().filter_map(|&j| span_of[j])) {
                for w in (a..b).filter(|&w| w != z) {
                    let zb = &m.zones[w];
                    let (t, res) = m.eachway_split(zz, zb);
                    if t >= m.rule.min_trips {
                        let (go, come) = (LEGS_OF_LONG * t * res * m.day_weight(day, 0, zz, Some(zb), zb.place), LEGS_OF_LONG * t * (1. - res) * m.day_weight(day, 1, zz, Some(zb), zb.place));
                        let [h_go, h_come] = m.holiday_parts(PairEnd::Zone(zz), PairEnd::Zone(zb)).0;
                        out += go;
                        back += come;
                        h_out += go * h_go;
                        h_back += come * h_come;
                        if m.zone_pair_noway(zz, zb) {
                            nw_out += go;
                            nw_back += come;
                            h_nw_out += go * h_go;
                            h_nw_back += come * h_come;
                        }
                    }
                }
            }
            for &j in o.near.iter().filter(|&&j| span_of[j].is_none()) {
                let (t, res) = (m.zone_place_eachway(zz, j), m.place_residents(zz, j));
                let (go, come) = (LEGS_OF_LONG * t * res * m.day_weight(day, 0, zz, None, j), LEGS_OF_LONG * t * (1. - res) * m.day_weight(day, 1, zz, None, j));
                let [h_go, h_come] = m.holiday_parts(PairEnd::Zone(zz), PairEnd::Place(j)).0;
                out += go;
                back += come;
                h_out += go * h_go;
                h_back += come * h_come;
            }
            // a far place's: the trips of the zone's residents there, and of its residents here, are the two
            // `directed` figures whose mean is `zone_place_eachway`
            if rush {
                for (j, r, bk) in &o.far {
                    let abroad = m.abroad(i, *j);
                    let ((here, here_x), (there, there_x)) = (m.end_rates(PairEnd::Zone(zz), abroad), m.end_rates(PairEnd::Place(*j), abroad));
                    let curves = (m.rule.ground(r.km), m.rule.tail(r.km));
                    let (go, h_go) = Market::holiday_way(abroad, (r.bg, r.bt), &here, (&there, &there_x), curves);
                    let (come, h_come) = Market::holiday_way(abroad, (bk.bg, bk.bt), &there, (&here, &here_x), curves);
                    let (go, come) = (go * m.day_weight(day, 0, zz, None, *j), come * m.day_weight(day, 1, zz, None, *j));
                    out += go;
                    back += come;
                    h_out += go * h_go;
                    h_back += come * h_come;
                }
            } else {
                let w = zz.pair_rates();
                // out, back, and the holidays among each
                let of = |s: &[f64; 8]| {
                    let come = |abroad: bool, g: f64, t: f64| {
                        let (whole, extra) = (w.a * g + w.ta * t, zz.holiday_rates(abroad, m.places[i].hx));
                        whole * holiday_share(abroad, whole, extra.a * g + extra.ta * t)
                    };
                    [w.g * s[0] + w.t * s[1], w.a * s[2] + w.ta * s[3], w.g * s[4] + w.t * s[5], come(false, s[2] - s[6], s[3] - s[7]) + come(true, s[6], s[7])]
                };
                let (plain, toured) = (of(&o.sums[0]), of(&o.sums[1]));
                let here = 1. + tilt * zz.tour as f64;
                for (k, to) in [&mut out, &mut back, &mut h_out, &mut h_back].into_iter().enumerate() {
                    *to += if tilt == 0. { plain[k] } else { here * plain[k] + tilt * toured[k] };
                }
            }
            f(z, 0, [out * sh, nw_out * sh], [h_out * sh, h_nw_out * sh]);
            f(z, 1, [back * sh, nw_back * sh], [h_back * sh, h_nw_back * sh]);
        }
    }
    /// T-2747: `station_flows`'s numbers, by far zone only where the station reaches; None with no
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
    /// T-409: `selection_flows_day` with only its rail numbers, the rest zero: what a market beside
    /// another adds to that one's answer. Packed as `selection_all_day`.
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
    /// T-3500: `airport_legs` (the airport trips across zone lines at points of a place, one end).
    pub fn airport_legs_day(&self, market: u32, end: u32, xy: &[f32], w: &[f32], day: u32, mask: u32, rail: bool) -> Vec<f64> {
        self.airport_legs(market, end, xy, w, day, mask, rail.then(|| self.rail_view(None)).as_ref())
    }
    /// The kept final's rail part of `airport_legs_day`.
    pub fn shown_airport_legs_day(&self, market: u32, end: u32, xy: &[f32], w: &[f32], day: u32) -> Vec<f64> {
        let Some(h) = &self.shown else { return vec![] };
        self.airport_legs(market, end, xy, w, day, h.mask, Some(&self.rail_view(Some(h))))
    }
    /// T-3503: `zone_legs` (the regional layer's legs at a place's squares, both ends).
    pub fn zone_legs_day(&self, market: u32, xy: &[f32], day: u32, mask: u32, kinds: u32, rail: bool) -> Vec<f64> {
        self.zone_legs(market, xy, day, mask, kinds, rail.then(|| self.rail_view(None)).as_ref())
    }
    /// The kept final's rail part of `zone_legs_day`.
    pub fn shown_zone_legs_day(&self, market: u32, xy: &[f32], day: u32, kinds: u32) -> Vec<f64> {
        let Some(h) = &self.shown else { return vec![] };
        self.zone_legs(market, xy, day, h.mask, kinds, Some(&self.rail_view(Some(h))))
    }
    /// T-3503: the everyday outings across a zone line with another place, by place and purpose, in period `q`
    /// (a weekday): for each with any, the place's index, the purpose's, then the legs with an end there (both ends
    /// counted, all modes, the same in every part of the market), this network's rail legs, the
    /// walking legs (the walkers this network's rail takes out), the walking legs with no rail and (T-2216) the
    /// legs between two landmasses or two zones' lands (no car, no walking) and this network's rail legs of them.
    /// Empty before the period is solved.
    pub fn everyday_place_legs(&self, q: usize) -> Vec<f64> {
        self.per(q).map_or(vec![], |s| self.place_legs_on(q, Some(s)))
    }
    /// T-4192: `everyday_place_legs` as on no network (`bare_summary`).
    pub fn bare_everyday_place_legs(&self, q: usize) -> Vec<f64> {
        if q >= PERIODS {
            return vec![];
        }
        self.place_legs_on(q, None)
    }
    /// T-4610: `everyday_place_legs` for the outings of one place alone, by the place at their other end
    /// (the same eight numbers, `place` being the partner), so a zone's bubbles can count each pair's.
    pub fn everyday_partner_legs(&self, q: usize, place: u32) -> Vec<f64> {
        self.per(q).map_or(vec![], |s| self.partner_legs_on(q, Some(s), place))
    }
    /// T-4192: `everyday_partner_legs` as on no network (`bare_summary`).
    pub fn bare_everyday_partner_legs(&self, q: usize, place: u32) -> Vec<f64> {
        if q >= PERIODS {
            return vec![];
        }
        self.partner_legs_on(q, None, place)
    }
}
impl IntercityApi {
    fn place_legs_on(&self, q: usize, s: Option<&Period>) -> Vec<f64> {
        let mut by = vec![[0f64; 6]; self.m.places.len() * KIND_COUNT];
        self.each_everyday(q, s, |h, a, k, d| {
            for p in [h, a] {
                for (x, y) in by[p * KIND_COUNT + k].iter_mut().zip(d) {
                    *x += y;
                }
            }
        });
        Self::pack_everyday(by.iter().enumerate())
    }
    fn partner_legs_on(&self, q: usize, s: Option<&Period>, place: u32) -> Vec<f64> {
        let mut by = std::collections::BTreeMap::<usize, [f64; 6]>::new();
        self.each_everyday(q, s, |h, a, k, d| {
            let other = if h == place as usize { a } else if a == place as usize { h } else { return };
            for (x, y) in by.entry(other * KIND_COUNT + k).or_default().iter_mut().zip(d) {
                *x += y;
            }
        });
        Self::pack_everyday(by.iter().map(|(p, v)| (*p, v)))
    }
    /// Each everyday outing across a zone line in period `q` (places `h`, `a`, kind `k`) as what it adds to the numbers
    /// of both its places (`everyday_place_legs`' six, in its order): once for its legs, then once for the rail's
    /// share of them on the period `s` (none: no rail, T-4192).
    fn each_everyday(&self, q: usize, s: Option<&Period>, mut add: impl FnMut(usize, usize, usize, [f64; 6])) {
        let m = &self.m;
        let ends = |pair: &EPair| (m.zones[pair.h as usize].place, m.gid_place[pair.a as usize] as usize);
        for pair in &m.everyday {
            let (h, a) = ends(pair);
            if h == a {
                continue;
            }
            let k = pair.kind as usize;
            let legs = pair.trips as f64 * (OUTWARD[k][q] + RETURN[k][q]) as f64;
            let apart = m.everyday_apart(pair.h, pair.a);
            let walk = legs * pair.walk as f64;
            add(h, a, k, [legs, 0., walk, walk, if apart { legs } else { 0. }, 0.]);
        }
        let Some(s) = s else { return };
        for (ei, ep) in self.epairs.iter().enumerate() {
            let pair = &m.everyday[ep.e as usize];
            let (h, a) = ends(pair);
            if h == a {
                continue;
            }
            let k = pair.kind as usize;
            let rail = pair.trips as f64 * (OUTWARD[k][q] + RETURN[k][q]) as f64 * s.e_frac.get(ei).copied().unwrap_or(0.) as f64;
            let apart = m.everyday_apart(pair.h, pair.a);
            add(h, a, k, [0., rail, -rail * pair.walk as f64, 0., 0., if apart { rail } else { 0. }]);
        }
    }
    /// `by`: each index (place x `KIND_COUNT` + kind) with its six numbers.
    fn pack_everyday<'a>(by: impl Iterator<Item = (usize, &'a [f64; 6])>) -> Vec<f64> {
        let mut out = vec![];
        for (i, v) in by.filter(|(_, v)| v[0] > 0.) {
            out.extend([(i / KIND_COUNT) as f64, everyday_purpose(i % KIND_COUNT) as f64, v[0], v[1], v[2].max(0.), v[3], v[4], v[5]]);
        }
        out
    }
}
#[wasm_bindgen]
impl IntercityApi {
    /// `station_flows` on a kind of day (T-260): each period weighed by the market's load factor.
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

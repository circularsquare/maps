//! T-279: routed drives between the market's places (pipeline/market_drives.py, docs/regional.md
//! 5.1): per pair of places on one landmass within 1,500 km, the routed drive's minutes and road km
//! as ratios to the rule's, and the ferry it takes over open water. A pair with no entry keeps the
//! rule; the market applies a pair's ratios to each of its zone pairs' own distances, times each
//! zone's own detour towards the other place (T-2424).
use super::{Cost, LONG_OCCUPANCY};
#[cfg(test)]
use super::FARE_MIN_PER_USD;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

/// The car ferry OSM maps where a car takes one (T-2424; Anita 2026-11-04: "quite expensive"):
/// minutes and fare per car, each a base plus per km; the base is check-in, the wait for a sailing,
/// loading and unloading (notes/T-2424.md). pipeline/market_drives.py routes with the same numbers.
const FERRY_MIN: f32 = 90.;
const FERRY_KMH: f32 = 30.;
const FERRY_USD: f32 = 80.;
const FERRY_USD_PER_KM: f32 = 0.5;

/// A pair of places' drive against the rule: minutes and road km as ratios, the ferries' km and
/// how many.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Drive {
    pub rt: f32,
    pub rk: f32,
    pub ferry_km: f32,
    pub ferries: u8,
}
impl Drive {
    pub const RULE: Drive = Drive { rt: 1., rk: 1., ferry_km: 0., ferries: 0 };
    /// The ferries' minutes and each person's share of their fares.
    pub fn ferry_cost(&self) -> Cost {
        if self.ferries == 0 {
            return Cost::default();
        }
        let n = self.ferries as f32;
        Cost { min: n * FERRY_MIN + self.ferry_km * 60. / FERRY_KMH, usd: (n * FERRY_USD + self.ferry_km * FERRY_USD_PER_KM) / LONG_OCCUPANCY }
    }
}

/// The routed drives, and the zone detours (T-2424) of the places that have them here: an open pack's, given with
/// the pack (`open`), or every place's from a table that still holds them all.
#[derive(Clone, Default)]
pub(super) struct Drives {
    table: Rc<Table>,
    /// by place
    detours: Vec<Option<Rc<Detours>>>,
}
#[derive(Default)]
struct Table {
    /// each place's pairs with later places (`off`, CSR), ascending
    off: Vec<u32>,
    to: Vec<(u16, i8, i8)>,
    /// (place a < place b, ferry km, ferries), ascending
    ferry: Vec<(u32, u32, f32, u8)>,
    /// the place of each id in the table's order, which the detours name places by
    ids: Vec<Option<usize>>,
    /// T-7520: by place, whether `market-zones.bin` has detours for it; none where the table holds them itself
    listed: Option<Vec<bool>>,
}
/// A place's zones' detours towards other places.
#[derive(Default)]
struct Detours {
    groups: Vec<Group>,
    dense: Vec<[i8; 2]>,
    sparse: Vec<(u16, i8, i8)>,
}
/// The detours towards place `other`: a dense group's `n` entries are the place's zones in order (`Detours::dense`),
/// a sparse one's (zone, minutes, road km) by zone (`Detours::sparse`); a zone not listed drives as its place's centre.
struct Group {
    other: usize,
    first: usize,
    n: usize,
    dense: bool,
}

impl Drives {
    /// T-2496: heap bytes (`demand::mem`).
    pub(super) fn heap_bytes(&self) -> usize {
        use crate::demand::mem::vb;
        let t = &self.table;
        vb(&t.off) + vb(&t.to) + vb(&t.ferry) + vb(&t.ids) + t.listed.as_ref().map_or(0, vb) + vb(&self.detours) + self.detours.iter().flatten().map(|d| vb(&d.groups) + vb(&d.dense) + vb(&d.sparse)).sum::<usize>()
    }
}
fn bad() -> String {
    "invalid market drives".to_string()
}
fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}
/// T-2424: a whole section of detours by place: a u32 count, then groups of u16 (place, other place, k), places as
/// positions in `ids`, each with k (u16 zone, i8 minutes, i8 road km), or with k's top bit set its low bits' zones in
/// order, each (i8 minutes, i8 road km). Groups of places not here are skipped.
fn decode_groups(b: &[u8], ids: &[Option<usize>]) -> Result<BTreeMap<usize, Detours>, String> {
    let mut p = 0usize;
    let mut out: BTreeMap<usize, Detours> = BTreeMap::new();
    for _ in 0..u32_at(take_bytes(b, &mut p, 4)?, 0) {
        let h = take_bytes(b, &mut p, 6)?;
        let place = |i: usize| ids.get(u16_at(h, i) as usize).copied().ok_or_else(bad);
        let (at, other, k) = (place(0)?, place(2)?, u16_at(h, 4));
        let (dense, n) = (k & 0x8000 != 0, (k & 0x7fff) as usize);
        let e = take_bytes(b, &mut p, if dense { 2 } else { 4 } * n)?;
        let (Some(at), Some(other)) = (at, other) else { continue };
        let d = out.entry(at).or_default();
        let first = if dense { d.dense.len() } else { d.sparse.len() };
        d.groups.push(Group { other, first, n, dense });
        if dense {
            d.dense.extend(e.chunks_exact(2).map(|c| [c[0] as i8, c[1] as i8]));
        } else {
            d.sparse.extend(e.chunks_exact(4).map(|c| (u16_at(c, 0), c[2] as i8, c[3] as i8)));
        }
    }
    if p != b.len() {
        return Err(bad());
    }
    for d in out.values_mut() {
        d.groups.sort_unstable_by_key(|g| g.other);
        d.groups.dedup_by_key(|g| g.other);
        d.groups.shrink_to_fit();
        d.dense.shrink_to_fit();
        d.sparse.shrink_to_fit();
    }
    Ok(out)
}
fn take_bytes<'a>(b: &'a [u8], p: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let s = b.get(*p..*p + n).ok_or_else(bad)?;
    *p += n;
    Ok(s)
}
fn ratio(q: i8) -> f32 {
    (q as f32 / 64.).exp()
}
impl Drives {
    /// The table as `market_drives.py` writes it, its zone ids placed by `place_of`, `np` places.
    /// Ids no place has are skipped (a table built for more or fewer places than the registry's).
    pub fn decode(b: &[u8], place_of: &HashMap<&str, usize>, np: usize) -> Result<Drives, String> {
        if np > 1 << 16 {
            return Err("market drives: more places than the table's u16 can name".into());
        }
        let mut p = 0usize;
        let mut take = |n: usize| take_bytes(b, &mut p, n);
        if take(4)? != b"TWD1" {
            return Err(bad());
        }
        let n = u32_at(take(4)?, 0) as usize;
        let mut ids = Vec::with_capacity(n);
        for _ in 0..n {
            let len = take(1)?[0] as usize;
            let id = std::str::from_utf8(take(len)?).map_err(|_| bad())?;
            ids.push(place_of.get(id).copied().filter(|&q| q < np));
        }
        let counts: Vec<usize> = take(2 * n)?.chunks_exact(2).map(|c| u16_at(c, 0) as usize).collect();
        let mut all: Vec<(u32, u32, i8, i8)> = Vec::with_capacity(counts.iter().sum());
        let mut pair_places = Vec::with_capacity(all.capacity());
        for (a, &k) in counts.iter().enumerate() {
            for e in take(4 * k)?.chunks_exact(4) {
                let bi = u16_at(e, 0) as usize;
                let pa = ids[a];
                let pb = *ids.get(bi).ok_or_else(bad)?;
                let pp = match (pa, pb) {
                    (Some(x), Some(y)) if x != y => Some((x.min(y) as u32, x.max(y) as u32)),
                    _ => None,
                };
                if let Some((x, y)) = pp {
                    all.push((x, y, e[2] as i8, e[3] as i8));
                }
                pair_places.push(pp);
            }
        }
        let nf = u32_at(take(4)?, 0) as usize;
        let mut ferry = Vec::with_capacity(nf);
        for e in take(7 * nf)?.chunks_exact(7) {
            let i = u32_at(e, 0) as usize;
            if let Some(&Some((x, y))) = pair_places.get(i) {
                ferry.push((x, y, u16_at(e, 4) as f32, e[6]));
            }
        }
        // after the ferries (a table from before T-2424 ends there), every place's detours; or T-7520 no groups and the
        // index of `market-zones.bin`: per id u32 (offset, length), then the file's u32 length and SHA-256
        let rest = &b[p..];
        let mut detours: Vec<Option<Rc<Detours>>> = vec![None; np];
        let mut listed = None;
        if rest.len() > 4 && u32_at(rest, 0) == 0 {
            if rest.len() != 4 + 8 * n + 4 + 32 {
                return Err(bad());
            }
            let mut has = vec![false; np];
            for (e, id) in rest[4..].chunks_exact(8).zip(&ids) {
                if let Some(q) = *id {
                    has[q] = u32_at(e, 4) > 0;
                }
            }
            listed = Some(has);
        } else if !rest.is_empty() {
            for (q, d) in decode_groups(rest, &ids)? {
                detours[q] = Some(Rc::new(d));
            }
        }
        all.sort_unstable_by_key(|e| (e.0, e.1));
        all.dedup_by_key(|e| (e.0, e.1));
        ferry.sort_unstable_by_key(|e| (e.0, e.1));
        let mut off = vec![0u32; np + 1];
        for e in &all {
            off[e.0 as usize + 1] += 1;
        }
        for i in 0..np {
            off[i + 1] += off[i];
        }
        Ok(Drives { table: Rc::new(Table { off, to: all.into_iter().map(|e| (e.1 as u16, e.2, e.3)).collect(), ferry, ids, listed }), detours })
    }
    /// T-7520: `place`'s pack opens with `block`, its part of `market-zones.bin` inflated (a `decode_groups` section),
    /// empty for a place the table lists no detours for. A block missing or not listed is refused: read as no
    /// detours, it would change the market's figures with nothing to say so.
    pub fn open(&mut self, place: usize, block: &[u8]) -> Result<(), String> {
        let listed = self.table.listed.as_ref().is_some_and(|l| l[place]);
        if listed == block.is_empty() {
            return Err(format!("place {place}: its zone detours are {}", if listed { "missing" } else { "not in the drives table" }));
        }
        if listed {
            let mut d = decode_groups(block, &self.table.ids)?;
            if d.keys().any(|&q| q != place) {
                return Err(format!("place {place}: another place's zone detours"));
            }
            self.detours[place] = d.remove(&place).map(Rc::new);
        }
        Ok(())
    }
    /// `place`'s pack closed: the detours that came with it go (those of a table holding them all stay).
    pub fn close(&mut self, place: usize) {
        if self.table.listed.is_some() {
            self.detours[place] = None;
        }
    }
    /// T-2424: zone `k` of place `i`'s own drive towards place `j` over its place's (minutes, road
    /// km); (1, 1) where the table has none.
    pub fn zone(&self, i: usize, k: u32, j: usize) -> (f32, f32) {
        let Some(Some(d)) = self.detours.get(i) else { return (1., 1.) };
        let Ok(g) = d.groups.binary_search_by_key(&j, |g| g.other) else { return (1., 1.) };
        let Group { first, n, dense, .. } = d.groups[g];
        let q = if dense {
            ((k as usize) < n).then(|| d.dense[first + k as usize])
        } else {
            let es = &d.sparse[first..first + n];
            es.binary_search_by_key(&k, |e| e.0 as u32).ok().map(|x| [es[x].1, es[x].2])
        };
        q.map_or((1., 1.), |[t, r]| (ratio(t), ratio(r)))
    }
    /// Pairs in the table.
    pub fn len(&self) -> usize {
        self.table.to.len()
    }
    /// Places i and j's drive; the rule's where the table has none.
    pub fn get(&self, i: usize, j: usize) -> Drive {
        let t = &self.table;
        let (a, b) = (i.min(j), i.max(j));
        if a == b || a + 1 >= t.off.len() {
            return Drive::RULE;
        }
        let s = &t.to[t.off[a] as usize..t.off[a + 1] as usize];
        let Ok(k) = s.binary_search_by_key(&(b as u16), |e| e.0) else { return Drive::RULE };
        let mut d = Drive { rt: ratio(s[k].1), rk: ratio(s[k].2), ferry_km: 0., ferries: 0 };
        if let Ok(f) = t.ferry.binary_search_by_key(&(a as u32, b as u32), |e| (e.0, e.1)) {
            d.ferry_km = t.ferry[f].2;
            d.ferries = t.ferry[f].3;
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of places "a", "b", "c", "x" (x unknown here): a-b, a-c with a ferry, b-x.
    fn bytes() -> Vec<u8> {
        let mut b = b"TWD1".to_vec();
        b.extend(4u32.to_le_bytes());
        for id in ["a", "b", "c", "x"] {
            b.push(1);
            b.extend(id.as_bytes());
        }
        for n in [2u16, 1, 0, 0] {
            b.extend(n.to_le_bytes());
        }
        for (to, lt, lk) in [(1u16, 64i8, -32i8), (2, 0, 0), (3, 10, 10)] {
            b.extend(to.to_le_bytes());
            b.extend([lt as u8, lk as u8]);
        }
        b.extend(1u32.to_le_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(80u16.to_le_bytes());
        b.push(1);
        b
    }

    #[test]
    fn decodes_by_place_both_ways() {
        let place_of: HashMap<&str, usize> = [("a", 2), ("b", 0), ("c", 1)].into_iter().collect();
        let d = Drives::decode(&bytes(), &place_of, 3).unwrap();
        assert_eq!(d.len(), 2);
        let ab = d.get(2, 0);
        assert_eq!(ab, d.get(0, 2));
        assert!((ab.rt - std::f32::consts::E).abs() < 1e-5 && (ab.rk - (-0.5f32).exp()).abs() < 1e-6);
        assert_eq!(ab.ferries, 0);
        let ac = d.get(1, 2);
        assert_eq!((ac.rt, ac.rk, ac.ferry_km, ac.ferries), (1., 1., 80., 1));
        assert_eq!(d.get(0, 1), Drive::RULE);
        assert_eq!(d.get(1, 1), Drive::RULE);
        assert_eq!(Drives::default().get(0, 1), Drive::RULE);
        assert!(Drives::decode(&bytes()[..20], &place_of, 3).is_err());
    }

    #[test]
    fn zone_detours_by_place_and_zone() {
        // the same table, then zone 3 of "a" towards "b" and zone 0 of "x" (unknown) towards "a",
        // and densely "c"'s three zones towards "a"
        let mut b = bytes();
        b.extend(3u32.to_le_bytes());
        for (a, o, zs) in [(0u16, 1u16, vec![(3u16, 64i8, -64i8)]), (3, 0, vec![(0, 10, 10)])] {
            for v in [a, o, zs.len() as u16] {
                b.extend(v.to_le_bytes());
            }
            for (k, t, r) in zs {
                b.extend(k.to_le_bytes());
                b.extend([t as u8, r as u8]);
            }
        }
        for v in [2u16, 0, 0x8000 | 3] {
            b.extend(v.to_le_bytes());
        }
        for q in [0i8, 0, 64, 0, 0, -64] {
            b.push(q as u8);
        }
        let place_of: HashMap<&str, usize> = [("a", 2), ("b", 0), ("c", 1)].into_iter().collect();
        let d = Drives::decode(&b, &place_of, 3).unwrap();
        assert_eq!(d.get(2, 0), Drives::decode(&bytes(), &place_of, 3).unwrap().get(2, 0));
        let (t, r) = d.zone(2, 3, 0);
        assert!((t - std::f32::consts::E).abs() < 1e-5 && (r - (-1f32).exp()).abs() < 1e-6);
        assert_eq!(d.zone(2, 3, 1), (1., 1.));
        assert_eq!(d.zone(2, 2, 0), (1., 1.));
        assert_eq!(d.zone(0, 3, 2), (1., 1.));
        assert_eq!(Drives::default().zone(0, 0, 1), (1., 1.));
        // "c" is place 1, "a" place 2
        assert_eq!(d.zone(1, 0, 2), (1., 1.));
        assert!((d.zone(1, 1, 2).0 - std::f32::consts::E).abs() < 1e-5 && d.zone(1, 1, 2).1 == 1.);
        assert!((d.zone(1, 2, 2).1 - (-1f32).exp()).abs() < 1e-6);
        assert_eq!(d.zone(1, 3, 2), (1., 1.));
        assert!(Drives::decode(&b[..b.len() - 1], &place_of, 3).is_err());
    }

    /// T-7520 (docs/regional.md "Sites, pairs and what is solved"): a table holding every place's detours, and the same
    /// table with an index and the detours a block per place, give the same detours and zone pair ratios between the
    /// open places, one closed and opened again too.
    #[test]
    fn detours_by_place_are_those_of_the_whole_table() {
        use super::super::tests::{rows_json, world_packs, RULE};
        use super::super::MarketPacks;
        // (p9 is not a place here; the table's order is not the places')
        let ids = ["p2", "p9", "p0", "p1", "p3"];
        let mut head = b"TWD1".to_vec();
        head.extend(5u32.to_le_bytes());
        for id in ids {
            head.push(2);
            head.extend(id.as_bytes());
        }
        for n in [2u16, 0, 1, 0, 0] {
            head.extend(n.to_le_bytes());
        }
        for (to, lt, lk) in [(2u16, 20i8, 5i8), (3, -6, 4), (3, 9, 12)] {
            head.extend(to.to_le_bytes());
            head.extend([lt as u8, lk as u8]);
        }
        head.extend(0u32.to_le_bytes());
        let sparse = |a: u16, o: u16, zs: &[(u16, i8, i8)]| {
            let mut b: Vec<u8> = [a, o, zs.len() as u16].iter().flat_map(|v| v.to_le_bytes()).collect();
            for &(k, t, r) in zs {
                b.extend(k.to_le_bytes());
                b.extend([t as u8, r as u8]);
            }
            b
        };
        let dense = |a: u16, o: u16, zs: &[(i8, i8)]| {
            let mut b: Vec<u8> = [a, o, 0x8000 | zs.len() as u16].iter().flat_map(|v| v.to_le_bytes()).collect();
            b.extend(zs.iter().flat_map(|&(t, r)| [t as u8, r as u8]));
            b
        };
        // each id's groups; p3 has none
        let groups: [Vec<Vec<u8>>; 5] = [
            vec![dense(0, 2, &[(7, -7), (11, 3)]), sparse(0, 1, &[(1, 40, 40)]), sparse(0, 3, &[(1, -12, 8)])],
            vec![sparse(1, 2, &[(0, 50, 50)])],
            vec![sparse(2, 3, &[(0, 13, -9), (2, 30, 25)]), dense(2, 0, &[(0, 0), (-20, 15), (64, -64)])],
            vec![sparse(3, 2, &[(1, 17, 21)])],
            vec![],
        ];
        let section = |gs: &[Vec<u8>]| [(gs.len() as u32).to_le_bytes().to_vec(), gs.concat()].concat();
        let whole = [head.clone(), section(&groups.concat())].concat();
        let blocks: Vec<Vec<u8>> = groups.iter().map(|g| if g.is_empty() { vec![] } else { section(g) }).collect();
        let mut table = [head, vec![0; 4]].concat();
        let mut at = 0u32;
        for b in &blocks {
            table.extend(at.to_le_bytes());
            table.extend((b.len() as u32).to_le_bytes());
            at += b.len() as u32;
        }
        table.extend(at.to_le_bytes());
        table.extend([0u8; 32]);

        let packs = world_packs();
        let world = format!(r#"{{"frame":{{"kind":"equirect","lon":0,"lat":50}},"rule":{RULE},"places":5,"rows":{},"attractions":[]}}"#, rows_json(&packs));
        let block = |place: usize| &blocks[ids.iter().position(|id| *id == format!("p{place}")).unwrap()][..];
        let (mut one, mut two) = (MarketPacks::new(&world).unwrap(), MarketPacks::new(&world).unwrap());
        assert_eq!(one.set_drives(&whole).unwrap(), two.set_drives(&table).unwrap());
        for (p, pack) in packs.iter().enumerate() {
            one.add(pack, &[]).unwrap();
            two.add(pack, block(p)).unwrap();
        }
        // how many zone pairs' ratios are not their places'
        let same = |one: &MarketPacks, two: &MarketPacks| {
            let (a, b) = (one.market().unwrap().m, two.market().unwrap().m);
            for (&i, &j) in one.zones.keys().flat_map(|i| one.zones.keys().map(move |j| (i, j))) {
                for k in 0..5 {
                    assert_eq!(a.drives.zone(i, k, j), b.drives.zone(i, k, j), "place {i} zone {k} to {j}");
                }
            }
            let mut own = 0;
            for (x, y) in a.zones.iter().zip(&b.zones) {
                for (v, w) in a.zones.iter().zip(&b.zones) {
                    let (r, s) = (a.pr(x.place, v.place), b.pr(y.place, w.place));
                    assert_eq!(a.zone_ratios(&r, x, v), b.zone_ratios(&s, y, w));
                    own += (a.zone_ratios(&r, x, v) != (r.rt, r.rk)) as usize;
                }
            }
            own
        };
        let all = same(&one, &two);
        assert!(all > 0);
        let before = two.market().unwrap().m;
        for m in [&mut one, &mut two] {
            assert!(m.remove(0));
        }
        assert!(same(&one, &two) < all);
        assert_eq!(two.drives.zone(0, 2, 2), (1., 1.), "a closed place's detours are dropped");
        assert_ne!(before.drives.zone(0, 2, 2), (1., 1.), "a market made before keeps them");
        // a block missing, another place's, or one the table does not list is refused, and the pack stays closed
        for wrong in [&[][..], block(1), &block(0)[..9]] {
            assert!(two.add(&packs[0], wrong).is_err());
        }
        assert!(two.add(&packs[3], block(1)).is_err());
        assert_eq!(two.places(), [1, 2, 3]);
        one.add(&packs[0], &[]).unwrap();
        two.add(&packs[0], block(0)).unwrap();
        assert_eq!(same(&one, &two), all);
        assert!(MarketPacks::new(&world).unwrap().set_drives(&table[..table.len() - 1]).is_err());
    }

    #[test]
    fn a_ferry_is_a_base_and_per_km() {
        let f = |km, n| Drive { ferry_km: km, ferries: n, ..Drive::RULE }.ferry_cost().at(FARE_MIN_PER_USD);
        assert_eq!(f(80., 0), 0.);
        let per = FERRY_MIN + FERRY_USD * FARE_MIN_PER_USD / LONG_OCCUPANCY;
        assert!((f(0., 1) - per).abs() < 1e-4);
        assert!((f(70., 1) - f(35., 1) - (35. * 60. / FERRY_KMH + 35. * FERRY_USD_PER_KM * FARE_MIN_PER_USD / LONG_OCCUPANCY)).abs() < 1e-3);
    }
}

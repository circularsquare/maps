//! Load only: what a save from before the track rework needs to become today's records (notes/T-3444-design/
//! 07-saves.md "How old saves load"). Frozen copies of rules live code no longer has, with no other callers but
//! `realsave`, which lays its bundles by the same run rule (`lay_bundles`).

use super::geom;
use super::net::{entry_part, path_dir, path_edge, path_key, path_part, Bundle, EdgeData, Network, PathEntry, RoutedBack, Tracks};
use super::world::Op;
use std::collections::{HashMap, HashSet};

/// The pair-beside rule as it stood before bundles (`twin_at`, T-255, T-1895): another piece running parallel (the sine
/// of the angle between them at most this) ...
const TWIN_SIN: f64 = 0.03;
/// ... 4 to 15 ground m off (half quad's 8 m spacing to 1.25 x the 12 m of track drawn beside track), the nearest.
const TWIN_MIN_M: f64 = 4.0;
const TWIN_MAX_M: f64 = 15.0;
/// `twins`' grid cell, ground m: at least 1.34 x `TWIN_MAX_M` (its listing reaches 0.75 of a cell).
const GRID_M: f64 = 100.0;

/// T-3949: a network from a save without `LBN1` gets its bundles once, from the old rule asked at each piece's middle
/// (as doubling up asked it): every piece and the nearest it finds beside it are one bundle, in other slots, and the
/// pieces so linked, one after another, make one bundle. Slots alternate across (a third pair beside a quad gets the
/// first pair's slot, so each piece's neighbour across is still the nearest of another slot). A save's old crossover diagonals (`Network::loaded_crossovers`) are in none.
/// Needs the network derived; changes nothing else.
pub fn find_bundles(net: &mut Network) {
    let edges = candidates(net);
    let beside: Vec<(u32, u32, u8)> = twins(net, &edges).into_iter().map(|(e, f)| (e, f, 1)).collect();
    lay_bundles(net, &beside);
}

/// The bundles of pieces known to lie side by side, `beside` as (piece, piece, 1 in other slots or 0 in one): those
/// are one bundle, and so is the next such piece through a two-ended node (a joint, a station), in the same slot, one
/// bundle per run as drawing makes them; a link that would put a piece in both slots is left out. `find_bundles`
/// gives it the old rule's pairs, `realsave` (T-3958) the pipeline's, which knows them. Needs the network derived.
pub fn lay_bundles(net: &mut Network, beside_links: &[(u32, u32, u8)]) {
    net.bundles_known = true;
    let edges = candidates(net);
    let mut beside: HashMap<u32, Vec<(u32, u8)>> = HashMap::new();
    for &(e, f, odd) in beside_links {
        beside.entry(e).or_default().push((f, odd));
        beside.entry(f).or_default().push((e, odd));
    }
    let mut sets = Parity::new(net.edge_count());
    let mut links: Vec<(u32, u32, u8)> = beside.iter().flat_map(|(&e, fs)| fs.iter().map(move |&(f, odd)| (e, f, odd))).collect();
    links.sort_unstable();
    for &e in &edges {
        if !beside.contains_key(&e) {
            continue;
        }
        for n in [net.edge_a[e as usize], net.edge_b[e as usize]] {
            let ends = net.node_ports[n as usize].ends();
            if let [c, d] = ends[..] {
                let f = if c >> 1 == e { d >> 1 } else { c >> 1 };
                if f > e && beside.contains_key(&f) {
                    links.push((e, f, 0));
                }
            }
        }
    }
    for (e, f, odd) in links {
        sets.join(e, f, odd);
    }
    let mut ids: HashMap<u32, u32> = HashMap::new();
    for &e in &edges {
        if beside.contains_key(&e) {
            let (root, slot) = sets.find(e);
            let id = *ids.entry(root).or_insert_with(|| net.new_bundle());
            net.set_bundle_of(e, Bundle { id, slot });
        }
    }
}

/// The pieces of track the rule looks at: live, not a save's old crossover diagonals.
fn candidates(net: &Network) -> Vec<u32> {
    (0..net.edge_count() as u32).filter(|&e| net.edge_ok(e) && !net.loaded_crossovers.contains(&e) && net.edge_len[e as usize] > 0.0).collect()
}

/// Each of `edges` with the one of them the rule finds beside its middle, if any, in `edges`' order.
pub(crate) fn twins(net: &Network, edges: &[u32]) -> Vec<(u32, u32)> {
    let mut out = vec![];
    if edges.len() < 2 {
        return out;
    }
    // A grid listing each geometry piece in the cell of every point half a cell apart along it, so whatever lies within
    // 0.75 of a cell of a point is listed within one cell of it; the cells are 100 m, several times the reach, so the
    // list stays short (a sorted list of (cell, piece, geometry piece), not a map of cells). The rule took the nearest
    // point of the whole piece of track; only its geometry pieces listed near the point can be within reach.
    let kmax = edges.iter().map(|&e| net.k_at(net.node_y[net.edge_a[e as usize] as usize]).max(net.k_at(net.node_y[net.edge_b[e as usize] as usize]))).fold(1.0, f64::max);
    let cell = GRID_M * kmax;
    let key = |x: f64, y: f64| ((x / cell).floor() as i64, (y / cell).floor() as i64);
    let mut grid: Vec<((i64, i64), u32, u32)> = vec![];
    for &e in edges {
        for (i, p) in net.edge_pieces(e).iter().enumerate() {
            let n = (p.plen / (cell / 2.0)).ceil().max(1.0) as usize;
            for t in 0..=n {
                let (x, y, _) = p.at_plane(p.plen * t as f64 / n as f64);
                grid.push((key(x, y), e, i as u32));
            }
        }
    }
    grid.sort_unstable();
    grid.dedup();
    let mut near: Vec<(u32, f64, f64)> = vec![];
    for &e in edges {
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), net.edge_len[e as usize] / 2.0);
        let k = net.k_at(y);
        let (cx, cy) = key(x, y);
        // per other piece of track, its nearest point among its geometry pieces listed here: (piece, distance, heading)
        near.clear();
        for gx in cx - 1..=cx + 1 {
            for gy in cy - 1..=cy + 1 {
                let from = grid.partition_point(|g| g.0 < (gx, gy));
                for &(_, f, i) in grid[from..].iter().take_while(|g| g.0 == (gx, gy)) {
                    if f == e {
                        continue;
                    }
                    let one = &net.edge_pieces(f)[i as usize..=i as usize];
                    let (sf, dist) = geom::project(one, x, y);
                    let thf = geom::pos_at(one, sf).2;
                    match near.iter_mut().find(|n| n.0 == f) {
                        Some(n) if n.1 <= dist => {}
                        Some(n) => (n.1, n.2) = (dist, thf),
                        None => near.push((f, dist, thf)),
                    }
                }
            }
        }
        // in id order, as the rule went through them
        near.sort_unstable_by_key(|n| n.0);
        let mut best: Option<(u32, f64)> = None;
        for &(f, dist, thf) in &near {
            if !(TWIN_MIN_M * k..=TWIN_MAX_M * k).contains(&dist) || (th - thf).sin().abs() > TWIN_SIN || best.is_some_and(|b| b.1 <= dist) {
                continue;
            }
            best = Some((f, dist));
        }
        if let Some((f, _)) = best {
            out.push((e, f));
        }
    }
    out
}

/// `twins` the way the rule itself went, every piece projected whole: for tests.
#[cfg(test)]
pub(crate) fn twins_by_scan(net: &Network) -> Vec<(u32, u32)> {
    let edges = candidates(net);
    let mut out = vec![];
    for &e in &edges {
        let (x, y, th) = geom::pos_at(net.edge_pieces(e), net.edge_len[e as usize] / 2.0);
        let k = net.k_at(y);
        let mut best: Option<(u32, f64)> = None;
        for &f in &edges {
            if f == e {
                continue;
            }
            let (sf, dist) = net.project(f, x, y);
            if !(TWIN_MIN_M * k..=TWIN_MAX_M * k).contains(&dist) || (th - geom::pos_at(net.edge_pieces(f), sf).2).sin().abs() > TWIN_SIN || best.is_some_and(|b| b.1 <= dist) {
                continue;
            }
            best = Some((f, dist));
        }
        if let Some((f, _)) = best {
            out.push((e, f));
        }
    }
    out
}

/// `twins` over the same pieces as `find_bundles`, for tests.
#[cfg(test)]
pub(crate) fn twins_by_grid(net: &Network) -> Vec<(u32, u32)> {
    twins(net, &candidates(net))
}

/// Union-find keeping each member's parity against its set's root (its slot).
struct Parity {
    up: Vec<u32>,
    odd: Vec<u8>,
}

impl Parity {
    fn new(n: usize) -> Parity {
        Parity { up: (0..n as u32).collect(), odd: vec![0; n] }
    }
    fn find(&mut self, e: u32) -> (u32, u8) {
        let mut path = vec![];
        let mut x = e;
        while self.up[x as usize] != x {
            path.push(x);
            x = self.up[x as usize];
        }
        // from the root down, each one's parity against the root, then hung on it
        for &p in path.iter().rev() {
            let up = self.up[p as usize];
            if up != x {
                self.odd[p as usize] ^= self.odd[up as usize];
            }
            self.up[p as usize] = x;
        }
        (x, self.odd[e as usize])
    }
    /// `e` and `f` in one set, `odd` 1 for other slots; false (and nothing joined) where they are one already the
    /// other way.
    fn join(&mut self, e: u32, f: u32, odd: u8) -> bool {
        let ((re, pe), (rf, pf)) = (self.find(e), self.find(f));
        if re == rf {
            return pe ^ pf == odd;
        }
        self.up[rf as usize] = re;
        self.odd[rf as usize] = pe ^ pf ^ odd;
        true
    }
}

/// T-3961 (07-saves step 6): how far the joined piece's compiled length may be off the two pieces', m. Under it a
/// merge moves no length by more than a millimetre; the converter's whole tolerance.
pub const MERGE_TOL_M: f64 = 1e-3;

/// T-3961: why an old station node cannot become an anchor (a station off the track, its two pieces joined into one),
/// the first reason met in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Unmerged {
    /// A port, BRT stop, no station at all, or one already an anchor.
    NotTrack,
    /// One piece ends there (a terminus) or three or more meet (a junction).
    EndOrJunction,
    /// Both pieces leave on one side, or one piece is both (a loop).
    Loop,
    /// A piece drawn through its points (T-079), whose PIs are not yet fitted.
    Drawn,
    /// The two pieces differ in what `unjoin_near` joins on: built or off, track count, kind, way, limit, ramp, a
    /// loose end.
    Unlike,
    /// The two pieces lie in different bundles (or slots of one): a quad's pairs, track drawn beside track.
    Bundle,
    /// Either piece, or a track of it, is still in the blueprint: an anchor lays platforms on built track only, and a
    /// blueprint piece's price is the player's quote, which the joined piece's ground read again (the terrain and roads
    /// land after the load) could move.
    Blueprint,
    /// A piece of two or more tracks runs ways of its own (T-4038): an anchor's platforms go on the tracks by the
    /// running side (`anchor_laid_on`), which need not be the tracks its trains take.
    Ways,
    /// The joint has to stay a corner (more than `JOINT_KINK_M` off the straight, or a level change).
    Kink,
    /// The joined piece's length is more than the tolerance off the two pieces'.
    Length,
    /// The joined piece's upkeep rate (its dearest structure, `cost::upkeep_km_along`) is not both pieces': a ramped
    /// piece meeting a flat one would bill the flat one's length at the ramp's dearer rate.
    Upkeep,
    /// The joined piece's price, its water, terrain and roads read again along it, is more than what the tolerance's
    /// length of it costs off the two pieces'.
    Price,
    /// The platform would reach a station or joint at the joined piece's ends, or an anchor on it.
    Reach,
    /// A passing loop on single track (two platforms beside one track), or a platform past the two of its axis
    /// (T-4517, saved at level 47 only), which a node holds by slot.
    Platforms,
    /// A line turns back there between its ends, or closes its loop there, or the player set it one way.
    Lines,
}

/// T-3961: the merge `station_merge` finds for station node `n`: its pieces `keep` (whose id and direction the joined
/// piece takes) and `gone`, the joined piece, and the platforms' middle on it, m.
#[derive(Clone, Debug)]
pub struct Merge {
    pub node: u32,
    pub keep: u32,
    pub gone: u32,
    /// `gone` runs against `keep`'s direction.
    pub flip: bool,
    /// `gone` comes before `keep` along the joined piece.
    pub before: bool,
    pub joined: EdgeData,
    /// The platforms' middle on the joined piece, to the millimetre as a save keeps it.
    pub mid: f64,
    /// The joined piece's heading there.
    pub th: f64,
}

/// T-3961: the station nodes a line turns back at, closes its loop at, or has a one-way stop at (`LineData::ones`):
/// these stay nodes (turning back at an anchor has its own tests, not a conversion's).
pub fn line_pins(net: &Network) -> HashSet<u32> {
    let mut pins = HashSet::new();
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) {
            continue;
        }
        let stops = net.line_stops(l);
        pins.extend(net.line_ones(l).iter().map(|x| x.0));
        if stops.len() > 1 && stops[0] == stops[stops.len() - 1] {
            pins.insert(stops[0]);
        }
        let back = net.line_back.get(l as usize).and_then(|b| b.as_ref());
        for path in std::iter::once(net.line_path(l)).chain(back.map(|b| b.path.as_slice())) {
            for r in net.path_reversals(path) {
                pins.insert(net.path_nodes(path[r]).0);
                if r > 0 {
                    pins.insert(net.path_nodes(path[r - 1]).1);
                }
            }
        }
    }
    pins
}

/// T-3961: whether station node `n`'s two pieces join into one piece (`unjoin_near`'s rule for which pieces join and
/// how the joint is dropped, as it stood for stations placed on a joint), kept only where the compiled length is the
/// two pieces' to `tol` m, its platforms then on that piece as an anchor. Reads the network as derived. `pins` is
/// `line_pins`.
pub fn station_merge_within(net: &Network, n: u32, tol: f64, pins: &HashSet<u32>) -> Result<Merge, Unmerged> {
    use super::upgrades::PASSING;
    let i = n as usize;
    if !net.node_ok(n) || net.platform_len(n) == 0 || net.trackless(n) || net.anchor_of(n).is_some() || net.by_track(n) {
        return Err(Unmerged::NotTrack);
    }
    let p = net.node_ports[i];
    if p.n != 2 {
        return Err(Unmerged::EndOrJunction);
    }
    let (c0, c1) = (p.end[0], p.end[1]);
    let (keep, end, gone, which) = if c0 >> 1 <= c1 >> 1 { (c0 >> 1, c0 & 1, c1 >> 1, c1 & 1) } else { (c1 >> 1, c1 & 1, c0 >> 1, c0 & 1) };
    if keep == gone || p.side[0] == p.side[1] {
        return Err(Unmerged::Loop);
    }
    let (Some(d), Some(od)) = (net.edge_data(keep), net.edge_data(gone)) else { return Err(Unmerged::NotTrack) };
    if !d.thru.is_empty() || !od.thru.is_empty() {
        return Err(Unmerged::Drawn);
    }
    // `unjoin_near`'s rule, `gone` joined at `keep`'s end `end`
    let flip = end == which;
    let (way, own) = (od.tracks.single_way(), d.tracks.single_way());
    let sense = if flip && matches!(way, 1 | 2) { 3 - way } else { way };
    let loose = d.tracks.apart_at(end as usize) || od.tracks.apart_at(which as usize);
    let along = if flip { od.tracks.reversed() } else { od.tracks.clone() };
    let ways = |t: &Tracks| t.ways(net.right_hand);
    // (T-4775: and the ways set by the player slot by slot)
    let set = |t: &Tracks| t.recs().iter().map(|r| r.set).collect::<Vec<_>>();
    let unlike = od.tracks.n() > 1 && (ways(&along) != ways(&d.tracks) || set(&along) != set(&d.tracks));
    let planned = |t: &Tracks| t.recs().iter().any(|r| r.planned);
    if od.bundle != d.bundle {
        return Err(Unmerged::Bundle);
    }
    if !d.built || !od.built || planned(&d.tracks) || planned(&od.tracks) {
        return Err(Unmerged::Blueprint);
    }
    if d.tracks.own_ways() || od.tracks.own_ways() {
        return Err(Unmerged::Ways);
    }
    if od.built != d.built || od.off != d.off || od.tracks.n() != d.tracks.n() || od.kind != d.kind || sense != own || od.limit != d.limit || od.ramp != d.ramp || loose || unlike || od.sep != d.sep {
        return Err(Unmerged::Unlike);
    }
    let oriented = |e: u32, rev: bool| {
        let mut v = net.edge_vertices(e);
        let mut r = net.fit(&v).radius;
        if rev {
            v.reverse();
            r.reverse();
        }
        (v, r)
    };
    let before = end == 0;
    let mine = oriented(keep, false);
    let theirs = oriented(gone, flip);
    let parts = if before { [theirs, mine] } else { [mine, theirs] };
    let (v0, v1) = (&parts[0].0, &parts[1].0);
    let (prev, joint, next) = (v0[v0.len() - 2], v1[0], v1[1]);
    if !(prev.level == joint.level && joint.level == next.level) || !geom::near_straight(prev, joint, next) {
        return Err(Unmerged::Kink);
    }
    let mut verts: Vec<(geom::Pi, f64)> = parts[0].0.iter().copied().zip(parts[0].1.iter().copied()).take(v0.len() - 1).collect();
    verts.extend(parts[1].0.iter().copied().zip(parts[1].1.iter().copied()).skip(1));
    let mut pis: Vec<geom::Pi> = verts.iter().map(|v| v.0).collect();
    let f = net.fit(&pis);
    for j in 1..pis.len() - 1 {
        let want = verts[j].1;
        if want > 0.0 && (f.radius[j] - want).abs() > 0.01 {
            pis[j].radius = super::params::quant(want);
        }
    }
    let (lk, lg) = (net.edge_len[keep as usize], net.edge_len[gone as usize]);
    let fit = net.fit_edge(keep, &pis);
    if (fit.len - (lk + lg)).abs() > tol {
        return Err(Unmerged::Length);
    }
    // a merge changes no money: the day's upkeep (a piece's whole length at its dearest structure) and the price
    let rate = super::cost::upkeep_km_along(&fit.vert);
    if rate != super::cost::upkeep_km_along(net.edge_vert(keep)) || rate != super::cost::upkeep_km_along(net.edge_vert(gone)) {
        return Err(Unmerged::Upkeep);
    }
    let was = net.edge_cost[keep as usize] + net.edge_cost[gone as usize];
    if (net.price_of_fit(keep, &fit) - was).abs() > was / (lk + lg).max(1.0) * tol + 1e-9 {
        return Err(Unmerged::Price);
    }
    let mid = ((if before { lg } else { lk }) * 1000.0).round() / 1000.0;
    // the platform needs its half length clear of the stations at the joined piece's ends and of anchors on it
    let half = net.platform_len(n) as f64 / 2.0;
    let (a, b) = if before { (net.end_node(gone, 1 - which), net.end_node(keep, 1)) } else { (net.end_node(keep, 0), net.end_node(gone, 1 - which)) };
    for (other, room) in [(a, mid - half), (b, fit.len - mid - half)] {
        let reach = if net.platform_len(other) > 0 { net.platform_reach(other) } else { 0.0 };
        if room < reach + 1.0 {
            return Err(Unmerged::Reach);
        }
    }
    let order = if before { [(gone, flip, 0.0, lg), (keep, false, lg, lk)] } else { [(keep, false, 0.0, lk), (gone, flip, lk, lg)] };
    for (q, flipped, off, len) in order {
        for m in net.anchors_on(q) {
            let Some((_, at)) = net.anchor_of(m) else { continue };
            let there = off + if flipped { len - at } else { at };
            if (there - mid).abs() < half + net.platform_reach(m) + 1.0 {
                return Err(Unmerged::Reach);
            }
        }
    }
    let extra = net.node_platforms(n).any(|x| x.1.way == super::net::PlatformWay::Extra);
    if extra || d.tracks.n() == 1 && (net.station_upgrades(n) & PASSING != 0 || net.node_platforms(n).count() > 1) {
        return Err(Unmerged::Platforms);
    }
    if pins.contains(&n) {
        return Err(Unmerged::Lines);
    }
    let mut joined = d.clone();
    let far = if before { 0 } else { 1 };
    let ends: Vec<_> = along.recs().iter().map(|r| (r.join[far], r.end[far])).collect();
    for (t, o) in joined.tracks.recs_mut().iter_mut().zip(ends) {
        (t.join[far], t.end[far]) = o;
    }
    if before {
        joined.a = net.end_node(gone, 1 - which);
    } else {
        joined.b = net.end_node(gone, 1 - which);
    }
    joined.pis = pis[1..pis.len() - 1].to_vec();
    joined.day = super::net::earliest_day(d.day, od.day);
    let th = geom::pos_at(&fit.pieces, mid).2;
    Ok(Merge { node: n, keep, gone, flip, before, joined, mid, th })
}

/// T-3961: the records that make `m` (`station_merge_within`) real, in the order an edit's batch holds them: the
/// pieces joined (`gone` removed, `keep` the joined piece), the anchors already on them carried along as
/// `unjoin_near` carries them, the station on the joined piece at `mid` (its node and id kept, so every record keyed
/// by the node stays), and every line over the pieces written in parts, the part after the station a cut later
/// (`derived::cut_path`'s numbering). A line's kept return follows its path. Lines are read from their records, so the
/// ops of merges on other pieces may be applied before it, each in turn.
pub fn merge_ops(net: &Network, m: &Merge) -> Vec<Op> {
    let (keep, gone, n) = (m.keep, m.gone, m.node);
    let (lk, lg) = (net.edge_len[keep as usize], net.edge_len[gone as usize]);
    // the two pieces in the joined piece's order: (piece, runs against it, chainage of its start, its tracks, its cuts)
    let piece = |q: u32, flip: bool, off: f64| (q, flip, off, net.edge_recs[q as usize].clone(), net.anchors_on(q).count() as u32);
    let order = if m.before { [piece(gone, m.flip, 0.0), piece(keep, false, lg)] } else { [piece(keep, false, 0.0), piece(gone, m.flip, lk)] };
    let joined_key = |from: &Tracks, key: u8, flip: bool| m.joined.tracks.joined_key(from, key, flip);
    let mut ops = vec![Op::Edge { id: gone, data: None }, Op::Edge { id: keep, data: Some(m.joined.clone()) }];
    // anchors on the pieces go along with them, at the same place, their tracks renamed
    let mut renamed: Vec<(u32, bool, &Tracks)> = vec![];
    for (q, flip, off, recs, _) in &order {
        let len = net.edge_len[*q as usize];
        for a in net.anchors_on(*q) {
            let Some(was) = net.station_data(a) else { continue };
            let mut sd = was.clone();
            sd.at.slots_moved(|k| joined_key(recs, k, *flip));
            for at in sd.at.all_mut() {
                if let super::net::PlatformAt::On { piece, mid, .. } = at {
                    (*piece, *mid) = (keep, off + if *flip { len - *mid } else { *mid });
                }
            }
            renamed.push((a, *flip, recs));
            if sd != was {
                ops.push(Op::Station { node: a, data: Some(sd) });
            }
        }
    }
    if let Some(mut sd) = net.station_data(n) {
        sd.at.axis = net.anchor_laid_on(&m.joined.tracks, m.th, keep, m.mid, sd.one, false);
        ops.push(Op::Station { node: n, data: Some(sd) });
    }
    // the part of the joined piece an old entry's part is: along its own piece's direction, then the joined one's;
    // the second piece's parts follow the first's and the station's cut
    let bases = [0, order[0].4 + 1];
    let remap = |path: &[PathEntry]| -> Vec<PathEntry> {
        path.iter()
            .map(|&p| {
                let pe = path_edge(p);
                let Some(k) = order.iter().position(|o| o.0 == pe) else { return p };
                let (_, flip, _, ref recs, cuts) = order[k];
                let j = path_part(p);
                let part = bases[k] + if flip { cuts.saturating_sub(j) } else { j };
                entry_part(keep, joined_key(recs, path_key(p), flip), part, if path_dir(p) == flip as u32 { 0 } else { 1 })
            })
            .collect()
    };
    let over = |path: &[PathEntry]| path.iter().any(|&p| path_edge(p) == keep || path_edge(p) == gone);
    for l in 0..net.line_count() as u32 {
        if !net.line_ok(l) {
            continue;
        }
        let back = net.line_back.get(l as usize).cloned().flatten();
        let own = over(net.line_path(l));
        let back_over = back.as_ref().is_some_and(|b| over(&b.path));
        if !own && !back_over {
            continue;
        }
        if own {
            if let Some(mut d) = net.line_data(l) {
                d.path = remap(&d.path);
                ops.push(Op::Line { id: l, data: Some(d) });
            }
        }
        // a line set again drops its kept return: put back, with its path in parts where it ran over the pieces
        if let Some(b) = back {
            ops.push(Op::Back { id: l, back: Some(RoutedBack { stops: b.stops.clone(), path: remap(&b.path) }) });
        }
    }
    // T-4771: and the line picks at those anchors, as `unjoin_near` renames them
    super::world::plats_renamed(net, &mut ops, |a, side, k| match renamed.iter().find(|x| x.0 == a) {
        Some(&(_, flip, recs)) => (side ^ flip as u8, joined_key(recs, k, flip)),
        None => (side, k),
    });
    super::world::ones_flipped(net, &mut ops, |a| renamed.iter().any(|x| x.0 == a && x.1));
    ops
}

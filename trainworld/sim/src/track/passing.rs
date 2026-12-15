//! T-3972 (notes/T-4758.md "Passing tracks as real track"; T-3444 design 01-model's table, 05-sim 4): passing tracks
//! are real track. The station panel's button (and the line panel's, T-2232) lays, at a station on two tracks or more,
//! one more track each way outside the outermost track running that way, laid that way, with a platform: the station's
//! piece, and each its platforms run on onto across a joint, is cut past its platforms (room for the turnback and any platform spread)
//! and the part between takes the tracks, which meet the tracks beyond at both cuts by `Auto`'s rule (every track across
//! whose way fits). A double becomes A A B B, the new platforms beside the old ones (an island each side where the old
//! face out); 4 tracks become 6 (T-4796). Nothing is marked: overtakes read the tracks (`Network::passes_beside`). On
//! constructed track the new tracks wait in the blueprint for Construct (Add a track's T-4085), priced as track. Old
//! saves' passing tracks (the `PASSING` bit) are laid so on load, free, and the bit goes (`TrackWorld::lay_old_passing`).

use super::compile::{WAY_AB, WAY_BA};
use super::loops::{run_out, snap_window, LoopPlan};
use super::net::{EdgeData, Issue, Network, PlatformAt, StationData, Where, FACE_LEFT, FACE_RIGHT};
use super::params::{TrackKind, SPREAD_CLEAR_M};
use super::tracks::{Join, TrackRec, Tracks, MAX_TRACKS};
use super::upgrades;
use super::world::{Op, TrackWorld};

fn spread_reach(spread: &[super::net::Push]) -> f64 {
    spread.iter().map(|p| p.l[0].max(p.l[1])).fold(0.0, f64::max)
}

fn passing_run(net: &Network, e: u32) -> f64 {
    let tracks = &net.edge_recs[e as usize];
    let here = tracks.n() + passing_sides(tracks, net.right_hand).len() as u8;
    run_out(net, e, net.edge_kind[e as usize], here, tracks.n())
}

/// Whole-metre wanted parting length when station `n`'s passing track sits 10 m out beside a faced outward platform
/// edge; 0 when the new track keeps the piece's own spacing (so 4 m and unfaced stations keep master's `run_out`
/// exactly).
fn passing_parting(net: &Network, n: u32, e: u32) -> f64 {
    let Some(d) = net.edge_data(e) else { return 0.0 };
    let (tracks, keys, _, strip) = passing_tracks(net, Some(n), e, &d, d.built);
    if !strip[0] && !strip[1] {
        return 0.0;
    }
    let old_n = d.tracks.n() as usize;
    let jump = keys
        .iter()
        .map(|&(_, slot)| (tracks.slot_off_m(slot) - d.tracks.slot_off_m(if slot == 0 { 0 } else { old_n - 1 })).abs())
        .fold(0.0_f64, f64::max);
    if jump > 0.0 { super::lateral::ramp_lens([jump, 0.0], f64::INFINITY, |_| false)[0].ceil() } else { 0.0 }
}

/// Where station `n`'s passing tracks go: the pieces cut and the stretch of each they take (from end a, m).
/// `l` is the reach of the spread past an anchor's platforms.
fn passing_windows(net: &Network, n: u32, l: f64) -> Result<Vec<(u32, (f64, f64))>, Issue> {
    let mut windows = station_passing_windows(net, n, l)?;
    // Widening right up to a fan can make the pieces equal in width, invalidating the
    // placed fork. Merge the passing rails on the approach while the fan still has its throat.
    for (e, (a, b)) in &mut windows {
        let len = net.edge_len[*e as usize];
        for w in 0..2 {
            if (w == 0 && *a > 0.0) || (w == 1 && *b < len) {
                continue;
            }
            let fan = (0..net.edge_tracks[*e as usize] as usize).any(|slot| {
                let links = net.linked_ends(*e << 1 | w, slot);
                links.windows(2).any(|p| p[0].0 == p[1].0)
            });
            if !fan || *b - *a <= 2.0 * super::loops::CUT_ROOM_M {
                continue;
            }
            let s = if w == 0 { super::loops::CUT_ROOM_M } else { len - super::loops::CUT_ROOM_M };
            if net.split_plan(*e, s).is_ok() {
                if w == 0 { *a = s; } else { *b = s; }
            }
        }
    }
    Ok(windows)
}

fn station_passing_windows(net: &Network, n: u32, l: f64) -> Result<Vec<(u32, (f64, f64))>, Issue> {
    let here = Issue::PassingHere { node: n };
    let d = net.station_data(n).ok_or(Issue::NoSuchNode { node: n })?;
    if d.one != 0 {
        return Err(Issue::OneTrackHere { node: n });
    }
    // (a port or a BRT stop has no track of its own; a station joined across pieces has its tracks on several;
    // a passing loop's station takes a middle track instead (T-4796), not built yet — both on a piece and at a joint;
    // a station with planned or built passing tracks does not take another pair)
    if net.platform_len(n) == 0 || d.berth.is_some() || d.road.is_some() || net.station_of(n).is_some_and(|s| net.station_nodes(s).len() > 1) || super::loops::on_loop(net, n, false) || net.station_passing_state(n) > 0 {
        return Err(here);
    }
    // another station's platforms inside the cut, on its piece or run on onto it, would stand on the passing tracks too
    let crowded = |e: u32, a: f64, b: f64, clear: f64| {
        let len = net.edge_len[e as usize];
        let hit_anchor = net.anchors_near(&[e]).into_iter().filter(|&m| m != n).any(|m| {
            net.anchor_stretch(m, net.platform_len(m) as f64 / 2.0 + clear, &|_| true).into_iter().any(|(p, (pa, pb))| p == e && pb > a && pa < b)
        });
        let hit_end = (0..2u32).any(|w| {
            let m = net.end_node(e, w);
            if m == n || net.platform_len(m) == 0 {
                return false;
            }
            let r = net.platform_reach(m);
            let (ea, eb) = if w == 0 { (0.0, r) } else { (len - r, len) };
            eb > a && ea < b
        });
        hit_anchor || hit_end
    };
    match net.anchor_of(n) {
        Some((e, _)) => {
            if !fits(net, e) {
                return Err(here);
            }
            // along the platform across each joint passing tracks run on over, as on one piece (T-5410); where one
            // can't, they end there as they would at the piece's end. A 10 m parting is wanted, never required: where
            // it doesn't fit (with 1 m clearance to neighbor platforms), take the longest whole-metre room down to
            // `base` (judged with 0 extra clearance, exact master rule) so nothing master accepts is refused.
            let spread = if l > 0.0 { l + SPREAD_CLEAR_M + 1.0 } else { 0.0 };
            let half = net.platform_len(n) as f64 / 2.0;
            let base = passing_run(net, e).max(spread);
            let want = base.max(passing_parting(net, n, e));
            let try_run = |r: f64, clear: f64| -> Option<Vec<(u32, (f64, f64))>> {
                let wins: Vec<(u32, (f64, f64))> = net.anchor_stretch(n, half + r, &|j| passing_joint(net, j)).into_iter().map(|(e, w)| (e, snap_window(net.edge_len[e as usize], w))).collect();
                (!wins.iter().any(|&(e, (a, b))| !fits(net, e) || crowded(e, a, b, clear))).then_some(wins)
            };
            if want > base {
                if let Some(wins) = try_run(want, 1.0) {
                    return Ok(wins);
                }
                let base_wins = try_run(base, 0.0).ok_or(here)?;
                let (mut lo, mut hi) = (base.ceil() as u32, (want.ceil() as u32).saturating_sub(1));
                let mut best = base_wins;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    if let Some(w) = try_run(f64::from(mid), 1.0) {
                        best = w;
                        lo = mid + 1;
                    } else if mid == 0 {
                        break;
                    } else {
                        hi = mid - 1;
                    }
                }
                return Ok(best);
            }
            try_run(base, 0.0).ok_or(here)
        }
        None => {
            if !passing_joint(net, n) {
                return Err(here);
            }
            let wants = |m: u32| m == n;
            let wins: Vec<(u32, (f64, f64))> = net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).map(|e| (e, super::loops::station_windows(net, e, passing_run(net, e), &wants)[0])).collect();
            if wins.iter().any(|&(e, (a, b))| crowded(e, a, b, 0.0)) || net.axis_platform_slots(n).iter().any(|s| s.is_none()) {
                return Err(here);
            }
            Ok(wins)
        }
    }
}

/// Piece `e` takes passing tracks: two tracks or more, room for two more, not a busway or street track.
fn fits(net: &Network, e: u32) -> bool {
    let k = net.edge_kind[e as usize];
    net.edge_ok(e) && net.edge_recs[e as usize].n() >= 2 && (net.edge_recs[e as usize].n() as usize) + 2 <= MAX_TRACKS && !k.is_busway() && k != TrackKind::StreetTram
}

/// T-3972, T-5722: passing tracks run on across node `j` (a joint station's node, or a joint an anchor's platform runs
/// on over): a plain joint of two pieces, each taking passing tracks, as many tracks on both, whose new tracks go on
/// the same physical sides of the node's axis, so every platform slot and line pick maps identically across it. (A
/// junction, a track-count change or a crossover's end is none.)
fn passing_joint(net: &Network, j: u32) -> bool {
    let p = &net.node_ports[j as usize];
    let layout = |k: usize| -> Option<(usize, usize, usize, Vec<u8>)> {
        let e = p.end[k] >> 1;
        let d = net.edge_data(e).filter(|_| fits(net, e))?;
        let old = d.tracks.n() as usize;
        let (tracks, keys, left, _) = passing_tracks(net, None, e, &d, d.built);
        let count = tracks.n() as usize;
        let as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0);
        let axis_left = if as_is { left as usize } else { count - old - left as usize };
        let mut new_axis: Vec<u8> = keys.iter().map(|&(_, s)| if as_is { s } else { count - 1 - s } as u8).collect();
        new_axis.sort_unstable();
        Some((old, count, axis_left, new_axis))
    };
    p.n == 2 && p.side[0] != p.side[1] && p.end[0] >> 1 != p.end[1] >> 1 && matches!((layout(0), layout(1)), (Some(a), Some(b)) if a == b)
}

/// For each way run on a piece whose tracks run `ways` (per slot, from its left looking a to b), whether its passing
/// track goes on the left: the edge nearer the way's outermost track, a tie to the way's running side; with both ways, a
/// to b picks and b to a takes the other side.
fn passing_sides(tracks: &Tracks, right_hand: bool) -> Vec<(u8, bool)> {
    let ways = tracks.run_ways(right_hand);
    let n = ways.len();
    let pick = |w: u8| {
        let on: Vec<usize> = (0..n).filter(|&s| ways[s] & w != 0).collect();
        let (first, last) = (*on.first()?, *on.last()?);
        let (l, r) = (first, n - 1 - last);
        // a to b keeps right where trains keep right
        Some(if l != r { l < r } else { (w == WAY_AB) != right_hand })
    };
    match (pick(WAY_AB), pick(WAY_BA)) {
        (Some(ab), Some(_)) => vec![(WAY_AB, ab), (WAY_BA, !ab)],
        (Some(ab), None) => vec![(WAY_AB, ab)],
        (None, Some(ba)) => vec![(WAY_BA, ba)],
        (None, None) => vec![],
    }
}

/// Piece `e`'s tracks with its passing tracks (`passing_sides`, by the ways its tracks run), each track's way as laid kept, the
/// new ones laid their way, partners of each other, meeting the ends across by `Auto`'s rule, `planned` on constructed
/// track. Also the new tracks' keys and whether one went on the left (the old slots then one on).
fn passing_tracks(net: &Network, node: Option<u32>, e: u32, d: &EdgeData, planned: bool) -> (Tracks, Vec<(u8, usize)>, bool, [bool; 2]) {
    let rh = net.right_hand;
    let mut all = d.tracks.ways(rh);
    let mut recs: Vec<TrackRec> = d.tracks.recs().to_vec();
    let mut keys: Vec<u8> = vec![];
    let mut left = false;
    for (w, on_left) in passing_sides(&d.tracks, rh) {
        let key = (0..MAX_TRACKS as u8).find(|k| d.tracks.slot_of(*k).is_none() && !keys.contains(k)).unwrap_or(0);
        keys.push(key);
        let rec = TrackRec { key, way: w, partner: None, join: [Join::Auto; 2], end: [0; 2], planned, held: false, set: false, opened: 0, off: None };
        if on_left {
            recs.insert(0, rec);
            all.insert(0, w);
            left = true;
        } else {
            recs.push(rec);
            all.push(w);
        }
    }
    for (r, &w) in recs.iter_mut().zip(&all) {
        r.way = w;
    }
    if let [a, b] = keys[..] {
        for r in recs.iter_mut() {
            r.partner = if r.key == a { Some(b) } else if r.key == b { Some(a) } else { r.partner };
        }
    }
    let slots = keys.iter().map(|&k| (k, recs.iter().position(|r| r.key == k).unwrap_or(0))).collect();
    let (tracks, strip) = net.beside_faced(e, &d.tracks, d.tracks.laid_beside(recs), node);
    (tracks, slots, left, strip)
}

impl Network {
    /// T-3972: read-only quote of what laying passing tracks at station `n` adds to the blueprint, US$M; NaN where
    /// refused. Priced directly from each cut window's share delta (`track_cost_span`) without sketching or mutating
    /// the world, so station/line panels stay fast on every edit.
    pub fn passing_quote(&self, n: u32) -> f64 {
        let l = if self.anchor_of(n).is_some() && self.station_faced(n) {
            let Ok(spread) = self.station_spread(n) else { return f64::NAN };
            spread_reach(&spread)
        } else {
            0.0
        };
        let Ok(wins) = passing_windows(self, n, l) else { return f64::NAN };
        let mut total = 0.0;
        let mut widened: Vec<(u32, Tracks)> = Vec::with_capacity(wins.len());
        for (e, (a, b)) in wins {
            let Some(d) = self.edge_data(e) else { return f64::NAN };
            let (tracks, _, _, _) = passing_tracks(self, Some(n), e, &d, d.built);
            let delta = (super::cost::tracks_share(tracks.n()) - self.edge_share(e)).max(0.0);
            let i = e as usize;
            total += super::cost::track_cost_span(self.edge_len[i], self.edge_vert(e), self.edge_water(e), self.edge_terrain(e), a, b, delta, self.edge_kind[i]);
            widened.push((e, tracks));
        }
        // T-6554: new passing tracks copy their neighbour's stored pushes, so include the push price delta.
        for st in self.stations.iter().flatten() {
            if !st.spread.iter().any(|p| widened.iter().any(|&(e, _)| p.piece == e)) {
                continue;
            }
            let mut after = st.spread.clone();
            for (e, tracks) in &widened {
                after = Network::pushes_for_tracks(&after, *e, Some(&self.edge_recs[*e as usize]), tracks);
            }
            total += (self.pushes_price(&after).0 - self.pushes_price(&st.spread).0).max(0.0);
        }
        total
    }
}

impl TrackWorld {
    /// T-3972: the edit laying station `n`'s passing tracks (module doc): the cuts, each cut part's tracks, the station's
    /// platforms on the new tracks, and a node station's platforms and the line picks naming them by slot moved with
    /// their tracks; `free` lays the new tracks as built as their piece (an old save's). Also the node and edge ids
    /// the cuts take, which the caller gives back where the edit is not made.
    pub(crate) fn passing_ops(&mut self, n: u32, free: bool) -> Result<(Vec<Op>, (Vec<u32>, Vec<u32>)), Issue> {
        let l = self.spread_room(n)?;
        let wins = passing_windows(&self.net, n, l)?;
        let (mut splits, mut parts, mut fresh) = (vec![], vec![], (vec![], vec![]));
        for (e, w) in wins {
            let (s, q, f) = self.loop_splits(&LoopPlan::new(e, vec![w]));
            splits.extend(s);
            fresh.0.extend(f.0);
            fresh.1.extend(f.1);
            // (no cut: the whole piece)
            parts.extend(if q.is_empty() { vec![e] } else { q });
        }
        let give_back = |w: &mut TrackWorld, fresh: &(Vec<u32>, Vec<u32>)| {
            fresh.0.iter().for_each(|&x| w.net.release_node(x));
            fresh.1.iter().for_each(|&x| w.net.release_edge(x));
        };
        let inv = match splits.is_empty() {
            true => None,
            false => match self.apply_and_derive(Op::Batch(splits.clone())) {
                Ok((inv, _, _)) => Some(inv),
                Err(v) => {
                    give_back(self, &fresh);
                    return Err(v.into_iter().next().unwrap_or(Issue::PassingHere { node: n }));
                }
            },
        };
        let built_planned = !free && parts.iter().any(|&e| self.net.edge_built[e as usize]);
        let more = match self.passing_parts(n, &parts, free) {
            Ok(mut more) => {
                if !built_planned {
                    more.push(Op::Outer { stations: vec![n], through: false });
                }
                Ok(more)
            }
            Err(i) => Err(i),
        };
        if let Some(inv) = inv {
            let _ = self.apply_and_derive(inv);
        }
        match more {
            Ok(more) => {
                splits.extend(more);
                Ok((splits, fresh))
            }
            Err(i) => {
                give_back(self, &fresh);
                Err(i)
            }
        }
    }

    /// Stored spread reach past station `n`'s platforms (T-6554: passing tracks inherit the stored curve rather than
    /// recomputing it); 0 where its platforms take no room or it stands on a node.
    fn spread_room(&self, n: u32) -> Result<f64, Issue> {
        if self.net.anchor_of(n).is_none() || !self.net.station_faced(n) {
            return Ok(0.0);
        }
        Ok(spread_reach(&self.net.station_spread(n)?))
    }

    /// `passing_ops` after the cuts: `parts` (the stretches cut out around station `n`) with their passing tracks and the
    /// station's platforms on them.
    fn passing_parts(&self, n: u32, parts: &[u32], free: bool) -> Result<Vec<Op>, Issue> {
        let net = &self.net;
        let here = Issue::PassingHere { node: n };
        let sd = net.station_data(n).ok_or(here.clone())?;
        let mut ops = vec![];
        let mut built_parts: Vec<(u32, EdgeData, Vec<(u8, usize)>, [bool; 2])> = Vec::with_capacity(parts.len());
        for &e in parts {
            let d = net.edge_data(e).ok_or(here.clone())?;
            let (tracks, keys, _, strip) = passing_tracks(net, Some(n), e, &d, d.built && !free);
            built_parts.push((e, EdgeData { tracks, ..d }, keys, strip));
        }
        // Decide 4 or 10 m once from the station and carry it to every part in the passing stretch.
        if built_parts.len() > 1 && built_parts.iter().any(|x| x.3[0] || x.3[1]) {
            let mut refs: Vec<(u32, &mut EdgeData, [bool; 2])> = built_parts.iter_mut().map(|x| (x.0, &mut x.1, x.3)).collect();
            net.carry_platform_strip_all(&mut refs);
        }
        // Passing tracks end loose at a branch. With one piece across, preserve the running tracks:
        // - existing joint with stored joins: pair each new passing track with the track across that its adjacent
        //   placed track joins;
        // - fresh cut (ids 0 on both sides): pair original tracks by track key (never shifting the line on one-way
        //   double track) and pair each new passing track with its adjacent placed track's partner on the outer piece.
        let mut next_end = net.next_end;
        let mut node_conns: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = std::collections::BTreeMap::new();
        let mut outer_edits: std::collections::BTreeMap<u32, EdgeData> = std::collections::BTreeMap::new();
        // Legacy passing stations are laid in a single batch. Auto must see the final widths
        // on both sides before the load stores their joins.
        for (e, d, keys, _) in built_parts.iter_mut().filter(|_| !(free && net.conns_old)) {
            let m = d.tracks.n() as usize;
            let new_slots: Vec<usize> = keys.iter().map(|&(_, s)| s).collect();
            for w in 0..2usize {
                let node = if w == 0 { d.a } else { d.b };
                if !net.node_ok(node) || net.node_ports[node as usize].n < 2 {
                    continue;
                }
                let p = &net.node_ports[node as usize];
                let Some(mine) = p.find(*e, w as u32) else { continue };
                let opp_outside: Vec<usize> = (0..p.n as usize)
                    .filter(|&j| p.side[j] != p.side[mine] && (p.end[j] >> 1) != *e && !parts.contains(&(p.end[j] >> 1)))
                    .collect();
                let &[opposite] = opp_outside.as_slice() else { continue };
                let ends = net.node_ends(node);
                let across = ends.iter().filter(|x| x.at.port as usize == opposite && x.at.id != 0);
                let cur_conns = net.conns_at(node);
                if across.clone().next().is_some() {
                    for &(_, slot) in keys.iter() {
                        let beside_slot = if slot == 0 { 1 } else if slot + 1 == m { m - 2 } else { continue };
                        let beside_id = d.tracks.recs()[beside_slot].end[w];
                        if beside_id == 0 {
                            continue;
                        }
                        // The neighbour can fan out. A passing rail meets only the outermost partner on
                        // its side, since the fan's rails can carry different platform pushes.
                        let partners = across.clone().filter(|x| {
                            let id = x.at.id;
                            cur_conns.contains(&(beside_id.min(id), beside_id.max(id)))
                        });
                        let reversed = w == (p.end[opposite] & 1) as usize;
                        let target = if (slot == 0) != reversed { partners.min_by_key(|x| x.slot) } else { partners.max_by_key(|x| x.slot) };
                        let Some(tid) = target.map(|x| x.at.id) else { continue };
                        let new_id = next_end;
                        next_end += 1;
                        d.tracks.recs_mut()[slot].end[w] = new_id;
                        let entry = node_conns.entry(node).or_insert_with(|| cur_conns.to_vec());
                        entry.push((new_id.min(tid), new_id.max(tid)));
                    }
                } else {
                    let (oe, ow) = (p.end[opposite] >> 1, (p.end[opposite] & 1) as usize);
                    if !net.edge_ok(oe) {
                        continue;
                    }
                    let od = match outer_edits.entry(oe) {
                        std::collections::btree_map::Entry::Occupied(o) => o.into_mut(),
                        std::collections::btree_map::Entry::Vacant(v) => {
                            let Some(ed) = net.edge_data(oe) else { continue };
                            v.insert(ed)
                        }
                    };
                    if !od.tracks.recs().iter().all(|r| r.end[ow] == 0) || !d.tracks.recs().iter().all(|r| r.end[w] == 0) {
                        continue;
                    }
                    // Verify every original track key on `e` exists on `oe` (fresh split halves share keys).
                    let orig_match = (0..m)
                        .filter(|s| !new_slots.contains(s))
                        .all(|s| od.tracks.slot_of(d.tracks.recs()[s].key).is_some());
                    if !orig_match {
                        continue;
                    }
                    let mut opp_key_id: Vec<(u8, u32)> = Vec::with_capacity(od.tracks.n() as usize);
                    for r in od.tracks.recs_mut() {
                        r.end[ow] = next_end;
                        opp_key_id.push((r.key, next_end));
                        next_end += 1;
                    }
                    for r in d.tracks.recs_mut() {
                        r.end[w] = next_end;
                        next_end += 1;
                    }
                    let entry = node_conns.entry(node).or_insert_with(|| cur_conns.to_vec());
                    for s in 0..m {
                        let my_id = d.tracks.recs()[s].end[w];
                        let match_key = if new_slots.contains(&s) {
                            let beside = if s == 0 { 1 } else if s + 1 == m { m - 2 } else { continue };
                            d.tracks.recs()[beside].key
                        } else {
                            d.tracks.recs()[s].key
                        };
                        if let Some(&(_, oid)) = opp_key_id.iter().find(|&&(k, _)| k == match_key) {
                            entry.push((my_id.min(oid), my_id.max(oid)));
                        }
                    }
                }
            }
        }
        let mut laid: Vec<(u32, Vec<(u8, usize)>)> = Vec::with_capacity(built_parts.len());
        for (e, d, keys, _) in built_parts {
            laid.push((e, keys));
            ops.push(Op::Edge { id: e, data: Some(d) });
        }
        for (oe, od) in outer_edits {
            ops.push(Op::Edge { id: oe, data: Some(od) });
        }
        for (node, mut conns) in node_conns {
            conns.sort_unstable();
            conns.dedup();
            ops.push(Op::Conns { node, conns });
        }
        let laid_tracks: Vec<(u32, u8)> = laid
            .iter()
            .flat_map(|(e, ks)| ks.iter().flat_map(move |&(k, _)| [(e << 1, k), (e << 1 | 1, k)]))
            .collect();
        ops.push(Op::Laid(crate::track::ends::LaidEnds { tracks: laid_tracks, ..Default::default() }));
        let mut at = sd.at.clone();
        let Some((e, w)) = net.home_of(n) else { return Err(here) };
        let Some((_, keys)) = laid.iter().find(|x| x.0 == e) else { return Err(here) };
        // each new platform faces the old one beside it where that faces it (an island), else away from it; none
        // where the station's platforms take no room (or at a home-piece node station, which has no faces)
        let faced = matches!(w, Where::Mid(_)) && net.station_faced(n);
        let face_of = |key: u8| {
            at.all().find_map(|p| match *p {
                PlatformAt::On { piece, key: k, face, .. } if piece == e && k == key => Some(face),
                _ => None,
            })
        };
        let recs = net.edge_recs[e as usize].recs();
        let mut extra = vec![];
        for &(key, slot) in keys {
            let first = slot == 0;
            // the old track beside it: the outermost one on its side
            let beside = if first { recs.first() } else { recs.last() }.map(|r| r.key);
            let toward = if first { FACE_RIGHT } else { FACE_LEFT };
            let island = beside.and_then(face_of).is_some_and(|f| f & if first { FACE_LEFT } else { FACE_RIGHT } != 0);
            let face = if !faced { 0 } else if island { toward } else { (FACE_LEFT | FACE_RIGHT) ^ toward };
            extra.push(PlatformAt::On { piece: e, key, along: w, face });
        }
        at.extend(extra);
        ops.push(Op::Station { node: n, data: Some(StationData { at, ..sd }) });
        Ok(ops)
    }

    /// T-3972: for each station in `stations` that has usable passing tracks, move stopping lines without an explicit
    /// platform pick onto the outer passing platforms (when another line passes through without stopping, or—when
    /// `!require_through`, i.e. the passing button itself—it is the sole stopping line on that side) so drawn trains
    /// match the timetable (express through on the inner track, local stopping on the outer).
    /// T-5871: runs as a step of `apply_rerouted_inner` after the edit pass has settled `Auto` stops, so it reads the
    /// lines' stored `runs` directly.
    pub(crate) fn outer_plat_ops(&self, stations: &[u32], require_through: bool) -> Vec<Op> {
        let net = &self.net;
        let outer_for = |n: u32, side: u8| -> Option<u8> {
            let (e, dir, bit) = match net.anchor_of(n) {
                Some((e, _)) => (e, side as u32, if side == 0 { WAY_AB } else { WAY_BA }),
                None => {
                    let p = &net.node_ports[n as usize];
                    let k = (0..p.n as usize).find(|&k| p.side[k] == side)?;
                    let c = p.end[k];
                    let dir = if c & 1 == 0 { 1 } else { 0 };
                    (c >> 1, dir, if dir == 0 { WAY_AB } else { WAY_BA })
                }
            };
            if !net.edge_ok(e) {
                return None;
            }
            let recs = &net.edge_recs[e as usize];
            let cnt = recs.n() as i32;
            net.piece_tracks(e)
                .filter(|&t| net.track(t).way & bit != 0 && net.passes_beside_track(e, t, dir, false))
                .filter_map(|t| {
                    let place = net.arrive_place(n, side, t)?;
                    let slot = recs.slot_of(net.track(t).key)? as i32;
                    let left = if dir == 0 { slot } else { cnt - 1 - slot };
                    let rank = if net.right_hand { cnt - 1 - left } else { left };
                    // outermost edge of the piece first (matching `sides`), tie-breaking to the running side
                    Some(((slot.min(cnt - 1 - slot), rank), place))
                })
                .min_by_key(|x| x.0)
                .map(|x| x.1)
        };
        let mut by_line: std::collections::BTreeMap<u32, Vec<(u32, u8, u8)>> = Default::default();
        for &n in stations {
            if !net.node_ok(n) || !net.is_station(n) || !net.by_track(n) {
                continue;
            }
            let lines = rail_lines_at(net, n);
            if lines.is_empty() {
                continue;
            }
            for side in 0..2u8 {
                let Some(outer) = outer_for(n, side) else { continue };
                let mut stopping: Vec<(u32, u8)> = vec![];
                let mut has_through = false;
                for &l in &lines {
                    if net.line_stops(l).contains(&n) {
                        if let Some(&(_, _, cur)) = crate::track::runs::runs_places(net.line_runs(l)).iter().find(|x| x.0 == n && x.1 == side) {
                            stopping.push((l, cur));
                        }
                    } else {
                        let path = net.line_path(l);
                        let hits = |ps: &[super::net::PathEntry]| ps.iter().any(|&p| net.path_nodes(p).1 == n && net.arrive_side(p) == Some(side));
                        let back_hits = match net.back_run(l) {
                            Some((_, b)) => hits(&b),
                            None => !net.runs_once(l, net.line_stops(l), path) && path.iter().any(|&p| net.path_nodes(p).0 == n && net.leave_side(p) == Some(side)),
                        };
                        if hits(path) || back_hits {
                            has_through = true;
                        }
                    }
                }
                if has_through || (!require_through && stopping.len() == 1) {
                    for (l, cur) in stopping {
                        if cur != outer {
                            by_line.entry(l).or_default().push((n, side, outer));
                        }
                    }
                } else if stopping.len() >= 2 {
                    // T-4858 (T-2248 on real tracks): when both a faster and a slower line stop at a passing station
                    // (e.g. a major hub where express and local both call), move the slower stopping line(s) onto the
                    // outer passing platform while keeping the fastest stopping line on the straight inner track.
                    let rank = |l: u32| (net.line_stops(l).len(), !net.line_fast[l as usize]);
                    let fastest = stopping.iter().map(|&(l, _)| rank(l)).min().unwrap();
                    for (l, cur) in stopping {
                        if rank(l) > fastest && cur != outer {
                            by_line.entry(l).or_default().push((n, side, outer));
                        }
                    }
                }
            }
        }
        let mut ops = vec![];
        for (l, picks) in by_line {
            let Some(mut d) = net.line_data(l) else { continue };
            let mut moved_any = false;
            for &(n, side, place) in &picks {
                for r in 0..2 {
                    for i in 0..d.runs[r].len() {
                        if d.runs[r][i].node == n && d.runs[r][i].side == side && crate::track::runs::end_pin(&d.runs, r, i) == crate::track::runs::Pin::Auto {
                            d.runs[r][i].place = Some(place);
                            moved_any = true;
                        }
                    }
                }
            }
            if !moved_any {
                continue;
            }
            d.sync_stops(net);
            if !crate::track::net::CycleInput::on_track(net, l, &mut d) {
                continue;
            }
            ops.push(Op::Line { id: l, data: Some(d) });
        }
        ops
    }

    /// T-3972 (07-saves 9): every station saved with passing tracks (the `PASSING` bit) gets them as real track, free,
    /// before the service is worked out, and the bit goes; where they can't be laid (single track, where the bit did
    /// nothing, a station across pieces, no room) or a line that ran would not, only the bit goes. Every line keeps the
    /// rates it was loaded with. How many stations took them.
    /// T-6179: the whole save's passing tracks are one edit (`passing_batch`), so its follow-ups and the check of every
    /// line that ran are paid once, not per station (687 stations took 4 minutes one by one). Where that edit breaks a
    /// line, the stations on the broken lines are left out of a second one and laid one by one after it.
    pub fn lay_old_passing(&mut self) -> usize {
        let stations: Vec<u32> = (0..self.net.node_count() as u32).filter(|&n| self.net.node_ok(n) && self.net.station_upgrades(n) & upgrades::PASSING != 0).collect();
        if stations.is_empty() {
            return 0;
        }
        crate::progress::step("passing tracks: clearing old bits");
        let bits_off = |w: &mut TrackWorld, ns: &[u32]| {
            let ops: Vec<Op> = ns
                .iter()
                .filter_map(|&n| {
                    let mut d = w.net.station_data(n)?;
                    d.upgrades &= !upgrades::PASSING;
                    Some(Op::Station { node: n, data: Some(d) })
                })
                .collect();
            w.apply_and_derive(Op::Batch(ops)).is_ok()
        };
        // (a station whose data no longer passes on its own keeps its bit, as before)
        if !bits_off(self, &stations) {
            for &n in &stations {
                bits_off(self, &[n]);
            }
        }
        let rates: Vec<(u32, _)> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l)).map(|l| (l, self.net.line_tph[l as usize])).collect();
        let ran: Vec<u32> = (0..self.net.line_count() as u32).filter(|&l| self.net.line_ok(l) && self.net.check_line(l).is_ok()).collect();
        // one edit of every station's passing tracks: Ok with the stations it took, or (undone) Err with those and the
        // stations on the lines it broke, all of them where it was refused or none stands on one
        let batch = |w: &mut TrackWorld, ns: &[u32]| -> Result<Vec<u32>, (Vec<u32>, Vec<u32>)> {
            let (ops, took) = w.passing_batch(ns);
            if took.is_empty() {
                return Ok(vec![]);
            }
            crate::progress::step(&format!("passing tracks: one edit for {} stations", took.len()));
            let all: Vec<u32> = took.iter().map(|x| x.0).collect();
            let Ok((inv, _, _)) = w.apply_rerouted(Op::Batch(ops), true) else { return Err((all.clone(), all)) };
            let broken: Vec<u32> = ran.iter().copied().filter(|&l| w.net.check_line(l).is_err()).collect();
            if broken.is_empty() {
                return Ok(all);
            }
            let _ = w.apply_rerouted(inv, false);
            let on: Vec<u32> = took.iter().filter(|x| x.1.iter().any(|l| broken.contains(l))).map(|x| x.0).collect();
            Err((all.clone(), if on.is_empty() { all } else { on }))
        };
        let (mut laid, suspects) = match batch(self, &stations) {
            Ok(took) => (took.len(), vec![]),
            Err((took, suspects)) => {
                let rest: Vec<u32> = took.iter().copied().filter(|n| !suspects.contains(n)).collect();
                match batch(self, &rest) {
                    Ok(laid) => (laid.len(), suspects),
                    Err(_) => (0, took),
                }
            }
        };
        for &n in &suspects {
            crate::progress::step("passing tracks one at a time");
            laid += usize::from(self.lay_one_passing(n, &ran));
        }
        for (l, r) in rates {
            if self.net.line_ok(l) {
                self.net.line_tph[l as usize] = r;
            }
        }
        laid
    }

    /// T-6179: the ops laying passing tracks at each of `stations` in id order (`passing_ops`, free), each on the
    /// network the ones before it leave, and the stations taken with the rail lines on their pieces before the cut;
    /// a station refused is left out. The network is left as it was: each station's ops are applied to read the next
    /// one's (its cuts' new ids would otherwise be handed out again), then all undone, so one edit can lay them all and
    /// claim the same ids back.
    pub(crate) fn passing_batch(&mut self, stations: &[u32]) -> (Vec<Op>, Vec<(u32, Vec<u32>)>) {
        let (mut ops, mut took, mut invs) = (vec![], vec![], vec![]);
        for (k, &n) in stations.iter().enumerate() {
            crate::progress::step_of("passing tracks", crate::progress::Unit::Stations, k, stations.len());
            let lines = rail_lines_at(&self.net, n);
            let Ok((o, fresh)) = self.passing_ops(n, true) else { continue };
            match self.apply_and_derive(Op::Batch(o.clone())) {
                Ok((inv, _, _)) => {
                    invs.push(inv);
                    ops.push(Op::Batch(o));
                    took.push((n, lines));
                }
                Err(_) => {
                    fresh.0.iter().for_each(|&x| self.net.release_node(x));
                    fresh.1.iter().for_each(|&x| self.net.release_edge(x));
                }
            }
        }
        for inv in invs.into_iter().rev() {
            let _ = self.apply_and_derive(inv);
        }
        (ops, took)
    }

    /// Station `n`'s passing tracks as an edit of their own, kept where every line of `ran` still runs.
    fn lay_one_passing(&mut self, n: u32, ran: &[u32]) -> bool {
        let Ok((ops, fresh)) = self.passing_ops(n, true) else { return false };
        match self.apply_rerouted(Op::Batch(ops), true) {
            Ok(_) if ran.iter().all(|&l| self.net.check_line(l).is_ok()) => return true,
            Ok((inv, _, _)) => {
                let _ = self.apply_rerouted(inv, false);
            }
            Err(_) => {}
        }
        fresh.0.iter().for_each(|&x| self.net.release_node(x));
        fresh.1.iter().for_each(|&x| self.net.release_edge(x));
        false
    }
}

/// The rail lines on the pieces station `n` stands on: its anchor's piece, or a node station's pieces.
fn rail_lines_at(net: &Network, n: u32) -> Vec<u32> {
    let pieces: Vec<u32> = match net.anchor_of(n) {
        Some((e, _)) => vec![e],
        None => net.node_ports[n as usize].ends().iter().map(|&c| c >> 1).collect(),
    };
    let mut lines: Vec<u32> = pieces.iter().filter(|&&e| net.edge_ok(e)).flat_map(|&e| net.lines_on_edge(e).iter().copied()).filter(|&l| net.line_ok(l) && !net.is_bus(l) && !net.is_ferry(l)).collect();
    lines.sort_unstable();
    lines.dedup();
    lines
}

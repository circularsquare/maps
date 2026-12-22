//! T-4826, T-6551 (R13, notes/T-4826.md, notes/T-6551-plan.md): which track meets which at a node. Each track end at a
//! joint has an id of its own (`TrackRec::end`, 0 none) and the node holds pairs of them (`Network::node_conns`, set
//! whole by `Op::Conns`): a move through the node runs from a track arriving on one end to a track leaving on its pair.
//! Joins are stored once when track is laid (`store_joins` in `apply_rerouted_inner` and `mend_one`, plus one-time
//! `settle_old_joins` on loads/pastes below `save::STORED_JOINS_LEVEL`), so deleting or adding a track changes no other
//! track's joins. Inside an unapplied sketch, un-id'd ends still read `Auto`'s laying rule (`pair_window`).
//!
//! Ids are never reused (`Network::next_end`), so a pair naming an end that is gone is inert: delete, undo and a batch
//! in any order need no carrying, and such pairs are left out when a save is written (`live_conns`).

use super::*;
use crate::track::compile::{WAY_AB, WAY_BA};
use crate::track::params::TRACK_PITCH_M;
use crate::track::tracks::{Join, Tracks};

pub(crate) fn preferred_side(lean: f64, right_hand: bool) -> f64 {
    if lean != 0.0 { lean } else if right_hand { -1.0 } else { 1.0 }
}

/// Group `(place, item)` pairs (sorted by `place` descending) into buckets within `MEET_M`.
pub(crate) fn group_by_place<T>(items: impl IntoIterator<Item = (f64, T)>) -> Vec<(f64, Vec<T>)> {
    let mut groups: Vec<(f64, Vec<T>)> = vec![];
    for (place, item) in items {
        if let Some(g) = groups.last_mut().filter(|g| (place - g.0).abs() <= crate::track::ends::MEET_M) {
            g.1.push(item);
        } else {
            groups.push((place, vec![item]));
        }
    }
    groups
}

/// Pair each of `wide` (left-to-right places) onto `narrow` (left-to-right places, at most as many):
/// the core `narrow.len()` wide indices nearest `narrow`'s midpoint carry on in order, and each extra
/// pairs with the nearest narrow place (ties toward `prefer`).
pub(crate) fn fan_pairs(wide: &[f64], narrow: &[f64], prefer: f64) -> Vec<(usize, usize)> {
    if narrow.is_empty() || wide.is_empty() {
        return vec![];
    }
    let mid = (narrow[0] + narrow[narrow.len() - 1]) / 2.0;
    let mut carry: Vec<usize> = (0..wide.len()).collect();
    carry.sort_by(|&a, &b| {
        let (da, db) = ((wide[a] - mid).abs(), (wide[b] - mid).abs());
        if (da - db).abs() < 1e-3 { (wide[b] * prefer).total_cmp(&(wide[a] * prefer)) } else { da.total_cmp(&db) }
    });
    carry.truncate(narrow.len());
    carry.sort_unstable();
    let mut pairs: Vec<(usize, usize)> = carry.iter().enumerate().map(|(idx, &di)| (di, idx)).collect();
    for (i, &at) in wide.iter().enumerate() {
        if carry.contains(&i) {
            continue;
        }
        if let Some(j) = (0..narrow.len()).min_by(|&a, &b| {
            let (da, db) = ((narrow[a] - at).abs(), (narrow[b] - at).abs());
            if (da - db).abs() < 1e-3 { (narrow[b] * prefer).total_cmp(&(narrow[a] * prefer)) } else { da.total_cmp(&db) }
        }) {
            pairs.push((i, j));
        }
    }
    pairs
}

/// A track end at a node as the connection rules read it.
#[derive(Clone, Copy, Debug)]
pub struct EndAt {
    /// Its piece end's index in the node's `Ports`.
    pub port: u16,
    /// Where it lies across its side of the node: only the order within one port counts.
    pub pos: f32,
    /// Its id (`TrackRec::end`), 0 none.
    pub id: u32,
    pub loose: bool,
    pub linked: bool,
}

/// One track end at a node with where it sits in the records.
#[derive(Clone, Copy, Debug)]
pub struct NodeEnd {
    pub at: EndAt,
    pub edge: u32,
    pub slot: usize,
    /// 0 the piece's end a, 1 its end b.
    pub w: usize,
}

/// T-4913: a track end at a node as the drawing tool pairs it (`nearest_pairs`): its id, its side of the node, where it
/// lies across that side (`TrackEnd::pos`, m, only comparable within one side), the ways it carries trains through
/// the node, and whether the edit lays it.
#[derive(Clone, Copy, Debug)]
pub struct MeetEnd {
    pub id: u32,
    pub port: u16,
    pub side: u8,
    pub pos: f64,
    pub arrive: bool,
    pub leave: bool,
    pub loose: bool,
    pub drawn: bool,
    /// A single linked onto a track of a wider piece across (a crossover's end, `linked_onto`): it lies on that track,
    /// its place that one's, and no drawn track pairs with it.
    pub onto: bool,
}

/// One track end picked by `Network::bundle_pick`, with its piece, piece end (0 a, 1 b), slot and place (m left of
/// the node looking out along the drawn piece).
#[derive(Clone, Copy, Debug)]
pub struct PickedEnd {
    pub edge: u32,
    pub w: usize,
    pub slot: usize,
    pub place: f64,
}

/// T-4674 / T-6081: the track ends a piece drawn to a node joins (`Network::bundle_pick`), either on the one wider
/// piece across it or across several pieces at a loose (`one_sided`) node.
#[derive(Clone, Debug)]
pub struct BundlePick {
    /// The picked track ends, left to right looking out along the drawn piece.
    pub slots: Vec<PickedEnd>,
}

/// T-4993 (T-4758 stage G, "the other way round"): the connections when a piece of `k` tracks is drawn from a node where
/// the one piece across has fewer (`Network::bundle_widen`).
#[derive(Clone, Debug)]
pub struct BundleWiden {
    /// The narrower piece and its end at the node (0 a, 1 b).
    pub edge: u32,
    pub w: usize,
    /// `(drawn_i, their_slot)` pairs: `drawn_i` is the drawn track's index left to right looking out along the route
    /// (`0..k`), `their_slot` the slot on `edge`.
    pub pairs: Vec<(usize, usize)>,
}

/// What converting a node changes: the pieces whose tracks get ids (their whole new tracks) and the node's pairs.
#[derive(Clone, Debug)]
pub struct Conversion {
    pub edges: Vec<(u32, Tracks)>,
    pub conns: Vec<(u32, u32)>,
}

fn pair(a: u32, b: u32) -> (u32, u32) {
    (a.min(b), a.max(b))
}

/// Indices of `items` ordered by ascending lateral position `pos`.
fn order_by_pos<T>(items: &[T], pos: impl Fn(&T) -> f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&a, &b| pos(&items[a]).total_cmp(&pos(&items[b])));
    order
}

/// Within-port `pos` ranks and counts at one node, built once per `connector` or `off_track_in` call.
struct NodeRanks {
    /// Within-port `pos` rank of every track end (all tracks, loose and linked included).
    all: Vec<usize>,
    /// Within-port `pos` rank of non-loose track ends (linked included), `usize::MAX` for loose.
    non_loose: Vec<usize>,
    port_count: Vec<usize>,
    non_loose_count: Vec<usize>,
}

/// R13 (T-4757, T-6111, T-6146, T-6150): within-port `pos` ranks (all tracks and non-loose tracks) for `Auto` and I6.
fn auto_rank(p: &Ports, ends: &[EndAt]) -> NodeRanks {
    let mut all = vec![usize::MAX; ends.len()];
    let mut non_loose = vec![usize::MAX; ends.len()];
    let mut port_count = vec![0usize; p.n as usize];
    let mut non_loose_count = vec![0usize; p.n as usize];
    for port in 0..p.n as usize {
        let on: Vec<usize> = (0..ends.len()).filter(|&a| ends[a].port as usize == port).collect();
        port_count[port] = on.len();
        let mut nl = 0usize;
        for (r, o) in order_by_pos(&on, |&a| ends[a].pos as f64).into_iter().enumerate() {
            let idx = on[o];
            all[idx] = r;
            if !ends[idx].loose {
                non_loose[idx] = nl;
                nl += 1;
            }
        }
        non_loose_count[port] = nl;
    }
    NodeRanks { all, non_loose, port_count, non_loose_count }
}

/// R13 (T-6111, T-6146, T-6150): one window rule for two opposite-side distinct pieces across a node:
/// - `branch == true` (narrower branch beside a continuing wider piece): 1-to-1 in order on a window of size
///   `m` in `0..w`, nothing merges; Auto puts the window flush on `pn`'s side (`auto_w0`).
/// - `branch == false` (equal counts or a taper): fan on a window of size `m` in `0..w`, extra
///   wider tracks merge into the narrower's outer track on their side; Auto centres the window (odd toward running side).
struct PairWindow {
    pw: usize,
    w: usize,
    m: usize,
    branch: bool,
    auto_w0: usize,
    join_locked: bool,
    same_count: bool,
}

impl PairWindow {
    fn on_window(&self, rw: usize, rm: usize, w0: usize) -> bool {
        rw >= w0 && rw - w0 == rm
    }
    fn matches(&self, rw: usize, rm: usize, w0: usize) -> bool {
        if self.branch {
            self.on_window(rw, rm, w0)
        } else {
            rw.saturating_sub(w0).min(self.m - 1) == rm
        }
    }
}

/// Missing pairs found by `Network::meet_pairs` / `meet_pairs_skip` (R9 / I6), plus `Join::Loose` ends to clear to
/// `Auto` when those pairs are stored.
#[derive(Clone, Debug, Default)]
pub struct MeetPairs {
    pub pairs: Vec<(u32, (u32, u32))>,
    pub clear_loose: Vec<(u32, usize, usize)>,
}

impl Network {
    /// Node `n`'s pairs of track end ids, the lower first, sorted.
    pub fn conns_at(&self, n: u32) -> &[(u32, u32)] {
        self.node_conns.get(n as usize).map_or(&[], |v| &v[..])
    }

    /// Sets node `n`'s pairs whole (each ordered, sorted, repeats dropped); returns the pairs it had. The node is
    /// compiled again where they changed.
    pub fn set_conns(&mut self, n: u32, conns: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
        let mut conns: Vec<(u32, u32)> = conns.into_iter().map(|(a, b)| pair(a, b)).collect();
        conns.sort_unstable();
        conns.dedup();
        for &(_, b) in &conns {
            self.next_end = self.next_end.max(b.saturating_add(1));
        }
        if self.node_conns.len() <= n as usize {
            if conns.is_empty() {
                return vec![];
            }
            self.node_conns.resize(n as usize + 1, vec![]);
        }
        let old = std::mem::replace(&mut self.node_conns[n as usize], conns);
        if old != self.node_conns[n as usize] {
            for &(a, b) in &self.node_conns[n as usize] {
                if old.binary_search(&(a, b)).is_err() {
                    self.touch.joined.push([n, a, b]);
                }
            }
            let built = |id| self.node_ports[n as usize].ends().iter().any(|&c| {
                let e = (c >> 1) as usize;
                self.edge_built[e] && self.edge_recs[e].recs().iter().any(|r| !r.planned && r.end[(c & 1) as usize] == id)
            });
            let laid = |&&(a, b): &&(u32, u32)| built(a) && built(b);
            if old.iter().filter(laid).ne(self.node_conns[n as usize].iter().filter(laid)) {
                self.touch.built_nodes.push(n);
            }
            self.touch_node(n);
        }
        old
    }

    /// Raises `next_end` past every id in piece `e`'s tracks (`set_edge`, and a load).
    pub(super) fn note_ends(&mut self, e: u32) {
        self.next_end = self.next_end.max(self.edge_recs[e as usize].max_end().saturating_add(1));
    }

    /// Node `n`'s track ends in port order, each piece's tracks in slot order; `over` supplies a rebuilt piece end's new
    /// end ids in slot order (replacing its stored records for pre-op callers like `rebuild`).
    pub fn node_ends_with<'a>(&self, n: u32, over: impl Fn(u32, usize) -> Option<&'a [u32]>) -> Vec<NodeEnd> {
        let p = &self.ports_at(n);
        let mut out = vec![];
        for j in 0..p.n as usize {
            let c = p.end[j];
            let (e, w) = (c >> 1, (c & 1) as usize);
            if !self.edge_ok(e) {
                continue;
            }
            // as `compile_node` lays them: a track's place across the node is `sign` times its offset, which falls with the slot
            let sign = if (w == 0) == (p.side[j] == 1) { 1.0 } else { -1.0 };
            let host = self.host_at(n, e);
            if let Some(ids) = over(e, w).filter(|_| host.is_none()) {
                let len = ids.len();
                for (slot, &id) in ids.iter().enumerate() {
                    let off = (len - 1 - slot) as f32 - (len - 1) as f32 / 2.0;
                    let at = EndAt { port: j as u16, pos: sign * off, id, loose: false, linked: false };
                    out.push(NodeEnd { at, edge: e, slot, w });
                }
                continue;
            }
            let recs = self.edge_recs[e as usize].recs();
            for (slot, t) in recs.iter().enumerate() {
                let off = (recs.len() - 1 - slot) as f32 - (recs.len() - 1) as f32 / 2.0;
                let id = self.end_id_at(n, e, t.key, w);
                let join = t.port_join(host, w);
                let at = EndAt { port: j as u16, pos: sign * off, id, loose: join == Join::Loose, linked: join == Join::Link };
                out.push(NodeEnd { at, edge: e, slot, w });
            }
        }
        out
    }

    /// Node `n`'s track ends in port order, each piece's tracks in slot order.
    pub fn node_ends(&self, n: u32) -> Vec<NodeEnd> {
        self.node_ends_with(n, |_, _| None)
    }

    /// T-6111 / T-6146 / T-6150 (R13): the window rule governing opposite-side distinct ports `pa` and `pb` at `p`,
    /// unifying same-count 2+ (`k = n`), narrower branches beside a continuing wider piece (singles and 2+ alike), and
    /// tapers where the wider piece ends (including passing-loop ends). `None` for same-side, same-edge, or single-to-single.
    fn pair_window(&self, p: &Ports, ends: &[EndAt], ranks: &NodeRanks, pa: usize, pb: usize) -> Option<PairWindow> {
        if pa == pb || p.side[pa] == p.side[pb] {
            return None;
        }
        let (ea, eb) = (p.end[pa] >> 1, p.end[pb] >> 1);
        if ea == eb || !self.edge_ok(ea) || !self.edge_ok(eb) {
            return None;
        }
        let (na, nb) = (ranks.port_count[pa], ranks.port_count[pb]);
        if na < 2 && nb < 2 {
            return None;
        }
        if na == nb {
            // Auto still pairs rank to rank, but widening can leave a stored fan even at a junction.
            return Some(PairWindow { pw: pa, w: na, m: nb, branch: false, auto_w0: 0, join_locked: false, same_count: true });
        }
        let (pw, pn) = if na > nb { (pa, pb) } else { (pb, pa) };
        let en = p.end[pn] >> 1;
        let is_xo_single = ranks.port_count[pn] == 1
            && ends.iter().any(|x| x.port as usize == pn && x.linked)
            && self.host_run(en).is_some();
        let carries_on = if is_xo_single {
            None
        } else {
            (0..p.n as usize)
                .filter(|&r| {
                    r != pn
                        && p.side[r] == p.side[pn]
                        && {
                            let er = p.end[r] >> 1;
                            self.edge_ok(er) && ranks.port_count[r] == ranks.port_count[pw]
                        }
                })
                .min_by_key(|&r| (p.rank[r].abs_diff(p.rank[pn]), p.rank[r]))
        };
        let (cw, cn) = (ranks.non_loose_count[pw], ranks.non_loose_count[pn]);
        if cw == 0 || cn == 0 {
            return None;
        }
        if let Some(r) = carries_on {
            // Load-only: lock an old save's side-joined single to its saved side during the load pair repair.
            let join_side = (ranks.port_count[pn] == 1)
                .then(|| self.old_side_joins.iter().find(|&&(c, _)| c == p.end[pn]).map(|&(_, left)| left))
                .flatten();
            let high_pos = match join_side {
                Some(left) => left == (p.side[pn] == 1),
                None => p.rank[pn] > p.rank[r],
            };
            let auto_w0 = if high_pos { cw.saturating_sub(cn) } else { 0 };
            Some(PairWindow { pw, w: cw, m: cn, branch: true, auto_w0, join_locked: join_side.is_some(), same_count: false })
        } else {
            let (pw, w, m) = if cw >= cn { (pw, cw, cn) } else { (pn, cn, cw) };
            let extra = w - m;
            // Fixed in `pw`'s own a->b frame so an odd extra stays on the same physical side at both ends of `pw`:
            // `a_to_b_pos` is true iff `pos` grows to `pw`'s left looking a->b (`node_ends_with`'s `sign > 0`), so the
            // running side looking a->b is toward +pos iff `a_to_b_pos != right_hand`.
            let a_to_b_pos = (p.end[pw] & 1 == 0) == (p.side[pw] == 1);
            let high = a_to_b_pos != self.right_hand;
            let auto_w0 = if high { extra.div_ceil(2) } else { extra / 2 };
            Some(PairWindow { pw, w, m, branch: false, auto_w0, join_locked: false, same_count: false })
        }
    }

    /// T-6146 / T-6150 (R13): whether single end `c` (`edge << 1 | end`) meets a 2+ piece across its node that carries on
    /// (`pair_window` is a branch for some port across). Writers ask this so a way change leaves a non-linked single
    /// on its drawn track.
    pub fn beside_through(&self, c: u32) -> bool {
        let (e, w) = (c >> 1, c & 1);
        if !self.edge_ok(e) || self.edge_tracks[e as usize] != 1 {
            return false;
        }
        let n = self.end_node(e, w);
        if !self.node_ok(n) {
            return false;
        }
        let p = &self.ports_at(n);
        if p.n < 3 {
            return false;
        }
        let ends = self.node_ends(n);
        let Some(s) = ends.iter().position(|x| x.edge == e && x.w == w as usize) else {
            return false;
        };
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let ranks = auto_rank(p, &at);
        let ps = at[s].port as usize;
        (0..p.n as usize).any(|q| self.pair_window(p, &at, &ranks, ps, q).is_some_and(|win| win.branch))
    }

    /// T-6111 / T-6146 / T-6150 (R13): whether `ends[a]` and `ends[b]` on opposite sides of `p` are off Auto's window
    /// (`pair_window`: rank-to-rank for same-count 2+, flush 1-to-1 window for a branch beside a continuing wider piece,
    /// centred fan for a taper where the wider piece ends).
    fn off_track(&self, p: &Ports, ends: &[EndAt], ranks: &NodeRanks, a: usize, b: usize) -> bool {
        let (pa, pb) = (ends[a].port as usize, ends[b].port as usize);
        let Some(win) = self.pair_window(p, ends, ranks, pa, pb) else { return false };
        let rank_of = |i: usize| if win.same_count { ranks.all[i] } else { ranks.non_loose[i] };
        let (ra, rb) = (rank_of(a), rank_of(b));
        if ra == usize::MAX || rb == usize::MAX {
            return true;
        }
        let (rw, rm) = if pa == win.pw { (ra, rb) } else { (rb, ra) };
        !win.matches(rw, rm, win.auto_w0)
    }

    fn connector_with<'a>(&'a self, p: &'a Ports, ends: &'a [EndAt], pairs: &'a [(u32, u32)], explicit: bool) -> impl Fn(usize, usize) -> bool + 'a {
        let ranks = auto_rank(p, ends);
        // Stored port pairs read unconditionally so Auto defers to stored pairs even when `explicit == false` (`way_conns`, `convert_node`).
        let mut stored: Vec<(u16, u16)> = Vec::new();
        if !pairs.is_empty() {
            for &(u, v) in pairs {
                if let (Some(a), Some(b)) = (ends.iter().find(|e| e.id == u), ends.iter().find(|e| e.id == v)) {
                    if a.port != b.port {
                        stored.push((a.port.min(b.port), a.port.max(b.port)));
                    }
                }
            }
            stored.sort_unstable();
            stored.dedup();
        }
        move |a, b| {
            let (x, y) = (&ends[a], &ends[b]);
            let (pa, pb) = (x.port as usize, y.port as usize);
            if p.side[pa] == p.side[pb] || x.loose || y.loose {
                return false;
            }
            // A piece cannot loop to itself. Its two ports here are the two sides of one continuous host.
            if p.end[pa] >> 1 == p.end[pb] >> 1 {
                return ranks.all[a] == ranks.all[b];
            }
            if explicit && x.id != 0 && y.id != 0 {
                return pairs.binary_search(&pair(x.id, y.id)).is_ok();
            }
            if x.linked || y.linked {
                return false;
            }
            let (na, nb) = (ranks.port_count[pa], ranks.port_count[pb]);
            if na >= 2 && nb >= 2 && na != nb && stored.binary_search(&(x.port.min(y.port), x.port.max(y.port))).is_ok() {
                return false;
            }
            !self.off_track(p, ends, &ranks, a, b)
        }
    }

    /// Whether `ends[a]` and `ends[b]` of node `n` are connected, ways aside (symmetric): across the node, neither loose,
    /// and where both have ids as the node's pairs say (`explicit`; else, and where either has none and neither is linked,
    /// by `Auto`'s rule). `compile_node` takes the moves from it; `convert_node` calls it with `explicit` off to
    /// find what `Auto` connects.
    pub(crate) fn connector<'a>(&'a self, n: u32, p: &'a Ports, ends: &'a [EndAt], explicit: bool) -> impl Fn(usize, usize) -> bool + 'a {
        self.connector_with(p, ends, self.conns_at(n), explicit)
    }

    /// T-6111 / T-6146 / T-6150 (R13, I6): stored pairs in sorted `pairs` at `p` that break R13:
    /// - where `pair_window` is a branch (a narrower piece beside a continuing wider piece): their
    ///   meetings must be 1-to-1 except for a linked fan, and in within-port `pos` order;
    /// - where `pair_window` allows a fan (equal counts or a taper): their meetings must form a fan (no two cross in
    ///   within-port `pos` order, and no meeting joins two tracks that each meet another track of the other piece).
    /// For each broken piece pair, picks the window holding the most stored meetings (ties to Auto's window) and
    /// returns the stored pairs outside it (plus merges at a taper), sorted and deduped.
    pub fn off_track_in(&self, p: &Ports, ends: &[EndAt], pairs: &[(u32, u32)]) -> Vec<(u32, u32)> {
        if p.n < 2 {
            return vec![];
        }
        let ranks = auto_rank(p, ends);
        let connect = self.connector_with(p, ends, pairs, true);
        let mut out = vec![];
        for pa in 0..p.n as usize {
            for pb in pa + 1..p.n as usize {
                let Some(win) = self.pair_window(p, ends, &ranks, pa, pb) else { continue };
                let mut meets = vec![];
                for a in (0..ends.len()).filter(|&a| ends[a].port as usize == pa) {
                    for b in (0..ends.len()).filter(|&b| ends[b].port as usize == pb) {
                        if connect(a, b) {
                            meets.push((a, b));
                        }
                    }
                }
                let rank_of = |i: usize| if win.same_count { ranks.all[i] } else { ranks.non_loose[i] };
                let end_ranks = |a: usize, b: usize| {
                    let (ra, rb) = (rank_of(a), rank_of(b));
                    if ends[a].port as usize == win.pw { (ra, rb) } else { (rb, ra) }
                };
                let broken = if win.branch {
                    (0..meets.len()).any(|i| {
                        let (a1, b1) = meets[i];
                        (i + 1..meets.len()).any(|j| {
                            let (a2, b2) = meets[j];
                            if a1 == a2 {
                                !self.linked_fan(p, ends[a1], ends[b1], ends[b2])
                            } else if b1 == b2 {
                                !self.linked_fan(p, ends[b1], ends[a1], ends[a2])
                            } else {
                                (ranks.all[a1] < ranks.all[a2]) != (ranks.all[b1] < ranks.all[b2])
                            }
                        })
                    }) || (win.join_locked && meets.len() == 1 && {
                        let (rw, rm) = end_ranks(meets[0].0, meets[0].1);
                        rw == usize::MAX || rm == usize::MAX || !win.matches(rw, rm, win.auto_w0)
                    })
                } else {
                    let at_point = |a: usize, b: usize| {
                        (ends[a].linked || ends[b].linked) && self.ends_meet_at_point(p, ends[a], ends[b])
                    };
                    (0..meets.len()).any(|i| {
                        let (a1, b1) = meets[i];
                        let p1 = at_point(a1, b1);
                        let crosses = (i + 1..meets.len()).any(|j| {
                            let (a2, b2) = meets[j];
                            !(p1 && at_point(a2, b2))
                                && a1 != a2 && b1 != b2
                                && (ranks.all[a1] < ranks.all[a2]) != (ranks.all[b1] < ranks.all[b2])
                        });
                        let diag = meets.iter().any(|&(a2, b2)| !(p1 && at_point(a2, b2)) && a2 == a1 && b2 != b1)
                            && meets.iter().any(|&(a2, b2)| !(p1 && at_point(a2, b2)) && a2 != a1 && b2 == b1);
                        crosses || diag
                    })
                };
                if !broken {
                    continue;
                }
                let w0 = if win.join_locked || win.w <= win.m {
                    win.auto_w0
                } else {
                    (0..=win.w - win.m)
                        .max_by_key(|&c| {
                            let mut on_win = 0usize;
                            let mut on_fan = 0usize;
                            for &(a, b) in &meets {
                                let (rw, rm) = end_ranks(a, b);
                                if rw != usize::MAX && rm != usize::MAX {
                                    if win.on_window(rw, rm, c) {
                                        on_win += 1;
                                    }
                                    if win.matches(rw, rm, c) {
                                        on_fan += 1;
                                    }
                                }
                            }
                            (on_win, on_fan, std::cmp::Reverse(c.abs_diff(win.auto_w0)))
                        })
                        .unwrap_or(win.auto_w0)
                };
                for &(a, b) in &meets {
                    let (rw, rm) = end_ranks(a, b);
                    if (rw == usize::MAX || rm == usize::MAX || !win.matches(rw, rm, w0)) && ends[a].id != 0 && ends[b].id != 0 {
                        let pr = pair(ends[a].id, ends[b].id);
                        if pairs.binary_search(&pr).is_ok() {
                            out.push(pr);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// T-6111 / T-6146 / T-6150 (R13, I6): `off_track_in` on stored node `n`.
    pub fn off_track_pairs(&self, n: u32) -> Vec<(u32, u32)> {
        if !self.node_ok(n) {
            return vec![];
        }
        let p = &self.ports_at(n);
        let at: Vec<EndAt> = self.node_ends(n).into_iter().map(|x| x.at).collect();
        self.off_track_in(p, &at, self.conns_at(n))
    }

    fn end_point(&self, p: &Ports, end: EndAt) -> Option<(f64, f64)> {
        let c = p.end[end.port as usize];
        let (e, w) = (c >> 1, (c & 1) as usize);
        let rec = self.edge_recs[e as usize].recs().iter().find(|r| end.id != 0 && r.end[w] == end.id)?;
        let (x, y, _) = self.track_pos_at(e, rec.key, if w == 0 { 0.0 } else { self.edge_len[e as usize] });
        Some((x, y))
    }

    /// Whether `other` ends at the same geometric point as `target` within `MEET_M`.
    fn ends_meet_at_point(&self, p: &Ports, target: EndAt, other: EndAt) -> bool {
        let Some((x, y)) = self.end_point(p, target) else { return false };
        self.end_point(p, other).is_some_and(|(u, v)| (u - x).hypot(v - y) <= crate::track::ends::MEET_M * self.k_at(y))
    }

    /// Even equal-width pieces can meet in a fan when only one track was loose.
    /// Require the actual linked rails to meet there, never infer a fan from the ids alone.
    fn linked_fan(&self, p: &Ports, target: EndAt, a: EndAt, b: EndAt) -> bool {
        a.linked && b.linked && self.ends_meet_at_point(p, target, a) && self.ends_meet_at_point(p, target, b)
    }

    /// T-6146 / T-6150 (R13): drop from `pairs` exactly what `off_track_in` refuses at `p` (used by `route` and `rebuild`).
    pub fn keep_on_track(&self, p: &Ports, ends: &[EndAt], pairs: &mut Vec<(u32, u32)>) {
        for pr in pairs.iter_mut() {
            *pr = pair(pr.0, pr.1);
        }
        pairs.sort_unstable();
        pairs.dedup();
        let bad = self.off_track_in(p, ends, pairs);
        if !bad.is_empty() {
            pairs.retain(|pr| bad.binary_search(pr).is_err());
        }
    }

    /// Signed drawn lateral offset (m) of `end` in node `n`'s frame (same axis as `leads_at`).
    pub(in crate::track) fn end_pos_m(&self, n: u32, end: &NodeEnd) -> f64 {
        let key = self.edge_recs[end.edge as usize].recs()[end.slot].key;
        let s = self.port_s(n, end.edge << 1 | end.w as u32);
        self.port_sign(n, end.at.port as usize) * self.track_off_at(end.edge, key, s)
    }

    /// R9 / I6: missing pairs at `nodes` where an unpaired end with an id on a 2+ track piece meets an
    /// opposite-side end with an id on another 2+ track piece within `LEAD_M` (nearest first, whether or
    /// not the rail across already has a pair, clearing `Join::Loose` to `Auto`), excluding any pair `off_track_in`
    /// would refuse once those ends are `Auto`.
    pub fn meet_pairs(&self, nodes: &[u32]) -> MeetPairs {
        self.meet_pairs_skip(nodes, |_, _| false)
    }

    /// Like `meet_pairs`, skipping loose ends for which `skip_loose(edge << 1 | end, key)` is true.
    pub fn meet_pairs_skip(&self, nodes: &[u32], skip_loose: impl Fn(u32, u8) -> bool) -> MeetPairs {
        let mut uniq: Vec<u32> = nodes.iter().copied().filter(|&n| self.node_ok(n) && self.port_count(n) >= 2).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut out = MeetPairs::default();
        for n in uniq {
            let p = &self.ports_at(n);
            let ends = self.node_ends(n);
            let pos_m: Vec<f64> = ends.iter().map(|x| self.end_pos_m(n, x)).collect();
            let stored = self.conns_at(n);
            let mut used: Vec<bool> =
                ends.iter().map(|x| stored.iter().any(|&(u, v)| u == x.at.id || v == x.at.id)).collect();
            let ok = |x: &NodeEnd| {
                if x.at.id == 0 || self.edge_tracks[x.edge as usize] < 2 {
                    return false;
                }
                if x.at.loose {
                    let key = self.edge_recs[x.edge as usize].recs()[x.slot].key;
                    if skip_loose(x.edge << 1 | x.w as u32, key) {
                        return false;
                    }
                }
                true
            };
            let mut cands = vec![];
            for i in 0..ends.len() {
                if !ok(&ends[i]) {
                    continue;
                }
                for j in i + 1..ends.len() {
                    if (used[i] && used[j]) || !ok(&ends[j]) {
                        continue;
                    }
                    let (a, b) = (&ends[i], &ends[j]);
                    if a.edge == b.edge || p.side[a.at.port as usize] == p.side[b.at.port as usize] {
                        continue;
                    }
                    let d = (pos_m[i] - pos_m[j]).abs();
                    if d <= crate::track::ends::LEAD_M {
                        cands.push((d, i, j));
                    }
                }
            }
            if cands.is_empty() {
                continue;
            }
            cands.sort_unstable_by(|&(da, ia, ja), &(db, ib, jb)| {
                da.total_cmp(&db)
                    .then_with(|| pair(ends[ia].at.id, ends[ja].at.id).cmp(&pair(ends[ib].at.id, ends[jb].at.id)))
            });
            let mut at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
            let base_bad = self.off_track_in(p, &at, stored);
            let mut kept = stored.to_vec();
            for (_, i, j) in cands {
                if used[i] && used[j] {
                    continue;
                }
                let pr = pair(ends[i].at.id, ends[j].at.id);
                let mut trial_conns = kept.clone();
                let idx = trial_conns.binary_search(&pr).unwrap_or_else(|k| k);
                trial_conns.insert(idx, pr);
                let mut trial_at = at.clone();
                // `off_track_in` ignores `Join::Loose` ends, so test with the loose ends cleared to `Auto`.
                trial_at[i].loose = false;
                trial_at[j].loose = false;
                let trial_bad = self.off_track_in(p, &trial_at, &trial_conns);
                if trial_bad.iter().all(|b| base_bad.binary_search(b).is_ok()) {
                    for idx in [i, j] {
                        if at[idx].loose {
                            out.clear_loose.push((ends[idx].edge, ends[idx].w, ends[idx].slot));
                        }
                    }
                    used[i] = true;
                    used[j] = true;
                    kept = trial_conns;
                    at = trial_at;
                    out.pairs.push((n, pr));
                }
            }
        }
        out
    }

    /// One-time load heal for saves below `MET_PAIRS_LEVEL`: pair all meeting ends found by `meet_pairs` and derive.
    pub fn pair_met_ends(&mut self) {
        let nodes: Vec<u32> = (0..self.node_count() as u32)
            .filter(|&n| self.node_ok(n) && self.port_count(n) >= 2)
            .collect();
        let met = self.meet_pairs(&nodes);
        if met.pairs.is_empty() {
            return;
        }
        for (e, w, slot) in met.clear_loose {
            self.edge_recs[e as usize].recs_mut()[slot].join[w] = Join::Auto;
            self.touch.edges.push(e);
        }
        let mut by_node: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = std::collections::BTreeMap::new();
        for (n, pr) in met.pairs {
            by_node.entry(n).or_insert_with(|| self.conns_at(n).to_vec()).push(pr);
        }
        for (n, conns) in by_node {
            self.set_conns(n, conns);
        }
        let touched = self.take_touch();
        if !touched.is_empty() {
            self.derive(&touched);
        }
    }

    /// Signed laid lateral offset (m, before station spreads) of `end` in node `n`'s frame: passing tracks eased onto
    /// the line track at a joint meet each other here even when a side-platform spread pushes them apart in drawn offsets.
    fn end_laid_pos_m(&self, n: u32, end: &NodeEnd) -> f64 {
        let key = self.edge_recs[end.edge as usize].recs()[end.slot].key;
        let s = self.port_s(n, end.edge << 1 | end.w as u32);
        self.port_sign(n, end.at.port as usize) * self.track_laid_at(end.edge, key, s)
    }

    /// T-6551 (review finding 1): whether `(a, b)` in `pp` (pairs between two 2+ pieces) is a co-located fan-in
    /// where 2+ rails of one piece meet each other at the joint in laid offsets (within `LEAD_M`) and lead into the
    /// same track across (as 0.5.0.2 passing tracks under T-6570's double push, island or side).
    fn co_located_fan_in(pp: &[(usize, usize)], laid_pos_m: &[f64], a: usize, b: usize) -> bool {
        let deg_a = pp.iter().filter(|&&(x, _)| x == a).count();
        let deg_b = pp.iter().filter(|&&(_, y)| y == b).count();
        (deg_a == 1 && deg_b >= 2 && pp.iter().filter(|&&(_, y)| y == b).all(|&(x, _)| (laid_pos_m[a] - laid_pos_m[x]).abs() <= crate::track::ends::LEAD_M))
            || (deg_b == 1 && deg_a >= 2 && pp.iter().filter(|&&(x, _)| x == a).all(|&(_, y)| (laid_pos_m[b] - laid_pos_m[y]).abs() <= crate::track::ends::LEAD_M))
    }

    /// T-6551 (R13): for the given joint nodes, compute the `(edge, Tracks)` and `(node, conns)` updates that give
    /// every un-id'd track end an id and its first joins without touching joins between already-placed ends:
    /// - a fresh cut between unequal bundles keeps only aligned rails; a new bundle can fan onto a narrower placed one;
    /// - if fresh tracks sit beside placed tracks on both ports: fresh tracks on the same side of a paired placed
    ///   neighbour join each other in outward order (regardless of platform spacing);
    /// - any remaining fresh non-loose track beside placed tracks joins only a free (unjoined, non-loose) rail across
    ///   within `LEAD_M`, or a lone non-branch single across — never merging into an already-joined track of a 2+ piece.
    pub fn store_joins(&self, nodes: &[u32], added: &std::collections::BTreeSet<(u32, u8)>) -> (Vec<(u32, Tracks)>, Vec<(u32, Vec<(u32, u32)>)>) {
        let mut uniq: Vec<u32> = nodes.iter().copied().filter(|&n| self.node_ok(n) && self.port_count(n) >= 2).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut next = self.next_end;
        let mut edge_map: std::collections::BTreeMap<u32, Tracks> = std::collections::BTreeMap::new();
        // Bare ends never reach the joint pass. All added ends stay loose unless paired below.
        for &(c, key) in added {
            let e = c >> 1;
            let tracks = edge_map.entry(e).or_insert_with(|| self.edge_recs[e as usize].clone());
            let slot = tracks.slot_of(key).unwrap() as usize;
            tracks.recs_mut()[slot].join[(c & 1) as usize] = Join::Loose;
        }
        let mut conns_out: Vec<(u32, Vec<(u32, u32)>)> = vec![];
        for n in uniq {
            let ends = self.node_ends(n);
            let mut conns = self.conns_at(n).to_vec();
            let live = |id| ends.iter().any(|x| x.at.id == id);
            conns.retain(|&(u, v)| live(u) && live(v));
            if ends.iter().all(|x| x.at.id != 0) {
                if conns.len() != self.conns_at(n).len() {
                    conns_out.push((n, conns));
                }
                continue;
            }
            let p = &self.ports_at(n);
            let mut at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
            // Keep added ends out of every fan, side and single rule, even as targets.
            let mut added_here = vec![];
            if !added.is_empty() {
                for (i, x) in ends.iter().enumerate() {
                    let key = self.edge_recs[x.edge as usize].recs()[x.slot].key;
                    if added.contains(&(x.edge << 1 | x.w as u32, key)) {
                        at[i].loose = true;
                        added_here.push(i);
                    }
                }
            }
            let mut ids: Vec<u32> = at.iter().map(|x| x.id).collect();
            let mut fresh = vec![false; ids.len()];
            for (i, id) in ids.iter_mut().enumerate() {
                if *id == 0 {
                    (*id, fresh[i]) = (next, true);
                    next += 1;
                    let x = &ends[i];
                    edge_map
                        .entry(x.edge)
                        .or_insert_with(|| self.edge_recs[x.edge as usize].clone())
                        .recs_mut()[x.slot]
                        .end[x.w] = *id;
                }
            }
            let ranks = auto_rank(p, &at);
            let auto = self.connector(n, p, &at, false);
            let pos_m: Vec<f64> = ends.iter().map(|x| self.end_pos_m(n, x)).collect();
            let mut all_fresh = vec![true; p.n as usize];
            let mut any_fresh = vec![false; p.n as usize];
            for (i, x) in at.iter().enumerate() {
                let q = x.port as usize;
                all_fresh[q] &= fresh[i];
                any_fresh[q] |= fresh[i];
            }
            let free = |idx: usize, cur: &[(u32, u32)]| {
                !at[idx].linked && !cur.iter().any(|&(u, v)| u == ids[idx] || v == ids[idx])
            };
            let nearest = |a: usize, dst: Option<usize>, cur: &[(u32, u32)]| {
                (0..ids.len()).filter(|&b| {
                    let port = at[b].port as usize;
                    let across = match dst {
                        Some(q) => port == q && !at[b].loose,
                        None => p.side[port] != p.side[at[a].port as usize] && ends[a].edge != ends[b].edge
                            && !self.edge_kind[ends[b].edge as usize].is_busway(),
                    };
                    across && free(b, cur)
                }).map(|b| (b, (pos_m[a] - pos_m[b]).abs()))
                    .filter(|&(_, d)| d <= crate::track::ends::LEAD_M)
                    .min_by(|x, y| x.1.total_cmp(&y.1))
            };
            let has_pair = |cur: &[(u32, u32)], a: u32, b: u32| -> bool {
                let pr = pair(a, b);
                cur.contains(&pr)
            };
            // Outward fresh non-loose, non-linked ends beside placed ends on a port: `(neg_anchor, neg_fresh, pos_anchor, pos_fresh)`
            let side_fresh = |port: usize| -> (Option<usize>, Vec<usize>, Option<usize>, Vec<usize>) {
                let on: Vec<usize> = (0..ends.len()).filter(|&i| at[i].port as usize == port).collect();
                let ord: Vec<usize> = order_by_pos(&on, |&i| at[i].pos as f64).into_iter().map(|o| on[o]).collect();
                let first_placed = ord.iter().position(|&i| !fresh[i]);
                let last_placed = ord.iter().rposition(|&i| !fresh[i]);
                let (neg_a, neg_f) = match first_placed {
                    Some(fp) => (
                        Some(ord[fp]),
                        ord[..fp].iter().rev().copied().filter(|&i| fresh[i] && !at[i].loose && !at[i].linked).collect(),
                    ),
                    None => (None, vec![]),
                };
                let (pos_a, pos_f) = match last_placed {
                    Some(lp) => (
                        Some(ord[lp]),
                        ord[lp + 1..].iter().copied().filter(|&i| fresh[i] && !at[i].loose && !at[i].linked).collect(),
                    ),
                    None => (None, vec![]),
                };
                (neg_a, neg_f, pos_a, pos_f)
            };

            let pairs = (0..p.n as usize).flat_map(|pa| (pa + 1..p.n as usize).map(move |pb| (pa, pb)))
                .filter(|&(pa, pb)| p.side[pa] != p.side[pb] && p.end[pa] >> 1 != p.end[pb] >> 1 && (any_fresh[pa] || any_fresh[pb]));
            // Through rails take priority over a free join to any other port, regardless of port order.
            for (pa, pb) in pairs.clone().filter(|&(a, b)| any_fresh[a] && any_fresh[b] && !all_fresh[a] && !all_fresh[b]) {
                let (na_neg, fa_neg, na_pos, fa_pos) = side_fresh(pa);
                let (nb_neg, fb_neg, nb_pos, fb_pos) = side_fresh(pb);
                if let (Some(aa), Some(ab)) = (na_neg, nb_neg) {
                    if has_pair(&conns, ids[aa], ids[ab]) {
                        for (&a, &b) in fa_neg.iter().zip(&fb_neg) {
                            conns.push(pair(ids[a], ids[b]));
                        }
                    }
                }
                if let (Some(aa), Some(ab)) = (na_pos, nb_pos) {
                    if has_pair(&conns, ids[aa], ids[ab]) {
                        for (&a, &b) in fa_pos.iter().zip(&fb_pos) {
                            conns.push(pair(ids[a], ids[b]));
                        }
                    }
                }
            }

            for (pa, pb) in pairs {
                let (na, nb) = (ranks.port_count[pa], ranks.port_count[pb]);
                let cut = all_fresh[pa] && all_fresh[pb] && na >= 2 && nb >= 2 && na != nb;
                if !cut && (all_fresh[pa] || all_fresh[pb]) {
                    // Only new rails can bend into a fan. Keep the window and leave extra placed rails alone.
                    let narrow = na.min(nb) >= 2 && (all_fresh[pa] && na < nb || all_fresh[pb] && nb < na);
                    let window = if narrow { self.pair_window(p, &at, &ranks, pa, pb) } else { None };
                    for a in (0..ids.len()).filter(|&i| at[i].port as usize == pa) {
                        for b in (0..ids.len()).filter(|&i| at[i].port as usize == pb) {
                            if !auto(a, b) {
                                continue;
                            }
                            if let Some(win) = &window {
                                let (wide, thin) = if pa == win.pw { (a, b) } else { (b, a) };
                                if !win.on_window(ranks.non_loose[wide], ranks.non_loose[thin], win.auto_w0) {
                                    continue;
                                }
                            }
                            conns.push(pair(ids[a], ids[b]));
                        }
                    }
                    continue;
                }
                // 2) Remaining fresh non-loose tracks join only a free rail across within `LEAD_M`, or a non-branch single.
                for (p_src, p_dst) in [(pa, pb), (pb, pa)] {
                    if !any_fresh[p_src] {
                        continue;
                    }
                    for a in (0..ids.len()).filter(|&i| at[i].port as usize == p_src && fresh[i] && !at[i].loose && !at[i].linked) {
                        if !free(a, &conns) {
                            continue;
                        }
                        if ranks.port_count[p_dst] == 1 {
                            if let Some(b) = (0..ids.len()).find(|&i| at[i].port as usize == p_dst) {
                                if !at[b].loose && !at[b].linked && self.pair_window(p, &at, &ranks, p_src, p_dst).is_some_and(|w| !w.branch) {
                                    conns.push(pair(ids[a], ids[b]));
                                }
                            }
                        } else if let Some((b, _)) = nearest(a, Some(p_dst), &conns) {
                            conns.push(pair(ids[a], ids[b]));
                        }
                    }
                }
            }
            for a in added_here {
                if !free(a, &conns) { continue; }
                let Some((b, _)) = nearest(a, None, &conns) else { continue };
                conns.push(pair(ids[a], ids[b]));
                for x in [a, b].into_iter().filter(|&i| at[i].loose).map(|i| ends[i]) {
                    edge_map.entry(x.edge).or_insert_with(|| self.edge_recs[x.edge as usize].clone())
                        .recs_mut()[x.slot].join[x.w] = Join::Auto;
                }
            }
            conns.sort_unstable();
            conns.dedup();
            if conns != self.conns_at(n) {
                conns_out.push((n, conns));
            }
        }
        (edge_map.into_iter().collect(), conns_out)
    }

    /// Old cycles need their original Auto joins for turnback placement, but cannot use invalid saved pairs.
    pub(crate) fn drop_cross_pairs(&mut self) -> Vec<u32> {
        let mut changed = vec![];
        for n in 0..self.node_count() as u32 {
            if !self.node_ok(n) || self.port_count(n) < 2 {
                continue;
            }
            let bad = self.off_track_pairs(n);
            if !bad.is_empty() {
                let kept: Vec<(u32, u32)> = self.conns_at(n).iter().copied().filter(|p| !bad.contains(p)).collect();
                self.set_conns(n, kept);
                changed.push(n);
            }
        }
        changed
    }

    /// After `drop_cross_pairs`, store Auto joins and settle non-meeting joins between two 2+ pieces.
    /// Keep meeting joins, pair displaced ends with meeting rails, then keep only saved pairs nearest-first 1-to-1.
    pub fn settle_old_joins(&mut self) -> Vec<u32> {
        self.conns_old = false;
        let mut changed = vec![];
        for n in 0..self.node_count() as u32 {
            if !self.node_ok(n) || self.port_count(n) < 2 {
                continue;
            }
            let mut node_changed = false;
            let mut next = self.next_end;
            if let Some(cv) = self.convert_node(n, &mut next) {
                for (e, tracks) in cv.edges {
                    self.edge_recs[e as usize] = tracks;
                    self.note_ends(e);
                    self.touch.edges.push(e);
                }
                self.touch_node(n);
                self.set_conns(n, cv.conns);
                node_changed = true;
            }
            let p = self.ports_at(n);
            let ends = self.node_ends(n);
            let mut conns = self.conns_at(n).to_vec();
            let pos_m: Vec<f64> = ends.iter().map(|x| self.end_pos_m(n, x)).collect();
            let laid_pos_m: Vec<f64> = ends.iter().map(|x| self.end_laid_pos_m(n, x)).collect();
            let mut port_count = vec![0usize; p.n as usize];
            for e in &ends {
                port_count[e.at.port as usize] += 1;
            }
            let mut conns_edited = false;
            for pa in 0..p.n as usize {
                for pb in pa + 1..p.n as usize {
                    if p.side[pa] == p.side[pb] || (p.end[pa] >> 1) == (p.end[pb] >> 1) || port_count[pa] < 2 || port_count[pb] < 2 {
                        continue;
                    }
                    let mut port_pairs = vec![];
                    for (a, ea) in ends.iter().enumerate().filter(|(_, x)| x.at.port as usize == pa && x.at.id != 0) {
                        for (b, eb) in ends.iter().enumerate().filter(|(_, x)| x.at.port as usize == pb && x.at.id != 0) {
                            if conns.binary_search(&pair(ea.at.id, eb.at.id)).is_ok() {
                                port_pairs.push((a, b));
                            }
                        }
                    }
                    if port_pairs.is_empty() || port_pairs.iter().all(|&(a, b)| (pos_m[a] - pos_m[b]).abs() <= crate::track::ends::LEAD_M) {
                        continue;
                    }
                    let old_set: std::collections::HashSet<(u32, u32)> = port_pairs.iter().map(|&(a, b)| pair(ends[a].at.id, ends[b].at.id)).collect();
                    conns.retain(|pr| !old_set.contains(pr));

                    let mut kept: Vec<(usize, usize)> = vec![];
                    let mut used_a = vec![false; ends.len()];
                    let mut used_b = vec![false; ends.len()];
                    let mut had_non_meeting_a = vec![false; ends.len()];
                    let mut had_non_meeting_b = vec![false; ends.len()];
                    // 1) A join whose rails meet within `LEAD_M`, or a co-located fan-in (2+ rails meeting each other
                    // into one track, e.g. 0.5.0.2 passing tracks under T-6570's double push), stays.
                    for &(a, b) in &port_pairs {
                        // A hand-linked continuation (including a crossover host) cannot be paired by
                        // proximity. Keep its one-to-one connection even where the drawing needs a lead.
                        let linked = (ends[a].at.linked || ends[b].at.linked)
                            && port_pairs.iter().all(|&(x, y)| (x == a) == (y == b));
                        if linked || (pos_m[a] - pos_m[b]).abs() <= crate::track::ends::LEAD_M || Self::co_located_fan_in(&port_pairs, &laid_pos_m, a, b) {
                            kept.push((a, b));
                            used_a[a] = true;
                            used_b[b] = true;
                        } else {
                            had_non_meeting_a[a] = true;
                            had_non_meeting_b[b] = true;
                        }
                    }
                    // 2) An end whose join didn't meet takes the non-loose rail that meets it within `LEAD_M`.
                    let mut meet_cands = vec![];
                    for a in (0..ends.len()).filter(|&i| ends[i].at.port as usize == pa && !used_a[i] && !ends[i].at.loose && !ends[i].at.linked) {
                        for b in (0..ends.len()).filter(|&i| ends[i].at.port as usize == pb && !used_b[i] && !ends[i].at.loose && !ends[i].at.linked) {
                            if (had_non_meeting_a[a] || had_non_meeting_b[b]) && (pos_m[a] - pos_m[b]).abs() <= crate::track::ends::LEAD_M {
                                meet_cands.push((a, b, (pos_m[a] - pos_m[b]).abs()));
                            }
                        }
                    }
                    meet_cands.sort_by(|x, y| x.2.total_cmp(&y.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));
                    for (a, b, _) in meet_cands {
                        if !used_a[a] && !used_b[b] {
                            kept.push((a, b));
                            used_a[a] = true;
                            used_b[b] = true;
                        }
                    }
                    // 3) The rest go nearest first, one join an end, non-crossing; extra merges are dropped.
                    let mut rest_cands = vec![];
                    for a in (0..ends.len()).filter(|&i| had_non_meeting_a[i] && !used_a[i] && !ends[i].at.loose && !ends[i].at.linked) {
                        for b in (0..ends.len()).filter(|&i| had_non_meeting_b[i] && !used_b[i] && !ends[i].at.loose && !ends[i].at.linked) {
                            if old_set.contains(&pair(ends[a].at.id, ends[b].at.id)) {
                                rest_cands.push((a, b, (pos_m[a] - pos_m[b]).abs()));
                            }
                        }
                    }
                    rest_cands.sort_by(|x, y| x.2.total_cmp(&y.2).then(x.0.cmp(&y.0)).then(x.1.cmp(&y.1)));
                    for (a, b, _) in rest_cands {
                        if !used_a[a] && !used_b[b] {
                            let crosses = kept.iter().any(|&(ka, kb)| {
                                a != ka && b != kb && (ends[a].at.pos < ends[ka].at.pos) != (ends[b].at.pos < ends[kb].at.pos)
                            });
                            if !crosses {
                                kept.push((a, b));
                                used_a[a] = true;
                                used_b[b] = true;
                            }
                        }
                    }
                    for (a, b) in kept {
                        conns.push(pair(ends[a].at.id, ends[b].at.id));
                    }
                    conns.sort_unstable();
                    conns.dedup();
                    conns_edited = true;
                }
            }
            if conns_edited && conns != self.conns_at(n) {
                self.set_conns(n, conns);
                node_changed = true;
            }
            if node_changed {
                changed.push(n);
            }
        }
        changed
    }

    /// What converting node `n` would change, from `next` on for new ids (raised past those it takes), or none where
    /// every end there has an id already or the node has under two ends. Every end gets an id; the pairs are the
    /// ones the node has plus what `Auto` connects across it, ways ignored (a pair with no move today is kept, or a
    /// later Reverse would cut the junction).
    pub fn convert_node(&self, n: u32, next: &mut u32) -> Option<Conversion> {
        if !self.node_ok(n) || self.port_count(n) < 2 {
            return None;
        }
        let ends = self.node_ends(n);
        if ends.iter().all(|x| x.at.id != 0) {
            return None;
        }
        let p = self.ports_at(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let auto = self.connector(n, &p, &at, false);
        let mut ids: Vec<u32> = at.iter().map(|x| x.id).collect();
        let mut fresh = vec![false; ids.len()];
        for (i, id) in ids.iter_mut().enumerate() {
            if *id == 0 {
                (*id, fresh[i]) = (*next, true);
                *next += 1;
            }
        }
        let mut conns: Vec<(u32, u32)> = self.conns_at(n).to_vec();
        for a in 0..ids.len() {
            for b in a + 1..ids.len() {
                if (fresh[a] || fresh[b]) && auto(a, b) {
                    conns.push(pair(ids[a], ids[b]));
                }
            }
        }
        conns.sort_unstable();
        conns.dedup();
        let mut edges: Vec<(u32, Tracks)> = vec![];
        for (i, x) in ends.iter().enumerate().filter(|(i, _)| fresh[*i]) {
            if edges.last().map(|l| l.0) != Some(x.edge) {
                edges.push((x.edge, self.edge_recs[x.edge as usize].clone()));
            }
            edges.last_mut().unwrap().1.recs_mut()[x.slot].end[x.w] = ids[i];
        }
        Some(Conversion { edges, conns })
    }

    /// T-7360: before legacy end easing (`store_missing_ends`), at a 3-port split where one double meets two
    /// one-way singles on the opposite side and each single can run onto a distinct track of the double, store
    /// end ids and those two 1-to-1 pairs so the double keeps its spacing and each single eases onto its own track.
    pub(crate) fn store_split_pairs(&mut self) -> bool {
        let mut any = false;
        for n in 0..self.node_count() as u32 {
            if !self.node_ok(n) || self.port_count(n) != 3 || !self.conns_at(n).is_empty() {
                continue;
            }
            let p = self.ports_at(n);
            let ends = self.node_ends(n);
            if ends.len() != 4 || ends.iter().any(|x| x.at.id != 0 || x.at.loose || x.at.linked) {
                continue;
            }
            let s0_ports: Vec<usize> = (0..3).filter(|&k| p.side[k] == 0).collect();
            let s1_ports: Vec<usize> = (0..3).filter(|&k| p.side[k] == 1).collect();
            let (pd, ps0, ps1) = match (s0_ports.as_slice(), s1_ports.as_slice()) {
                (&[d], &[a, b]) | (&[a, b], &[d]) => (d, a, b),
                _ => continue,
            };
            let (d_edge, d_w) = (p.end[pd] >> 1, (p.end[pd] & 1) as usize);
            let (s0_edge, s1_edge) = (p.end[ps0] >> 1, p.end[ps1] >> 1);
            if d_edge == s0_edge || d_edge == s1_edge || s0_edge == s1_edge {
                continue;
            }
            if !self.edge_ok(d_edge)
                || !self.edge_ok(s0_edge)
                || !self.edge_ok(s1_edge)
                || self.edge_kind[d_edge as usize].is_busway()
                || self.edge_kind[s0_edge as usize].is_busway()
                || self.edge_kind[s1_edge as usize].is_busway()
                || self.edge_tracks[d_edge as usize] != 2
                || self.edge_tracks[s0_edge as usize] != 1
                || self.edge_tracks[s1_edge as usize] != 1
            {
                continue;
            }
            let Some(&s0) = ends.iter().find(|x| x.at.port as usize == ps0) else { continue };
            let Some(&s1) = ends.iter().find(|x| x.at.port as usize == ps1) else { continue };
            let (w0, w1) = (self.edge_way(s0.edge), self.edge_way(s1.edge));
            if !matches!(w0, 1 | 2) || !matches!(w1, 1 | 2) {
                continue;
            }
            let ways = self.slot_ways(d_edge);
            if ways.len() != 2 {
                continue;
            }
            let only_slot = |s: NodeEnd, w: u8| -> Option<usize> {
                let leaves = (w == 1) == (s.w == 0);
                let mut found = None;
                for (slot, &sw) in ways.iter().enumerate() {
                    if crate::track::ways::fits_single(leaves, d_w, sw) {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(slot);
                    }
                }
                found
            };
            let (Some(slot0), Some(slot1)) = (only_slot(s0, w0), only_slot(s1, w1)) else { continue };
            if slot0 == slot1 {
                continue;
            }
            let id_d0 = self.next_end;
            let id_d1 = self.next_end + 1;
            let id_s0 = self.next_end + 2;
            let id_s1 = self.next_end + 3;
            self.next_end += 4;
            let d_ids = [id_d0, id_d1];
            {
                let recs = self.edge_recs[d_edge as usize].recs_mut();
                recs[0].end[d_w] = id_d0;
                recs[1].end[d_w] = id_d1;
            }
            self.edge_recs[s0.edge as usize].recs_mut()[s0.slot].end[s0.w] = id_s0;
            self.edge_recs[s1.edge as usize].recs_mut()[s1.slot].end[s1.w] = id_s1;
            for e in [d_edge, s0.edge, s1.edge] {
                self.note_ends(e);
                self.touch.edges.push(e);
            }
            self.touch_node(n);
            let mut conns = vec![pair(id_s0, d_ids[slot0]), pair(id_s1, d_ids[slot1])];
            conns.sort_unstable();
            self.set_conns(n, conns);
            self.split_pair_ends.push((n, id_s0));
            self.split_pair_ends.push((n, id_s1));
            any = true;
        }
        any
    }

    /// T-7360: mark single ends paired by `store_split_pairs` as `Join::Link` after load repairs finish, so
    /// switching a converted single back to "Use automatic way" keeps its paired track's one-way direction.
    pub(crate) fn link_split_pairs(&mut self) -> bool {
        let mut any = false;
        for (n, id) in std::mem::take(&mut self.split_pair_ends) {
            if !self.node_ok(n) {
                continue;
            }
            if let Some(x) = self.node_ends(n).into_iter().find(|x| x.at.id == id && self.edge_tracks[x.edge as usize] == 1 && !x.at.loose && !x.at.linked) {
                self.edge_recs[x.edge as usize].set_join(x.w, Join::Link);
                self.touch.edges.push(x.edge);
                self.touch_node(n);
                any = true;
            }
        }
        any
    }

    pub(crate) fn adjacent_pick(at: usize, second: Option<usize>) -> Option<usize> {
        second.filter(|&i| at.abs_diff(i) == 1)
    }

    /// Indices run left to right looking along the stroke, including at the start of a piece.
    pub(crate) fn clicked_window(&self, n: usize, k: usize, at: usize, second: Option<usize>, lean: f64) -> std::ops::Range<usize> {
        let width = k.min(n);
        let left = second.map_or_else(|| preferred_side(lean, self.right_hand) > 0.0, |i| i < at);
        let before = if left { width / 2 } else { (width - 1) / 2 };
        let start = at.saturating_sub(before).min(n - width);
        start..start + width
    }

    fn end_dot(&self, n: u32, e: u32, w: usize, th: f64) -> f64 {
        self.bearing_at(n, 2 * e + w as u32).map_or(1.0, |h| (h - th).cos())
    }

    pub(in crate::track) fn clicked_end(&self, n: u32, th: f64, pk: crate::track::wasm::TrackPick) -> Option<(u32, usize, usize)> {
        if !self.edge_ok(pk.piece) { return None; }
        let end = (0..=1).filter(|&w| self.end_node(pk.piece, w) == n || self.host_at(n, pk.piece).is_some() && self.end_dot(n, pk.piece, w as usize, th) <= 0.0)
            .min_by_key(|&w| w != u32::from(pk.chainage > self.edge_len[pk.piece as usize] * 0.5))? as usize;
        let slot = self.edge_recs[pk.piece as usize].slot_of(pk.key)? as usize;
        let dot = |e, w| self.end_dot(n, e, w, th);
        if dot(pk.piece, end) <= 0.0 {
            Some((pk.piece, end, slot))
        } else {
            self.joined_ends(pk.piece, end, slot).into_iter()
                .filter(|&(e, w, _)| dot(e, w) <= 0.0)
                .min_by(|a, b| dot(a.0, a.1).total_cmp(&dot(b.0, b.1)))
        }
    }

    /// At a joint the pointer can name the outgoing piece. Follow its actual connection before
    /// choosing neighbours so another branch cannot take the click by being closer in space.
    pub(in crate::track) fn clicked_ends(&self, n: u32, th: f64, k: usize, pk: crate::track::wasm::TrackPick, lean: f64) -> Option<BundlePick> {
        if !self.node_ok(n) || k == 0 { return None; }
        let p = &self.ports_at(n);
        let (edge, w, slot) = self.clicked_end(n, th, pk)?;
        let loose = self.host_at(n, edge).is_none() && self.unconnected_end(edge, w, slot);
        let fits = !loose && k <= self.edge_recs[edge as usize].n() as usize;
        let ports: Vec<_> = p.ends().iter().enumerate().filter_map(|(j, &c)| {
            let (e, end) = (c >> 1, (c & 1) as usize);
            ((e == edge && end == w) || (!fits && self.end_dot(n, e, end, th) <= 0.0 && !self.is_crossover_port(n, p, j))).then_some(j)
        }).collect();
        let list = self.ordered_ends(n, th, &ports);
        let at = list.iter().position(|x| (x.edge, x.w, x.slot) == (edge, w, slot))?;
        let free = |x: &PickedEnd| self.host_at(n, x.edge).is_none() && self.unconnected_end(x.edge, x.w, x.slot);
        let (mut lo, mut hi) = (at, at + 1);
        if loose {
            while lo > 0 && at - lo < k - 1 && free(&list[lo - 1]) { lo -= 1; }
            while hi < list.len() && hi - at < k && free(&list[hi]) { hi += 1; }
        } else {
            (lo, hi) = (0, list.len());
        }
        let run = &list[lo..hi];
        let second = pk.key2.and_then(|key| run.iter().position(|x| x.edge == pk.piece && self.edge_recs[x.edge as usize].recs()[x.slot].key == key));
        let second = Self::adjacent_pick(at - lo, second);
        let chosen = &run[self.clicked_window(run.len(), k, at - lo, second, lean)];
        let pad = (k - chosen.len()) / 2;
        let slots = (0..k).map(|i| chosen[i.saturating_sub(pad).min(chosen.len() - 1)]).collect();
        Some(BundlePick { slots })
    }

    /// Compiled positions order different pieces even when their offsets coincide.
    fn ordered_ends(&self, n: u32, th: f64, across: &[usize]) -> Vec<PickedEnd> {
        let p = &self.ports_at(n);
        let sign = if (th - self.node_heading[n as usize]).cos() >= 0.0 { 1.0 } else { -1.0 };
        let mut list = vec![];
        for te in &self.node_compiled(n).ends {
            let j = self.end_at(n, te).port as usize;
            if !across.contains(&j) { continue; }
            let (edge, w) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
            let key = self.track(te.track).key;
            let Some(slot) = self.edge_recs[edge as usize].slot_of(key) else { continue };
            let off = self.track_off_at(edge, key, self.port_s(n, p.end[j]));
            let place = if w == 1 { off } else { -off };
            list.push((te.pos * sign, PickedEnd { edge, w, slot: slot as usize, place }));
        }
        list.sort_by(|a, b| b.0.total_cmp(&a.0));
        list.into_iter().map(|(_, x)| x).collect()
    }

    /// Without a named track, prefer free tracks and break ties toward the stroke.
    /// Clearance also needs to inspect an entire narrower piece before widening.
    pub fn bundle_pick(&self, n: u32, th: f64, k: usize, lean: f64, include_whole: bool) -> Option<BundlePick> {
        if !self.node_ok(n) || k == 0 {
            return None;
        }
        let p = self.ports_at(n);
        let across: Vec<usize> = (0..p.n as usize)
            .filter(|&j| !self.is_crossover_port(n, &p, j) && self.bearing_at(n, p.end[j]).is_some_and(|h| (h - th).cos() < 0.0))
            .collect();
        if across.len() >= 2 {
            // T-6081: loose (one-sided) node with route arriving from its empty side — treat every piece across as one
            // ordered list of track ends using compiled lateral position; window choice uses identity in this ordering,
            // never drawn `place` (`place` is kept only for end targets and preview dots).
            if k < 2 || !self.one_sided(n) || (0..p.n as usize).any(|j| !self.is_crossover_port(n, &p, j) && !across.contains(&j)) {
                return None;
            }
            let list = self.ordered_ends(n, th, &across);
            let m = list.len();
            if m < k { return None; }
            let target_mid = (m as f64 - 1.0) * 0.5;
            let mut wins: Vec<usize> = (0..=m - k).collect();
            // Index 0 is leftmost looking along `th`, so leaning left (`prefer > 0`) prefers smaller window indices.
            let prefer = preferred_side(lean, self.right_hand);
            let win_mid = |w0: usize| w0 as f64 + (k as f64 - 1.0) * 0.5;
            wins.sort_by(|&a, &b| {
                let (da, db) = ((win_mid(a) - target_mid).abs(), (win_mid(b) - target_mid).abs());
                if (da - db).abs() < 1e-6 { ((a as f64) * prefer).total_cmp(&((b as f64) * prefer)) } else { da.total_cmp(&db) }
            });
            let w0 = wins[0];
            return Some(BundlePick { slots: list[w0..w0 + k].to_vec() });
        }
        let [j] = across[..] else { return None };
        let (e, w) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
        let count = self.edge_recs[e as usize].n() as usize;
        if count <= k && !include_whole {
            return None;
        }
        // each track's place left of the node looking along `th`: the piece runs a to b along `th` at its end b
        let recs = self.edge_recs[e as usize].recs();
        let s_end = self.port_s(n, p.end[j]);
        let mut place = vec![0.0f64; count];
        for t in self.piece_tracks(e) {
            let tr = self.track(t);
            if let Some(s) = recs.iter().position(|q| q.key == tr.key) {
                let off = self.track_off_at(e, tr.key, s_end);
                place[s] = if w == 1 { off } else { -off };
            }
        }
        let make_pick = |cand: Vec<usize>| BundlePick {
            slots: cand.into_iter().map(|slot| PickedEnd { edge: e, w, slot, place: place[slot] }).collect(),
        };
        if count <= k {
            return Some(make_pick((0..count).collect()));
        }
        let ends = self.node_ends(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, &p, &at, true);
        let mut free = vec![true; count];
        for (x, end) in ends.iter().enumerate().filter(|(_, x)| x.at.port as usize == j) {
            free[end.slot] = !(0..ends.len()).any(|y| connect(x, y));
        }
        let some_free = free.iter().filter(|&&f| f).count() >= k;
        let prefer = preferred_side(lean, self.right_hand);
        if k >= 2 {
            // Pick the nearest contiguous run of `k` adjacent tracks (all-free runs first).
            let all_free: Vec<usize> = (0..=count - k).filter(|&w0| (w0..w0 + k).all(|s| free[s])).collect();
            let mut wins: Vec<usize> = if all_free.is_empty() { (0..=count - k).collect() } else { all_free };
            let mid = |w0: usize| (place[w0] + place[w0 + k - 1]) * 0.5;
            wins.sort_by(|&a, &b| {
                let (da, db) = (mid(a).abs(), mid(b).abs());
                if (da - db).abs() < 1e-3 { (mid(b) * prefer).total_cmp(&(mid(a) * prefer)) } else { da.total_cmp(&db) }
            });
            let w0 = wins[0];
            let mut cand: Vec<usize> = (w0..w0 + k).collect();
            cand.sort_by(|&a, &b| place[b].total_cmp(&place[a]));
            return Some(make_pick(cand));
        }
        let mut cand: Vec<usize> = (0..count).filter(|&s| free[s] || !some_free).collect();
        if !some_free {
            cand.sort_by(|&a, &b| (place[b] * prefer).total_cmp(&(place[a] * prefer)));
        } else {
            cand.sort_by(|&a, &b| {
                let (da, db) = (place[a].abs(), place[b].abs());
                if (da - db).abs() < 1e-3 { (place[b] * prefer).total_cmp(&(place[a] * prefer)) } else { da.total_cmp(&db) }
            });
        }
        cand.truncate(1);
        Some(make_pick(cand))
    }

    /// T-4993, T-6080: when a piece of `k` tracks (3 or more, end `drawn_w` at `n`) is drawn out of node `n` along
    /// heading `th` and the one piece across has fewer tracks, its active tracks carry on into the drawn tracks nearest
    /// them (centred on theirs, left to right, ties toward `lean`, else running side), and each outer drawn track pairs
    /// with the nearest track across by place alone (ways follow joins, never the reverse).
    pub fn bundle_widen(&self, n: u32, th: f64, k: usize, _drawn_w: usize, lean: f64) -> Option<BundleWiden> {
        if !self.node_ok(n) || k < 3 {
            return None;
        }
        let p = self.ports_at(n);
        let out = |c| self.bearing_at(n, c);
        let across: Vec<usize> = (0..p.n as usize).filter(|&j| out(p.end[j]).is_some_and(|h| (h - th).cos() < 0.0)).collect();
        let [j] = across[..] else { return None };
        let (e, w) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
        let recs = self.edge_recs[e as usize].recs();
        let count = recs.len();
        if count == 0 || count >= k {
            return None;
        }
        let s_end = self.port_s(n, p.end[j]);
        let mut place = vec![0.0f64; count];
        for t in self.piece_tracks(e) {
            let tr = self.track(t);
            if let Some(s) = recs.iter().position(|q| q.key == tr.key) {
                let off = self.track_off_at(e, tr.key, s_end);
                place[s] = if w == 1 { off } else { -off };
            }
        }
        struct Their {
            slot: usize,
            place: f64,
        }
        let host = self.host_at(n, e);
        let mut theirs: Vec<Their> = (0..count)
            .filter(|&s| recs[s].port_join(host, w) != Join::Loose)
            .map(|s| Their { slot: s, place: place[s] })
            .collect();
        if theirs.is_empty() {
            return None;
        }
        theirs.sort_by(|a, b| b.place.total_cmp(&a.place));
        let drawn_place: Vec<f64> = (0..k).map(|i| ((k as f64 - 1.0) / 2.0 - i as f64) * TRACK_PITCH_M).collect();
        let their_places: Vec<f64> = theirs.iter().map(|t| t.place).collect();
        let prefer = preferred_side(lean, self.right_hand);
        let pairs = fan_pairs(&drawn_place, &their_places, prefer)
            .into_iter()
            .map(|(di, ti)| (di, theirs[ti].slot))
            .collect();
        Some(BundleWiden { edge: e, w, pairs })
    }

    /// For a one-piece loose end at node `n`, its tracks' slots grouped by end place (within `MEET_M`),
    /// left to right looking out of the piece.
    pub fn end_places(&self, n: u32) -> Vec<(f64, Vec<usize>)> {
        if !self.node_ok(n) || self.port_count(n) != 1 {
            return vec![];
        }
        let c = self.ports_at(n).ends()[0];
        let (e, w) = (c >> 1, (c & 1) as usize);
        let recs = self.edge_recs[e as usize].recs();
        let s_end = self.port_s(n, c);
        let mut tracks: Vec<(f64, usize)> = self
            .piece_tracks(e)
            .filter_map(|t| {
                let tr = self.track(t);
                let slot = recs.iter().position(|q| q.key == tr.key)?;
                let off = self.track_off_at(e, tr.key, s_end);
                Some((if w == 1 { off } else { -off }, slot))
            })
            .collect();
        tracks.sort_by(|a, b| {
            b.0.total_cmp(&a.0).then_with(|| if w == 1 { a.1.cmp(&b.1) } else { b.1.cmp(&a.1) })
        });
        group_by_place(tracks)
    }

    /// T-4913: node `n`'s track ends as compiled, each with its piece, slot and piece end (0 a, 1 b); `drawn` the pieces
    /// an edit lays.
    pub fn meet_ends(&self, n: u32, drawn: &[u32]) -> Vec<(MeetEnd, u32, usize, usize)> {
        let p = &self.ports_at(n);
        self.node_compiled(n)
            .ends
            .iter()
            .map(|x| {
                let end = self.end_at(n, x);
                let j = end.port as usize;
                let c = p.end[j];
                let (e, w) = (c >> 1, (c & 1) as usize);
                let tr = self.track(x.track);
                let slot = self.edge_recs[e as usize].slot_of(tr.key).map_or(0, |s| s as usize);
                let onto = self.linked_onto(n, p, j).is_some();
                let at = MeetEnd { id: end.id, port: end.port, side: p.side[j], pos: x.pos as f64, arrive: x.arrive, leave: x.leave, loose: end.loose, drawn: drawn.contains(&e), onto };
                (at, e, slot, w)
            })
            .collect()
    }

    /// The node each track end id sits at, from the records alone (a network not derived, as a decode leaves it, has no
    /// ports to read them from).
    pub fn end_nodes(&self) -> std::collections::HashMap<u32, u32> {
        let mut at = std::collections::HashMap::new();
        for e in (0..self.edge_count() as u32).filter(|&e| self.edge_ok(e)) {
            for b in self.edge_recs[e as usize].blueprint_nodes() {
                at.extend(b.ids().map(|id| (id, b.node)));
            }
            for t in self.edge_recs[e as usize].recs() {
                for w in 0..2 {
                    if t.end[w] != 0 {
                        at.insert(t.end[w], self.end_node(e, w as u32));
                    }
                }
            }
        }
        at
    }

    /// The pairs of node `n` whose ends both still sit there (`end_nodes`), as a save writes them.
    pub fn live_conns(&self, n: u32, at: &std::collections::HashMap<u32, u32>) -> Vec<(u32, u32)> {
        if !self.node_ok(n) {
            return vec![];
        }
        self.conns_at(n).iter().copied().filter(|(a, b)| at.get(a) == Some(&n) && at.get(b) == Some(&n)).collect()
    }

    /// T-4067 / T-7326: the track ends across node `n` from track `slot` of edge end `c` (`edge << 1 | end`) that `n`
    /// pairs it with, as `(edge << 1 | end, slot)`, from the records alone (`n` may be a blueprint node on `c >> 1`).
    pub fn linked_ends_at(&self, n: u32, c: u32, slot: usize) -> Vec<(u32, usize)> {
        let (e, w) = (c >> 1, (c & 1) as usize);
        let Some(key) = self.edge_ok(e).then(|| self.edge_recs[e as usize].recs().get(slot).map(|t| t.key)).flatten() else { return vec![] };
        let id = self.end_id_at(n, e, key, w);
        let p = &self.ports_at(n);
        let Some(mine) = p.find(e, w as u32) else { return vec![] };
        let mut out: Vec<(u32, usize)> = if id != 0 {
            let others: Vec<u32> = self.conns_at(n).iter().filter_map(|&(a, b)| (a == id).then_some(b).or((b == id).then_some(a))).collect();
            // (across the node: a pair between ends of one side, which no move runs through, is no partner)
            self.node_ends(n)
                .into_iter()
                .filter(|x| others.contains(&x.at.id) && p.side[x.at.port as usize] != p.side[mine])
                .map(|x| (x.edge << 1 | x.w as u32, x.slot))
                .collect()
        } else {
            vec![]
        };
        if self.host_at(n, e).is_some() {
            let opp = e << 1 | (1 - w as u32);
            if !out.contains(&(opp, slot)) {
                out.push((opp, slot));
            }
        }
        out
    }

    /// T-4067: the track ends across the node from track `slot` of edge end `c` (`edge << 1 | end`) that its node pairs it
    /// with, as (their edge end, slot), from the records alone.
    pub fn linked_ends(&self, c: u32, slot: usize) -> Vec<(u32, usize)> {
        let (e, w) = (c >> 1, c & 1);
        if !self.edge_ok(e) {
            return vec![];
        }
        self.linked_ends_at(self.end_node(e, w), c, slot)
    }

    /// The piece across plain joint `node` from piece `e` (T-244, T-1964): only `e` and one other piece end there, one on
    /// each side, with no station, the other not a loop. That piece and which of its ends is at `node`.
    pub fn plain_joint_other(&self, node: u32, e: u32) -> Option<(u32, u32)> {
        let p = &self.ports_at(node);
        if p.n != 2 || self.platform_len(node) > 0 || p.side[0] == p.side[1] {
            return None;
        }
        let (o, which) = p.ends().iter().map(|&c| (c >> 1, c & 1)).find(|&(o, _)| o != e)?;
        (self.end_node(o, 1 - which) != node).then_some((o, which))
    }

    /// T-4826, T-6551: the slot of piece `o` (its end `which` at a joint) that track `slot` of piece `e` (its end
    /// `end` there) carries on onto: where both sides have stored end ids, the unique slot on `o` paired with it in
    /// `node_conns` (so shifted joints follow their stored joins); otherwise the slot-to-slot fallback. None where it
    /// has zero or multiple partners on `o`.
    pub fn joint_slot(&self, e: u32, end: usize, o: u32, which: usize, slot: usize) -> Option<usize> {
        let (mine, theirs) = (self.edge_recs[e as usize].recs(), self.edge_recs[o as usize].recs());
        let m = mine.len();
        if theirs.len() != m || slot >= m {
            return None;
        }
        let pairs = self.conns_at(self.end_node(e, end as u32));
        let x = mine[slot].end[end];
        if x != 0 && theirs.iter().all(|t| t.end[which] != 0) {
            let mut hit = None;
            for (i, t) in theirs.iter().enumerate() {
                let y = t.end[which];
                if pairs.contains(&(x.min(y), x.max(y))) {
                    if hit.is_some() {
                        return None;
                    }
                    hit = Some(i);
                }
            }
            return hit;
        }
        // Unconverted fallback (pre-T-6551 sketches/saves): slot to slot.
        Some(if end == which { m - 1 - slot } else { slot })
    }

    /// T-5914: the slot of edge end `c_to` at node `n` that track `slot` of edge end `c_from` carries on onto.
    /// Uses `joint_slot` when both pieces have the same track count; otherwise among connected partners on `c_to`
    /// (`connector`, so converted pairs and unconverted `Auto` joints both work), takes first one running away from `n`,
    /// else the first.
    pub fn home_mate(&self, n: u32, c_from: u32, slot: usize, c_to: u32) -> Option<usize> {
        let (ef, wf) = (c_from >> 1, (c_from & 1) as usize);
        let (et, wt) = (c_to >> 1, (c_to & 1) as usize);
        if !self.edge_ok(ef) || !self.edge_ok(et)
            || self.end_node(ef, wf as u32) != n
            || self.end_node(et, wt as u32) != n
        {
            return None;
        }
        if self.edge_recs[ef as usize].recs().len() == self.edge_recs[et as usize].recs().len() {
            self.joint_slot(ef, wf, et, wt, slot)
        } else {
            let p = &self.ports_at(n);
            let ends = self.node_ends(n);
            let mine = ends.iter().position(|x| x.edge == ef && x.w == wf && x.slot == slot)?;
            let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
            let connect = self.connector(n, p, &at, true);
            let away = if wt == 0 { WAY_AB } else { WAY_BA };
            let ways = self.slot_ways(et);
            let mut first = None;
            for (y, x) in ends.iter().enumerate() {
                if x.edge != et || x.w != wt || !connect(mine, y) {
                    continue;
                }
                if first.is_none() {
                    first = Some(x.slot);
                }
                if ways.get(x.slot).is_some_and(|&w| w & away != 0) {
                    return Some(x.slot);
                }
            }
            first
        }
    }

    /// Every pair of track ends `(a, b)` across node `n` that its `connector` joins (`(piece, end, slot)` each,
    /// `end`: 0 a, 1 b), each pair once in `node_ends(n)` order.
    pub fn joined_at(&self, n: u32) -> Vec<((u32, usize, usize), (u32, usize, usize))> {
        if !self.node_ok(n) || self.port_count(n) < 2 {
            return vec![];
        }
        let p = &self.ports_at(n);
        let ends = self.node_ends(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, p, &at, true);
        let mut out = vec![];
        for i in 0..ends.len() {
            let a = ends[i];
            if self.end_node(a.edge, 1 - a.w as u32) == n {
                continue;
            }
            for j in i + 1..ends.len() {
                let b = ends[j];
                if a.edge == b.edge || self.end_node(b.edge, 1 - b.w as u32) == n {
                    continue;
                }
                if connect(i, j) {
                    out.push(((a.edge, a.w, a.slot), (b.edge, b.w, b.slot)));
                }
            }
        }
        out
    }

    /// T-6135: every track end across the node from track `slot` of piece `e` (its end `end`, 0 a, 1 b) that the node's
    /// `connector` joins to it (converted pairs and unconverted `Auto` joints alike; no 1-to-1 test).
    pub fn joined_ends(&self, e: u32, end: usize, slot: usize) -> Vec<(u32, usize, usize)> {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return vec![];
        }
        let n = self.end_node(e, end as u32);
        let me = (e, end, slot);
        self.joined_at(n)
            .into_iter()
            .filter_map(|(a, b)| if a == me { Some(b) } else if b == me { Some(a) } else { None })
            .collect()
    }

    /// T-5169: whether track `slot` of piece `e` (its end `end`, 0 a, 1 b) connects to any track across the node there
    /// (`connector`). False at a dead end, a loose end, or a track with no saved partner across a converted node.
    pub fn has_track_partner(&self, e: u32, end: usize, slot: usize) -> bool {
        self.with_track_links(e, end, slot, SkipXo::None, |ends, mine, linked| (0..ends.len()).any(|y| linked(mine, y)))
    }

    fn with_track_links<T: Default>(
        &self, e: u32, end: usize, slot: usize, skip_xo: SkipXo<'_>,
        read: impl FnOnce(&[NodeEnd], usize, &dyn Fn(usize, usize) -> bool) -> T,
    ) -> T {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return T::default();
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.port_count(n) < 2 {
            return T::default();
        }
        let ends = self.node_ends(n);
        let Some(mine) = ends.iter().position(|x| x.edge == e && x.w == end && x.slot == slot) else {
            return T::default();
        };
        let p = self.ports_at(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, &p, &at, true);
        read(&ends, mine, &|a, b| {
            !(ends[b].edge != e && skip_xo.skips(self, ends[b].edge)) && connect(a, b)
        })
    }

    pub fn tracks_into(&self, e: u32, end: usize, slot: usize) -> Vec<(u32, usize, usize)> {
        if !self.edge_ok(e) || self.platform_len(self.end_node(e, end as u32)) > 0 {
            return vec![];
        }
        self.with_track_links(e, end, slot, SkipXo::All, |ends, mine, linked| {
            ends.iter().enumerate().filter(|(y, _)| linked(mine, *y)).map(|(_, x)| (x.edge, x.w, x.slot)).collect()
        })
    }

    fn track_partner_inner(&self, e: u32, end: usize, slot: usize, skip_xo: SkipXo<'_>) -> Option<(u32, usize, usize)> {
        self.with_track_links(e, end, slot, skip_xo, |ends, mine, linked| {
            let mut partners = (0..ends.len()).filter(|&y| linked(mine, y));
            let other = partners.next()?;
            // A trailing merge onto the partner is also a turnout on this track.
            if partners.next().is_some() || (0..ends.len()).any(|z| z != mine && linked(other, z)) {
                return None;
            }
            let x = ends[other];
            if x.edge == e || self.end_node(x.edge, 1 - x.w as u32) == self.end_node(e, end as u32) {
                return None;
            }
            Some((x.edge, x.w, x.slot))
        })
    }

    /// T-5169: where track `slot` of piece `e` (its end `end`, 0 a, 1 b) carries on across the node there onto a single
    /// mutual partner on the opposite side, read from the node's saved track-to-track connections (or `Auto`'s rule where
    /// an end has no id). Does not stop at a station at the node (`track_on` does).
    pub fn track_partner(&self, e: u32, end: usize, slot: usize) -> Option<(u32, usize, usize)> {
        self.track_partner_inner(e, end, slot, SkipXo::None)
    }

    /// Like `track_partner`, ignoring crossover singles (`is_crossover_single`) at the node, so a turnback walk
    /// starting at a station node uses the same pairing as `track_on_past_crossover`.
    pub(in crate::track) fn track_partner_past_crossover(&self, e: u32, end: usize, slot: usize) -> Option<(u32, usize, usize)> {
        self.track_partner_inner(e, end, slot, SkipXo::All)
    }

    /// Like `track_on`, ignoring only the crossover singles in `gone`.
    pub(super) fn track_on_skip(&self, e: u32, end: usize, slot: usize, gone: &[u32]) -> Option<(u32, usize, usize)> {
        if gone.is_empty() {
            return self.track_on(e, end, slot);
        }
        if !self.edge_ok(e) {
            return None;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.platform_len(n) > 0 {
            return None;
        }
        self.track_partner_inner(e, end, slot, SkipXo::Only(gone))
    }

    /// T-6080 / T-6188 (R68): the one partner across `(e, end, slot)` that a newly laid stroke `run` carries a way from,
    /// whether that track ends there, carries on, or branches.
    fn carried_partner(&self, e: u32, end: usize, slot: usize, run: &[u32]) -> Option<(u32, usize, usize)> {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return None;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.port_count(n) < 2 {
            return None;
        }
        let p = &self.ports_at(n);
        let ends = self.node_ends(n);
        let mine = ends.iter().position(|x| x.edge == e && x.w == end && x.slot == slot)?;
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, p, &at, true);
        let mut partner: Option<usize> = None;
        for y in 0..ends.len() {
            if connect(mine, y) {
                if partner.is_some() {
                    return None;
                }
                partner = Some(y);
            }
        }
        let other = partner?;
        let x = ends[other];
        if x.edge == e || run.contains(&x.edge) || self.end_node(x.edge, 1 - x.w as u32) == n {
            return None;
        }
        Some((x.edge, x.w, x.slot))
    }

    /// T-6080 / T-6188 (R68): per-slot ways (in `run`'s a->b sense; empty where neither end carries one) that each unset
    /// track of newly laid stroke `run` (pieces a->b) copies from its partner at `run[0]`'s a end, else `run.last()`'s b
    /// end — whether the joined track ends there, carries on, or branches. All-or-nothing per piece end so a partial fork
    /// lays the usual pattern instead of mixing copied and default ways. Reads stored ways only (`r.way`, else
    /// `default_way` on 2+; on a single, `WAY_AB`/`WAY_BA` only).
    pub fn carried_ways(&self, run: &[u32]) -> Vec<u8> {
        let (Some(&first), Some(&last)) = (run.first(), run.last()) else { return vec![] };
        if !self.edge_ok(first) || !self.edge_ok(last) {
            return vec![];
        }
        let n = self.edge_recs[first as usize].n() as usize;
        if n < 2 || self.edge_recs[last as usize].n() as usize != n {
            return vec![];
        }
        let end_ways = |e: u32, end: usize| -> Option<Vec<u8>> {
            let mut out = Vec::with_capacity(n);
            for s in 0..n {
                let w = self.partner_way(end, self.carried_partner(e, end, s, run)?);
                if w == 0 {
                    return None;
                }
                out.push(w);
            }
            Some(out)
        };
        end_ways(first, 0).or_else(|| end_ways(last, 1)).unwrap_or_default()
    }

    pub(in crate::track) fn partner_way(&self, end: usize, (e, w, slot): (u32, usize, usize)) -> u8 {
        let t = &self.edge_recs[e as usize];
        let way = if t.recs().len() == 1 {
            let way = t.recs()[slot].way;
            if way == WAY_AB || way == WAY_BA { way } else { 0 }
        } else {
            t.way(slot, self.right_hand)
        };
        Self::oriented_way(way, end == w)
    }

    pub(in crate::track) fn oriented_way(way: u8, reverse: bool) -> u8 {
        if reverse && (way == WAY_AB || way == WAY_BA) { way ^ (WAY_AB | WAY_BA) } else { way }
    }

    /// T-4940 / T-5169: where track `slot` of piece `e` runs on past its end `end`: its unique mutual partner across
    /// the node there (`track_partner`), provided no station sits at that node.
    pub fn track_on(&self, e: u32, end: usize, slot: usize) -> Option<(u32, usize, usize)> {
        if !self.edge_ok(e) {
            return None;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.platform_len(n) > 0 {
            return None;
        }
        self.track_partner_inner(e, end, slot, SkipXo::None)
    }

    /// T-5169: `track_on` ignoring crossover singles (`is_crossover_single`) at the node, so crossover placement and
    /// lookup can trace a track straight through an existing crossover's split nodes onto its host or far piece.
    pub fn track_on_past_crossover(&self, e: u32, end: usize, slot: usize) -> Option<(u32, usize, usize)> {
        if !self.edge_ok(e) {
            return None;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.platform_len(n) > 0 {
            return None;
        }
        self.track_partner_inner(e, end, slot, SkipXo::All)
    }

    /// A track ending beside a continuing track doesn't split the bundle.
    pub(super) fn parts_at(&self, e: u32, end: usize) -> bool {
        let mut pieces = (0..self.edge_recs[e as usize].recs().len())
            .filter_map(|slot| self.track_on_past_crossover(e, end, slot).map(|t| t.0));
        pieces.next().is_some_and(|first| pieces.any(|p| p != first))
    }
}

#[derive(Clone, Copy)]
enum SkipXo<'a> {
    None,
    All,
    Only(&'a [u32]),
}

impl SkipXo<'_> {
    fn skips(self, net: &Network, e: u32) -> bool {
        match self {
            SkipXo::None => false,
            SkipXo::All => net.is_crossover_single(e),
            SkipXo::Only(list) => list.contains(&e),
        }
    }
}

/// T-4913 / T-6111 / T-6150 (R13, R66): the pairs from each drawn track end at a node to the tracks across it joins,
/// every end with an id. Where the drawn ends on a side and a port group across have the same count of 2 or more, they
/// pair 1-to-1 in lateral `pos` order (track for track, R13). For different counts onto a 2+ group across, each drawn
/// track pairs with the single nearest track across by position, ways aside (Edit stops places crossovers). Onto a
/// single track across, each drawn track pairs with it if it carries a train either way. When two or more piece ends
/// (ports) lie across the node (e.g. a 4-port tangent X junction, T-4860), each drawn track pairs per port across
/// (unless merging equal total counts of 3+ across multiple ports, T-5186). Places across a port are read from its
/// middle, the drawn tracks moved toward `lean` (+1 left, -1 right, looking out along them; 0 none) as far as that
/// port's tracks reach, so a double leaving 4 tracks to the left takes the two left ones. Of two equally near, the one
/// toward `lean`, else nearer the running side. Loose ends, and a crossover's single (`MeetEnd::onto`), take no pair.
pub fn nearest_pairs(ends: &[MeetEnd], lean: f64, right_hand: bool) -> Vec<(u32, u32)> {
    let mut out = vec![];
    let pair_by_pos = |out: &mut Vec<(u32, u32)>, a: &[&MeetEnd], b: &[&MeetEnd]| {
        let oa = order_by_pos(a, |x| x.pos);
        let ob = order_by_pos(b, |x| x.pos);
        for (i, j) in oa.into_iter().zip(ob) {
            out.push(pair(a[i].id, b[j].id));
        }
    };
    for side in 0..2u8 {
        let mine: Vec<&MeetEnd> = ends.iter().filter(|x| x.drawn && x.side == side).collect();
        let across: Vec<&MeetEnd> = ends.iter().filter(|y| !y.drawn && y.side != side && !y.loose && !y.onto).collect();
        if mine.is_empty() || across.is_empty() {
            continue;
        }
        let span = |v: &[&MeetEnd]| v.iter().fold((f64::MAX, f64::MIN), |(lo, hi), x| (lo.min(x.pos), hi.max(x.pos)));
        // (`pos` grows to the left of the node's heading, along which side 1 leaves)
        let out_sign = if side == 1 { 1.0 } else { -1.0 };
        let prefer = out_sign * preferred_side(lean, right_hand);
        let mut ports: Vec<u16> = across.iter().map(|y| y.port).collect();
        ports.sort_unstable();
        ports.dedup();
        // T-5186: merging multiple pieces side by side into a bundle of equal total tracks (e.g. two doubles into a
        // 4-track bundle) pairs them 1-to-1 in lateral order so incoming directions are preserved without crossings.
        if mine.len() >= 3 && ports.len() >= 2 && across.len() == mine.len() {
            pair_by_pos(&mut out, &mine, &across);
            continue;
        }
        let mut mine_ports: Vec<u16> = mine.iter().map(|x| x.port).collect();
        mine_ports.sort_unstable();
        mine_ports.dedup();
        for mport in mine_ports {
            let mgroup: Vec<&MeetEnd> = mine.iter().copied().filter(|x| x.port == mport).collect();
            let (ml, mh) = span(&mgroup);
            for &port in &ports {
                let port_all: Vec<&MeetEnd> = ends.iter().filter(|y| !y.drawn && y.side != side && !y.onto && y.port == port).collect();
                if mgroup.len() >= 2 && port_all.len() == mgroup.len() {
                    let oa = order_by_pos(&mgroup, |x| x.pos);
                    let ob = order_by_pos(&port_all, |x| x.pos);
                    for (i, j) in oa.into_iter().zip(ob) {
                        if !mgroup[i].loose && !port_all[j].loose {
                            out.push(pair(mgroup[i].id, port_all[j].id));
                        }
                    }
                    continue;
                }
                let group: Vec<&MeetEnd> = across.iter().copied().filter(|y| y.port == port).collect();
                if group.is_empty() {
                    continue;
                }
                let (al, ah) = span(&group);
                let room = ((ah - al) - (mh - ml)).max(0.0) / 2.0;
                let shift = (al + ah) / 2.0 - (ml + mh) / 2.0 + out_sign * lean * room;
                for x in &mgroup {
                    let at = x.pos + shift;
                    let nearest = |fits: &dyn Fn(&MeetEnd) -> bool| {
                        group.iter().filter(|y| fits(y)).min_by(|a, b| {
                            let (da, db) = ((a.pos - at).abs(), (b.pos - at).abs());
                            if (da - db).abs() < 1e-3 { (b.pos * prefer).total_cmp(&(a.pos * prefer)) } else { da.total_cmp(&db) }
                        })
                    };
                    // T-5121 / T-6150 (R13, R66): a track drawn onto a piece of 2+ tracks joins only the single nearest
                    // track by position, ways aside (Edit stops places crossovers).
                    if group.len() >= 2 {
                        if let Some(y) = nearest(&|_| true) {
                            out.push(pair(x.id, y.id));
                        }
                    } else {
                        out.extend([nearest(&|y| y.leave), nearest(&|y| y.arrive)].into_iter().flatten().map(|y| pair(x.id, y.id)));
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

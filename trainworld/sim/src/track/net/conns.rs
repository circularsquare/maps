//! T-4826 (track rework, notes/T-4826.md): which track meets which at a node. Each track end has an id of its own
//! (`TrackRec::end`, 0 none) and a node holds pairs of them (`Network::node_conns`, set whole by `Op::Conns`): a move
//! through the node runs from a track arriving on one end to a track leaving on its pair. An end with no id, or a
//! node never converted, meets the ends across by `Auto`'s rule (`auto_rank`: two pieces of the same track count of 2+
//! on opposite sides meet track for track at any node, whatever else meets there, and a single beside a 2+ piece that
//! carries on across the node meets only the one track it is drawn onto). The first edit at a junction converts
//! it (`convert_node`): every end gets an id and the pairs are what `Auto` connects there, so the edit starts from
//! today's behaviour and changes only what it means to.
//!
//! Ids are never reused (`Network::next_end`), so a pair naming an end that is gone is inert: delete, undo and a batch
//! in any order need no carrying, and such pairs are left out when a save is written (`live_conns`).

use super::*;
use crate::track::compile::{default_way, WAY_AB, WAY_BA};
use crate::track::params::TRACK_PITCH_M;
use crate::track::tracks::{Join, Tracks};

/// A track end at a node as the connection rules read it.
#[derive(Clone, Copy, Debug)]
pub struct EndAt {
    /// Its piece end's index in the node's `Ports`.
    pub port: u8,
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
    pub port: u8,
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
    /// Whether the picked ends are side by side (consecutive slots on one piece, or neighbours at a loose node).
    pub side_by_side: bool,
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

/// Within-port `pos` rank of every track end (all tracks of each port, loose and linked included).
fn port_ranks(ports: usize, ends: &[EndAt]) -> Vec<usize> {
    let mut rank = vec![usize::MAX; ends.len()];
    for port in 0..ports as u8 {
        let on: Vec<usize> = (0..ends.len()).filter(|&a| ends[a].port == port).collect();
        for (r, o) in order_by_pos(&on, |&a| ends[a].pos as f64).into_iter().enumerate() {
            rank[on[o]] = r;
        }
    }
    rank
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
        let p = &self.node_ports[n as usize];
        let mut out = vec![];
        for j in 0..p.n as usize {
            let c = p.end[j];
            let (e, w) = (c >> 1, (c & 1) as usize);
            if !self.edge_ok(e) {
                continue;
            }
            // as `compile_node` lays them: a track's place across the node is `sign` times its offset, which falls with the slot
            let sign = if (w == 0) == (p.side[j] == 1) { 1.0 } else { -1.0 };
            if let Some(ids) = over(e, w) {
                let len = ids.len();
                for (slot, &id) in ids.iter().enumerate() {
                    let off = (len - 1 - slot) as f32 - (len - 1) as f32 / 2.0;
                    let at = EndAt { port: j as u8, pos: sign * off, id, loose: false, linked: false };
                    out.push(NodeEnd { at, edge: e, slot, w });
                }
                continue;
            }
            let recs = self.edge_recs[e as usize].recs();
            for (slot, t) in recs.iter().enumerate() {
                let off = (recs.len() - 1 - slot) as f32 - (recs.len() - 1) as f32 / 2.0;
                let at = EndAt { port: j as u8, pos: sign * off, id: t.end[w], loose: t.join[w] == Join::Loose, linked: t.join[w] == Join::Link };
                out.push(NodeEnd { at, edge: e, slot, w });
            }
        }
        out
    }

    /// Node `n`'s track ends in port order, each piece's tracks in slot order.
    pub fn node_ends(&self, n: u32) -> Vec<NodeEnd> {
        self.node_ends_with(n, |_, _| None)
    }

    /// T-6146 (R13): for single end `s` and a 2+ piece end port `q` across `p`, the index in `ends` of the one track of
    /// `q` that `s` may meet where `q`'s piece carries on across `p` (a piece of its count on `s`'s side); `None`
    /// elsewhere (e.g. a 2-port passing-loop end, taper, or a crossover/tail-merge single). Counts each port's tracks
    /// from `ends`. A counted Left/Right join picks the track it names; otherwise the outer track of `q` on `s`'s side
    /// of the continuing piece (by port rank).
    fn branch_track(&self, p: &Ports, ends: &[EndAt], s: usize, q: usize) -> Option<usize> {
        let ps = ends[s].port as usize;
        if p.side[ps] == p.side[q] {
            return None;
        }
        let (es, eq) = (p.end[ps] >> 1, p.end[q] >> 1);
        if es == eq || !self.edge_ok(es) || !self.edge_ok(eq) {
            return None;
        }
        if ends[s].linked && (self.crossover_host_chain(es).is_some() || self.tail_merge_host_chain(es).is_some()) {
            return None;
        }
        let count = |port: usize| ends.iter().filter(|x| x.port as usize == port).count();
        let (ns, nq) = (count(ps), count(q));
        if ns != 1 || nq < 2 {
            return None;
        }
        let r = (0..p.n as usize)
            .filter(|&r| {
                r != ps
                    && p.side[r] == p.side[ps]
                    && {
                        let er = p.end[r] >> 1;
                        er != eq && self.edge_ok(er) && count(r) == nq
                    }
            })
            .min_by_key(|&r| (p.rank[r].abs_diff(p.rank[ps]), p.rank[r]))?;
        let high_pos = match self.end_join(p.end[ps]).side() {
            Some(side) => (side == Side::Left) == (p.side[ps] == 1),
            None => p.rank[ps] > p.rank[r],
        };
        let on_q = (0..ends.len()).filter(|&i| ends[i].port as usize == q);
        if high_pos {
            on_q.max_by(|&a, &b| ends[a].pos.total_cmp(&ends[b].pos))
        } else {
            on_q.min_by(|&a, &b| ends[a].pos.total_cmp(&ends[b].pos))
        }
    }

    /// T-6146 (R13): whether single end `c` (`edge << 1 | end`) meets a 2+ piece across its node that carries on
    /// (`branch_track` is `Some` for some port across). Writers ask this so a way change leaves a non-linked single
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
        let p = &self.node_ports[n as usize];
        if p.n < 3 {
            return false;
        }
        let ends = self.node_ends(n);
        let Some(s) = ends.iter().position(|x| x.edge == e && x.w == w as usize) else {
            return false;
        };
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let ps = at[s].port as usize;
        (0..p.n as usize).any(|q| p.side[q] != p.side[ps] && self.branch_track(p, &at, s, q).is_some())
    }

    /// T-6111 / T-6146 (R13): whether `ends[a]` and `ends[b]` on opposite sides of `p` break the no-hidden-switch rule:
    /// - two distinct pieces with the same track count of 2+ and different within-port `pos` ranks; or
    /// - a single and a 2+ piece that carries on across `p`, where the 2+ track is not `branch_track`'s.
    fn off_track(&self, p: &Ports, ends: &[EndAt], ranks: &[usize], a: usize, b: usize) -> bool {
        let (pa, pb) = (ends[a].port as usize, ends[b].port as usize);
        let (ea, eb) = (p.end[pa] >> 1, p.end[pb] >> 1);
        if ea == eb || p.side[pa] == p.side[pb] {
            return false;
        }
        let count = |port: usize| ends.iter().filter(|x| x.port as usize == port).count();
        let (na, nb) = (count(pa), count(pb));
        if na >= 2 && na == nb {
            return ranks[a] != ranks[b];
        }
        if na == 1 && nb >= 2 {
            return self.branch_track(p, ends, a, pb).is_some_and(|keep| keep != b);
        }
        if nb == 1 && na >= 2 {
            return self.branch_track(p, ends, b, pa).is_some_and(|keep| keep != a);
        }
        false
    }

    /// R13 (T-4757, T-6111, T-6146): within-port `pos` rank of each end for `Auto`'s connections.
    /// - At a plain joint (two pieces end to end): each track carries on only onto its own rank, whatever ways the
    ///   tracks run. Of one count every track; of two counts (e.g. double meeting 4 tracks) the tracks that connect
    ///   across (not loose, not linked) where both pieces have as many; otherwise `None` (every end across connects).
    /// - At a node of 3+ ports: every port's tracks are ranked by `pos`; two pieces of the same track count of 2+ on
    ///   opposite sides connect only rank to rank, and a single beside a 2+ piece that carries on connects only to its
    ///   `branch_track`; other different-count pairs connect across as before.
    fn auto_rank(&self, p: &Ports, ends: &[EndAt]) -> Option<Vec<usize>> {
        if p.n >= 3 {
            return Some(port_ranks(p.n as usize, ends));
        }
        (p.n == 2 && p.side[0] != p.side[1] && p.end[0] >> 1 != p.end[1] >> 1).then(|| {
            if self.edge_recs[(p.end[0] >> 1) as usize].n() == self.edge_recs[(p.end[1] >> 1) as usize].n() {
                return Some(port_ranks(2, ends));
            }
            let mut rank = vec![usize::MAX; ends.len()];
            let mut counts = [0usize; 2];
            for port in 0..2u8 {
                let on: Vec<usize> = (0..ends.len()).filter(|&a| ends[a].port == port && !ends[a].loose && !ends[a].linked).collect();
                for (r, o) in order_by_pos(&on, |&a| ends[a].pos as f64).into_iter().enumerate() {
                    rank[on[o]] = r;
                }
                counts[port as usize] = on.len();
            }
            (counts[0] == counts[1]).then_some(rank)
        }).flatten()
    }

    fn connector_with<'a>(&'a self, p: &Ports, ends: &'a [EndAt], pairs: Option<&'a [(u32, u32)]>) -> impl Fn(usize, usize) -> bool + 'a {
        let rank = self.auto_rank(p, ends);
        let p = *p;
        move |a, b| {
            let (x, y) = (&ends[a], &ends[b]);
            if p.side[x.port as usize] == p.side[y.port as usize] || x.loose || y.loose {
                return false;
            }
            if let Some(pairs) = pairs {
                if x.id != 0 && y.id != 0 {
                    return pairs.binary_search(&pair(x.id, y.id)).is_ok();
                }
            }
            if x.linked || y.linked {
                return false;
            }
            if p.n >= 3 {
                return !rank.as_ref().is_some_and(|r| self.off_track(&p, ends, r, a, b));
            }
            rank.as_ref().is_none_or(|r| r[a] != usize::MAX && r[a] == r[b])
        }
    }

    /// Whether `ends[a]` and `ends[b]` of node `n` are connected, ways aside (symmetric): across the node, neither loose,
    /// and where both have ids as the node's pairs say (`explicit`; else, and where either has none and neither is linked,
    /// by `Auto`'s rule). `compile_node` takes the moves from it; `convert_node` calls it with `explicit` off to
    /// find what `Auto` connects.
    pub(crate) fn connector<'a>(&'a self, n: u32, p: &Ports, ends: &'a [EndAt], explicit: bool) -> impl Fn(usize, usize) -> bool + 'a {
        self.connector_with(p, ends, explicit.then(|| self.conns_at(n)))
    }

    /// T-6111 / T-6146 (R13, I6): stored pairs in sorted `pairs` at `p` that break R13:
    /// - between two distinct pieces with the same track count of 2+ on opposite sides of `p`, their meetings
    ///   (`connector_with(.., Some(pairs))`) must be 1-to-1 and in within-port `pos` order (no track meets two of the
    ///   other's, and no two meetings cross);
    /// - between a single and a 2+ piece across `p` that carries on, the single may meet at most one track of it (and
    ///   when it has a counted Left/Right join, only the track its join names).
    /// Returns the stored `off_track` pairs for every piece pair that breaks it, sorted and deduped.
    pub fn off_track_in(&self, p: &Ports, ends: &[EndAt], pairs: &[(u32, u32)]) -> Vec<(u32, u32)> {
        if p.n < 2 {
            return vec![];
        }
        let ranks = port_ranks(p.n as usize, ends);
        let connect = self.connector_with(p, ends, Some(pairs));
        let count = |port: usize| ends.iter().filter(|x| x.port as usize == port).count();
        let mut out = vec![];
        for pa in 0..p.n as usize {
            let ea = p.end[pa] >> 1;
            if !self.edge_ok(ea) {
                continue;
            }
            let na = count(pa);
            for pb in pa + 1..p.n as usize {
                let eb = p.end[pb] >> 1;
                if ea == eb || p.side[pa] == p.side[pb] || !self.edge_ok(eb) {
                    continue;
                }
                let nb = count(pb);
                let same_multi = na >= 2 && na == nb;
                let single_multi = (na == 1 && nb >= 2) || (nb == 1 && na >= 2);
                if !same_multi && !single_multi {
                    continue;
                }
                let mut meets = vec![];
                for a in (0..ends.len()).filter(|&a| ends[a].port as usize == pa) {
                    for b in (0..ends.len()).filter(|&b| ends[b].port as usize == pb) {
                        if connect(a, b) {
                            meets.push((a, b));
                        }
                    }
                }
                let broken = if same_multi {
                    (0..meets.len()).any(|i| {
                        let (a1, b1) = meets[i];
                        (i + 1..meets.len()).any(|j| {
                            let (a2, b2) = meets[j];
                            a1 == a2 || b1 == b2 || (ranks[a1] < ranks[a2]) != (ranks[b1] < ranks[b2])
                        })
                    })
                } else {
                    meets.len() >= 2
                        || (meets.len() == 1 && {
                            let ps = if na == 1 { pa } else { pb };
                            self.end_join(p.end[ps]).side().is_some() && self.off_track(p, ends, &ranks, meets[0].0, meets[0].1)
                        })
                };
                if !broken {
                    continue;
                }
                for &(a, b) in &meets {
                    if self.off_track(p, ends, &ranks, a, b) && ends[a].id != 0 && ends[b].id != 0 {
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

    /// T-6111 / T-6146 (R13, I6): `off_track_in` on stored node `n`.
    pub fn off_track_pairs(&self, n: u32) -> Vec<(u32, u32)> {
        if !self.node_ok(n) {
            return vec![];
        }
        let p = &self.node_ports[n as usize];
        let at: Vec<EndAt> = self.node_ends(n).into_iter().map(|x| x.at).collect();
        self.off_track_in(p, &at, self.conns_at(n))
    }

    /// T-6146 (R13): drop from `pairs` exactly what `off_track_in` refuses at `p` (used by `route` and `rebuild`).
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

    /// T-6111 / T-6146: where `conns_old` (a save or clip below `save::BRANCH_TRACK_LEVEL`), drop `off_track_pairs` at
    /// every node once after ports are derived, returning the nodes whose pairs changed.
    pub fn drop_cross_pairs(&mut self) -> Vec<u32> {
        if !std::mem::take(&mut self.conns_old) {
            return vec![];
        }
        let mut changed = vec![];
        for n in 0..self.node_count() as u32 {
            let bad = self.off_track_pairs(n);
            if bad.is_empty() {
                continue;
            }
            let kept: Vec<(u32, u32)> = self.conns_at(n).iter().copied().filter(|p| !bad.contains(p)).collect();
            self.set_conns(n, kept);
            changed.push(n);
        }
        changed
    }

    /// What converting node `n` would change, from `next` on for new ids (raised past those it takes), or none where
    /// every end there has an id already or the node has under two ends. Every end gets an id; the pairs are the
    /// ones the node has plus what `Auto` connects across it, ways ignored (a pair with no move today is kept, or a
    /// later Reverse would cut the junction).
    pub fn convert_node(&self, n: u32, next: &mut u32) -> Option<Conversion> {
        if !self.node_ok(n) || self.node_ports[n as usize].n < 2 {
            return None;
        }
        let ends = self.node_ends(n);
        if ends.iter().all(|x| x.at.id != 0) {
            return None;
        }
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let auto = self.connector(n, &self.node_ports[n as usize], &at, false);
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

    /// T-4674 / T-6081: the track ends a piece of `k` tracks drawn out of node `n` along heading `th` joins:
    /// - when one wider piece (> `k` tracks) lies across: its `k` free tracks nearest `aim` (m left of the node looking
    ///   along `th`: `Some(a)` from the pointer, `None` zoomed out);
    /// - when `k >= 2` and `n` is a loose (`one_sided`) node of several pieces all across the route: every track end
    ///   across in compiled lateral order, taking the `k`-wide window holding every end named by `picked` whose middle
    ///   index is nearest theirs (none named: the list's middle), ties toward `lean`.
    /// T-5121: for `k == 1`, an explicit pointer (`aim.is_some()`) may also pick an already-connected track (merging a
    /// second single onto it); zoomed out with no free tracks (e.g. a plain joint) picks the outermost track toward `lean`
    /// (else running side). Crossover singles (`linked_onto`) are skipped when finding pieces across.
    /// T-5255: when `picked` names two slots on the piece across (for `k == 2`), locks those exact adjacent tracks
    /// (or non-adjacent when `allow_outer_parting` is on). With `allow_outer_parting` off (the default), multi-track
    /// picks (`k >= 2`) always pick a contiguous run of `k` adjacent tracks (preferring all-free runs) and never
    /// trigger A A B B outer-pair parting.
    pub fn bundle_pick(&self, n: u32, th: f64, k: usize, aim: Option<f64>, lean: f64, picked: Option<(u32, u8, Option<u8>)>, allow_outer_parting: bool) -> Option<BundlePick> {
        if !self.node_ok(n) || k == 0 {
            return None;
        }
        let p = self.node_ports[n as usize];
        let out = |c: u32| {
            let (e, w) = (c >> 1, c & 1);
            let (pcs, len) = (self.edge_pieces(e), self.edge_len[e as usize]);
            (!pcs.is_empty()).then(|| if w == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + std::f64::consts::PI })
        };
        let across: Vec<usize> = (0..p.n as usize)
            .filter(|&j| !self.is_crossover_port(n, &p, j) && out(p.end[j]).is_some_and(|h| (h - th).cos() < 0.0))
            .collect();
        if across.len() >= 2 {
            // T-6081: loose (one-sided) node with route arriving from its empty side — treat every piece across as one
            // ordered list of track ends using compiled lateral position; window choice uses identity in this ordering,
            // never drawn `place` (`place` is kept only for end targets and preview dots).
            if k < 2 || !self.one_sided(n) || (0..p.n as usize).any(|j| !self.is_crossover_port(n, &p, j) && !across.contains(&j)) {
                return None;
            }
            let pos_sign = if (th - self.node_heading[n as usize]).cos() >= 0.0 { 1.0 } else { -1.0 };
            let mut list: Vec<(f32, PickedEnd)> = vec![];
            for te in &self.node_compiled(n).ends {
                let j = te.port as usize;
                if !across.contains(&j) {
                    continue;
                }
                let (e, w) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
                let recs = self.edge_recs[e as usize].recs();
                let tr = self.track(te.track);
                let Some(slot) = recs.iter().position(|q| q.key == tr.key) else { continue };
                let s_end = if w == 0 { 0.0 } else { self.edge_len[e as usize] };
                let off = self.track_off_at(e, tr.key, s_end);
                let place = if w == 1 { off } else { -off };
                list.push((te.pos * pos_sign, PickedEnd { edge: e, w, slot, place }));
            }
            let m = list.len();
            if m < k {
                return None;
            }
            list.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut named: Vec<usize> = vec![];
            if let Some((pe, k1, k2)) = picked {
                let key_of = |x: &PickedEnd| self.edge_recs[x.edge as usize].recs()[x.slot].key;
                if let Some(i1) = list.iter().position(|(_, x)| x.edge == pe && key_of(x) == k1) {
                    named.push(i1);
                }
                if let Some(k2) = k2 {
                    if let Some(i2) = list.iter().position(|(_, x)| x.edge == pe && key_of(x) == k2) {
                        if !named.contains(&i2) {
                            named.push(i2);
                        }
                    }
                }
            }
            let target_mid = if named.is_empty() {
                (m as f64 - 1.0) * 0.5
            } else {
                named.iter().map(|&i| i as f64).sum::<f64>() / named.len() as f64
            };
            let holding: Vec<usize> = (0..=m - k).filter(|&w0| named.iter().all(|&i| i >= w0 && i < w0 + k)).collect();
            let mut wins: Vec<usize> = if holding.is_empty() { (0..=m - k).collect() } else { holding };
            // Index 0 is leftmost looking along `th`, so leaning left (`prefer > 0`) prefers smaller window indices.
            let prefer = if lean != 0.0 { lean } else if self.right_hand { -1.0 } else { 1.0 };
            let win_mid = |w0: usize| w0 as f64 + (k as f64 - 1.0) * 0.5;
            wins.sort_by(|&a, &b| {
                let (da, db) = ((win_mid(a) - target_mid).abs(), (win_mid(b) - target_mid).abs());
                if (da - db).abs() < 1e-6 { ((a as f64) * prefer).total_cmp(&((b as f64) * prefer)) } else { da.total_cmp(&db) }
            });
            let w0 = wins[0];
            return Some(BundlePick { slots: list[w0..w0 + k].iter().map(|x| x.1).collect(), side_by_side: true });
        }
        let [j] = across[..] else { return None };
        let (e, w) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
        let count = self.edge_recs[e as usize].n() as usize;
        if count <= k {
            return None;
        }
        let ends = self.node_ends(n);
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, &p, &at, true);
        let mut free = vec![true; count];
        for (x, end) in ends.iter().enumerate().filter(|(_, x)| x.at.port as usize == j) {
            free[end.slot] = !(0..ends.len()).any(|y| connect(x, y));
        }
        // each track's place left of the node looking along `th`: the piece runs a to b along `th` at its end b
        let recs = self.edge_recs[e as usize].recs();
        let s_end = if w == 0 { 0.0 } else { self.edge_len[e as usize] };
        let mut place = vec![0.0f64; count];
        for t in self.piece_tracks(e) {
            let tr = self.track(t);
            if let Some(s) = recs.iter().position(|q| q.key == tr.key) {
                let off = self.track_off_at(e, tr.key, s_end);
                place[s] = if w == 1 { off } else { -off };
            }
        }
        let make_pick = |cand: Vec<usize>| {
            let side_by_side = cand.windows(2).all(|ww| ww[0].abs_diff(ww[1]) == 1);
            BundlePick {
                slots: cand.into_iter().map(|slot| PickedEnd { edge: e, w, slot, place: place[slot] }).collect(),
                side_by_side,
            }
        };
        if k == 2 {
            if let Some((pe, k1, Some(k2))) = picked {
                if pe == e {
                    if let (Some(s1), Some(s2)) = (recs.iter().position(|q| q.key == k1), recs.iter().position(|q| q.key == k2)) {
                        if s1 != s2 && (s1.abs_diff(s2) == 1 || allow_outer_parting) {
                            let mut cand = vec![s1, s2];
                            cand.sort_by(|&a, &b| place[b].total_cmp(&place[a]));
                            return Some(make_pick(cand));
                        }
                    }
                }
            }
        }
        let some_free = free.iter().filter(|&&f| f).count() >= k;
        let aim_val = aim.unwrap_or(0.0);
        let prefer = if lean != 0.0 { lean } else if self.right_hand { -1.0 } else { 1.0 };
        if k >= 2 && !allow_outer_parting {
            // T-5255: pick the nearest contiguous run of `k` adjacent tracks (all-free runs first), never non-adjacent outer pairs.
            let all_free: Vec<usize> = (0..=count - k).filter(|&w0| (w0..w0 + k).all(|s| free[s])).collect();
            let mut wins: Vec<usize> = if all_free.is_empty() { (0..=count - k).collect() } else { all_free };
            let mid = |w0: usize| (place[w0] + place[w0 + k - 1]) * 0.5;
            wins.sort_by(|&a, &b| {
                let (da, db) = ((mid(a) - aim_val).abs(), (mid(b) - aim_val).abs());
                if (da - db).abs() < 1e-3 { (mid(b) * prefer).total_cmp(&(mid(a) * prefer)) } else { da.total_cmp(&db) }
            });
            let w0 = wins[0];
            let mut cand: Vec<usize> = (w0..w0 + k).collect();
            cand.sort_by(|&a, &b| place[b].total_cmp(&place[a]));
            return Some(make_pick(cand));
        }
        // T-3969 (03-tools' A A B B end rule, gated behind `allow_outer_parting`): on a 4-track end whose ways pair
        // 0-3 and 1-2 (A A B B), a double with the pointer on a side band takes the outer pair (0, 3) and on the middle
        // band takes the inner pair (1, 2) when those tracks are free, never two same-way tracks
        let mut cand: Vec<usize> = if k == 2 && count == 4 {
            let ways = self.slot_ways(e);
            let aabb = ways.len() == 4
                && ways[0] == ways[1]
                && ways[2] == ways[3]
                && ways[0] != ways[2]
                && matches!(ways[0], WAY_AB | WAY_BA)
                && matches!(ways[2], WAY_AB | WAY_BA);
            let ok = |a: usize, b: usize| !some_free || (free[a] && free[b]);
            if aabb && aim_val.abs() > TRACK_PITCH_M && ok(0, 3) {
                vec![0, 3]
            } else if aabb && aim_val.abs() <= TRACK_PITCH_M && ok(1, 2) {
                vec![1, 2]
            } else {
                (0..count).filter(|&s| free[s] || !some_free).collect()
            }
        } else if k == 1 && aim.is_some() {
            (0..count).collect()
        } else {
            (0..count).filter(|&s| free[s] || !some_free).collect()
        };
        if k == 1 && aim.is_none() && !some_free {
            cand.sort_by(|&a, &b| (place[b] * prefer).total_cmp(&(place[a] * prefer)));
        } else {
            cand.sort_by(|&a, &b| {
                let (da, db) = ((place[a] - aim_val).abs(), (place[b] - aim_val).abs());
                if (da - db).abs() < 1e-3 { (place[b] * prefer).total_cmp(&(place[a] * prefer)) } else { da.total_cmp(&db) }
            });
        }
        cand.truncate(k);
        cand.sort_by(|&a, &b| place[b].total_cmp(&place[a]));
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
        let p = self.node_ports[n as usize];
        let out = |c: u32| {
            let (e, w) = (c >> 1, c & 1);
            let (pcs, len) = (self.edge_pieces(e), self.edge_len[e as usize]);
            (!pcs.is_empty()).then(|| if w == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, len).2 + std::f64::consts::PI })
        };
        let across: Vec<usize> = (0..p.n as usize).filter(|&j| out(p.end[j]).is_some_and(|h| (h - th).cos() < 0.0)).collect();
        let [j] = across[..] else { return None };
        let (e, w) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
        let recs = self.edge_recs[e as usize].recs();
        let count = recs.len();
        if count == 0 || count >= k {
            return None;
        }
        let s_end = if w == 0 { 0.0 } else { self.edge_len[e as usize] };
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
        let mut theirs: Vec<Their> = (0..count)
            .filter(|&s| recs[s].join[w] != Join::Loose)
            .map(|s| Their { slot: s, place: place[s] })
            .collect();
        if theirs.is_empty() {
            return None;
        }
        theirs.sort_by(|a, b| b.place.total_cmp(&a.place));
        let drawn_place: Vec<f64> = (0..k).map(|i| ((k as f64 - 1.0) / 2.0 - i as f64) * TRACK_PITCH_M).collect();
        let mid = (theirs[0].place + theirs[theirs.len() - 1].place) / 2.0;
        let prefer = if lean != 0.0 { lean } else if self.right_hand { -1.0 } else { 1.0 };
        let mut carry: Vec<usize> = (0..k).collect();
        carry.sort_by(|&a, &b| {
            let (da, db) = ((drawn_place[a] - mid).abs(), (drawn_place[b] - mid).abs());
            if (da - db).abs() < 1e-3 { (drawn_place[b] * prefer).total_cmp(&(drawn_place[a] * prefer)) } else { da.total_cmp(&db) }
        });
        carry.truncate(theirs.len());
        carry.sort_unstable();
        let mut pairs: Vec<(usize, usize)> = carry.iter().enumerate().map(|(idx, &di)| (di, theirs[idx].slot)).collect();
        for i in 0..k {
            if carry.contains(&i) {
                continue;
            }
            let at = drawn_place[i];
            if let Some(t) = theirs.iter().min_by(|a, b| {
                let (da, db) = ((a.place - at).abs(), (b.place - at).abs());
                if (da - db).abs() < 1e-3 { (b.place * prefer).total_cmp(&(a.place * prefer)) } else { da.total_cmp(&db) }
            }) {
                pairs.push((i, t.slot));
            }
        }
        Some(BundleWiden { edge: e, w, pairs })
    }

    /// T-4913: node `n`'s track ends as compiled, each with its piece, slot and piece end (0 a, 1 b); `drawn` the pieces
    /// an edit lays.
    pub fn meet_ends(&self, n: u32, drawn: &[u32]) -> Vec<(MeetEnd, u32, usize, usize)> {
        let p = &self.node_ports[n as usize];
        self.node_compiled(n)
            .ends
            .iter()
            .map(|x| {
                let c = p.end[x.port as usize];
                let (e, w) = (c >> 1, (c & 1) as usize);
                let tr = self.track(x.track);
                let slot = self.edge_recs[e as usize].slot_of(tr.key).map_or(0, |s| s as usize);
                let onto = self.linked_onto(n, p, x.port as usize).is_some();
                let at = MeetEnd { id: tr.end[w], port: x.port, side: p.side[x.port as usize], pos: x.pos as f64, arrive: x.arrive, leave: x.leave, loose: tr.loose[w], drawn: drawn.contains(&e), onto };
                (at, e, slot, w)
            })
            .collect()
    }

    /// The node each track end id sits at, from the records alone (a network not derived, as a decode leaves it, has no
    /// ports to read them from).
    pub fn end_nodes(&self) -> std::collections::HashMap<u32, u32> {
        let mut at = std::collections::HashMap::new();
        for e in (0..self.edge_count() as u32).filter(|&e| self.edge_ok(e)) {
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

    /// T-4067: the track ends across the node from track `slot` of edge end `c` (`edge << 1 | end`) that its node pairs it
    /// with, as (their edge end, slot), from the records alone.
    pub fn linked_ends(&self, c: u32, slot: usize) -> Vec<(u32, usize)> {
        let (e, w) = (c >> 1, (c & 1) as usize);
        let Some(id) = self.edge_ok(e).then(|| self.edge_recs[e as usize].recs().get(slot).map_or(0, |t| t.end[w])).filter(|&i| i != 0) else { return vec![] };
        let n = self.end_node(e, w as u32);
        let p = &self.node_ports[n as usize];
        let Some(mine) = p.find(e, w as u32) else { return vec![] };
        let others: Vec<u32> = self.conns_at(n).iter().filter_map(|&(a, b)| (a == id).then_some(b).or((b == id).then_some(a))).collect();
        // (across the node: a pair between ends of one side, which no move runs through, is no partner)
        self.node_ends(n).into_iter().filter(|x| others.contains(&x.at.id) && p.side[x.at.port as usize] != p.side[mine]).map(|x| (x.edge << 1 | x.w as u32, x.slot)).collect()
    }

    /// The piece across plain joint `node` from piece `e` (T-244, T-1964): only `e` and one other piece end there, one on
    /// each side, with no station, the other not a loop. That piece and which of its ends is at `node`.
    pub fn plain_joint_other(&self, node: u32, e: u32) -> Option<(u32, u32)> {
        let p = &self.node_ports[node as usize];
        if p.n != 2 || self.platform_len(node) > 0 || p.side[0] == p.side[1] {
            return None;
        }
        let (o, which) = p.ends().iter().map(|&c| (c >> 1, c & 1)).find(|&(o, _)| o != e)?;
        (self.end_node(o, 1 - which) != node).then_some((o, which))
    }

    /// T-4826: the slot of piece `o` (its end `which` at a plain joint) that track `slot` of piece `e` (its end `end` there)
    /// carries on onto, slot to slot: the pieces have as many tracks and the node pairs it with that one and no other
    /// (ends with no id, from before track ends had them, are taken to). None where it does not.
    pub fn joint_slot(&self, e: u32, end: usize, o: u32, which: usize, slot: usize) -> Option<usize> {
        let (mine, theirs) = (self.edge_recs[e as usize].recs(), self.edge_recs[o as usize].recs());
        let m = mine.len();
        if theirs.len() != m || slot >= m {
            return None;
        }
        // (`e` and `o` face each other where both meet at the same end: slot i meets the i-th from the other side)
        let beside = if end == which { m - 1 - slot } else { slot };
        let pairs = self.conns_at(self.end_node(e, end as u32));
        let x = mine[slot].end[end];
        let wrong = theirs.iter().enumerate().any(|(i, t)| {
            let y = t.end[which];
            x != 0 && y != 0 && pairs.contains(&(x.min(y), x.max(y))) != (i == beside)
        });
        (!wrong).then_some(beside)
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
            let p = self.node_ports.get(n as usize)?;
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

    /// T-6135: every track end across the node from track `slot` of piece `e` (its end `end`, 0 a, 1 b) that the node's
    /// `connector` joins to it (converted pairs and unconverted `Auto` joints alike; no 1-to-1 test).
    pub fn joined_ends(&self, e: u32, end: usize, slot: usize) -> Vec<(u32, usize, usize)> {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return vec![];
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.node_ports[n as usize].n < 2 {
            return vec![];
        }
        let p = &self.node_ports[n as usize];
        let ends = self.node_ends(n);
        let Some(mine) = ends.iter().position(|x| x.edge == e && x.w == end && x.slot == slot) else {
            return vec![];
        };
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, p, &at, true);
        (0..ends.len())
            .filter(|&y| connect(mine, y))
            .map(|y| ends[y])
            .filter(|x| x.edge != e && self.end_node(x.edge, 1 - x.w as u32) != n)
            .map(|x| (x.edge, x.w, x.slot))
            .collect()
    }

    /// T-5169: whether track `slot` of piece `e` (its end `end`, 0 a, 1 b) connects to any track across the node there
    /// (`connector`). False at a dead end, a loose end, or a track with no saved partner across a converted node.
    pub fn has_track_partner(&self, e: u32, end: usize, slot: usize) -> bool {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return false;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.node_ports[n as usize].n < 2 {
            return false;
        }
        let p = &self.node_ports[n as usize];
        let ends = self.node_ends(n);
        let Some(mine) = ends.iter().position(|x| x.edge == e && x.w == end && x.slot == slot) else {
            return false;
        };
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, p, &at, true);
        (0..ends.len()).any(|y| connect(mine, y))
    }

    fn track_partner_inner(&self, e: u32, end: usize, slot: usize, skip_xo: bool) -> Option<(u32, usize, usize)> {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return None;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.node_ports[n as usize].n < 2 {
            return None;
        }
        let p = &self.node_ports[n as usize];
        let ends = self.node_ends(n);
        let mine = ends.iter().position(|x| x.edge == e && x.w == end && x.slot == slot)?;
        let at: Vec<EndAt> = ends.iter().map(|x| x.at).collect();
        let connect = self.connector(n, p, &at, true);
        let skip = |idx: usize| skip_xo && ends[idx].edge != e && self.is_crossover_single(ends[idx].edge);
        let mut partner: Option<usize> = None;
        for y in 0..ends.len() {
            if !skip(y) && connect(mine, y) {
                if partner.is_some() {
                    return None;
                }
                partner = Some(y);
            }
        }
        let other = partner?;
        // Mutual 1-to-1: a trailing merge onto `other` is also a turnout on this track.
        for z in 0..ends.len() {
            if z != mine && !skip(z) && connect(other, z) {
                return None;
            }
        }
        let x = ends[other];
        if x.edge == e || self.end_node(x.edge, 1 - x.w as u32) == n {
            return None;
        }
        Some((x.edge, x.w, x.slot))
    }

    /// T-5169: where track `slot` of piece `e` (its end `end`, 0 a, 1 b) carries on across the node there onto a single
    /// mutual partner on the opposite side, read from the node's saved track-to-track connections (or `Auto`'s rule where
    /// an end has no id). Does not stop at a station at the node (`track_on` does).
    pub fn track_partner(&self, e: u32, end: usize, slot: usize) -> Option<(u32, usize, usize)> {
        self.track_partner_inner(e, end, slot, false)
    }

    /// T-6080 (redo): the one partner across `(e, end, slot)` that a newly laid stroke `run` carries a way from:
    /// mutual 1-to-1 as `track_partner`, plus a widening fan-out from an existing piece whose only connections on the
    /// drawn side are slots of this same new piece end `(e, end)` (never a split, fork or junction).
    fn carried_partner(&self, e: u32, end: usize, slot: usize, run: &[u32]) -> Option<(u32, usize, usize)> {
        if !self.edge_ok(e) || slot >= self.edge_recs[e as usize].recs().len() {
            return None;
        }
        let n = self.end_node(e, end as u32);
        if !self.node_ok(n) || self.node_ports[n as usize].n < 2 {
            return None;
        }
        let p = &self.node_ports[n as usize];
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
        for z in 0..ends.len() {
            if z != mine && connect(other, z) && !(ends[z].edge == e && ends[z].w == end) {
                return None;
            }
        }
        Some((x.edge, x.w, x.slot))
    }

    /// T-6080 (redo): per-slot ways (in `run`'s a->b sense; empty where neither end carries one) that each unset track
    /// of newly laid stroke `run` (pieces a->b) copies from its partner at `run[0]`'s a end, else `run.last()`'s b end.
    /// All-or-nothing per piece end so a partial fork lays the usual pattern instead of mixing copied and default ways.
    /// Reads stored ways only (`r.way`, else `default_way` on 2+; on a single, `WAY_AB`/`WAY_BA` only).
    pub fn carried_ways(&self, run: &[u32]) -> Vec<u8> {
        let (Some(&first), Some(&last)) = (run.first(), run.last()) else { return vec![] };
        if !self.edge_ok(first) || !self.edge_ok(last) {
            return vec![];
        }
        let n = self.edge_recs[first as usize].n() as usize;
        if n < 2 || self.edge_recs[last as usize].n() as usize != n {
            return vec![];
        }
        let flip = |w: u8| if w == WAY_AB { WAY_BA } else if w == WAY_BA { WAY_AB } else { w };
        let partner_way = |e: u32, end: usize, slot: usize| -> u8 {
            let Some((oe, ow, oslot)) = self.carried_partner(e, end, slot, run) else { return 0 };
            let recs = self.edge_recs[oe as usize].recs();
            let r = &recs[oslot];
            let w = if recs.len() == 1 {
                if r.way == WAY_AB || r.way == WAY_BA { r.way } else { 0 }
            } else if r.way != 0 {
                r.way
            } else {
                default_way(recs.len(), oslot, self.right_hand)
            };
            if w == 0 { 0 } else if end != ow { w } else { flip(w) }
        };
        let end_ways = |e: u32, end: usize| -> Option<Vec<u8>> {
            let mut out = Vec::with_capacity(n);
            for s in 0..n {
                let w = partner_way(e, end, s);
                if w == 0 {
                    return None;
                }
                out.push(w);
            }
            Some(out)
        };
        end_ways(first, 0).or_else(|| end_ways(last, 1)).unwrap_or_default()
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
        self.track_partner_inner(e, end, slot, false)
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
        self.track_partner_inner(e, end, slot, true)
    }
}

/// T-4913 / T-6111 (03-tools: a branch joins the same-way track nearest it): the pairs from each drawn track end at a
/// node to the tracks across it joins, every end with an id. Where the drawn ends on a side and a port group across
/// have the same count of 2 or more, they pair 1-to-1 in lateral `pos` order (track for track, R13). For different
/// counts, each drawn track pairs with the nearest track across arriving and the nearest leaving (or for a single onto
/// a 2+ piece, the single nearest track), whatever way it runs itself. When two or more piece ends (ports) lie across
/// the node (e.g. a 4-port tangent X junction, T-4860), each drawn track pairs per port across (unless merging equal
/// total counts of 3+ across multiple ports, T-5186). Places across a port are read from its middle, the drawn tracks
/// moved toward `lean` (+1 left, -1 right, looking out along them; 0 none) as far as that port's tracks reach, so a
/// double leaving 4 tracks to the left takes the two left ones. Of two equally near, the one toward `lean`, else nearer
/// the running side. Loose ends, and a crossover's single (`MeetEnd::onto`), take no pair.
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
        let prefer = out_sign * if lean != 0.0 { lean } else if right_hand { -1.0 } else { 1.0 };
        let mut ports: Vec<u8> = across.iter().map(|y| y.port).collect();
        ports.sort_unstable();
        ports.dedup();
        // T-5186: merging multiple pieces side by side into a bundle of equal total tracks (e.g. two doubles into a
        // 4-track bundle) pairs them 1-to-1 in lateral order so incoming directions are preserved without crossings.
        if mine.len() >= 3 && ports.len() >= 2 && across.len() == mine.len() {
            pair_by_pos(&mut out, &mine, &across);
            continue;
        }
        let mut mine_ports: Vec<u8> = mine.iter().map(|x| x.port).collect();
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
                    // T-5121: single track drawn onto a piece of 2+ tracks joins only the one track nearest its pick,
                    // never both tracks of a double (no automatic single-lead crossover; Edit stops places crossovers).
                    if mgroup.len() == 1 && group.len() >= 2 {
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

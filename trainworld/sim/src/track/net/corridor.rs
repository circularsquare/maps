//! T-5418 (T-5410: split track is the same track): one corridor rule. A piece's tracks carry on unchanged across an
//! inline node (a plain joint where every track pairs slot to slot and none ends loose), so whatever reads track side by
//! side or along its length (stations, lanes, the gap rule, spreads, bundles) walks such nodes as if they were not there.
//! Whether an inline node can also be joined away is a separate question (`joint_joinable`).

use super::*;
use crate::track::tracks::{Join, Tracks};

/// How much wider than the tools lay them two neighbouring tracks may lie and still count as side by side, ground m.
pub(super) const LANE_SLACK_M: f64 = 0.5;
/// Unrelated tracks count as side by side up to the usual 8 m clearance plus slack, in ground metres.
pub(super) const LANE_GAP_M: f64 = 8.0 + LANE_SLACK_M;

/// What a track walks through at a node, each tier holding the one before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Through {
    /// Inline nodes only: the gap rule, `corridor_span_skip`, `corridor_run`.
    Plain,
    /// Any node where this track has a single mutual partner (`track_on`), with no turnout or crossover on it.
    OneToOne,
    /// Also an existing crossover's split nodes (T-5169): spreads, crossovers.
    PastCrossover,
    /// Also onto the unique same-width piece where only narrower pieces branch off (T-5168): legacy load, a spread
    /// told it may (T-5170), routing.
    PastTurnout,
}

/// The part of `piece` from chainage `from` to `to` that a corridor span covers; `rev` where the piece runs against the
/// piece the span was read from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Win {
    pub piece: u32,
    pub from: f64,
    pub to: f64,
    pub rev: bool,
}

impl Win {
    /// The window's chainage at its start (`last` false) or end along the span.
    pub fn at(&self, last: bool) -> f64 {
        if self.rev == last { self.from } else { self.to }
    }
}

/// The run of pieces a piece's tracks carry on through inline nodes at one base offset (`Network::corridor_run`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Run {
    pub len: f64,
    /// Where the piece starts along the run (its a end, or its b end where it runs against the run).
    pub start: f64,
    /// The run's two end pieces and the end of each at the run's end.
    pub ends: [(u32, usize); 2],
}

impl Network {
    /// T-5418: the piece across inline node `end` of `e`, and which of its ends is there: a plain joint
    /// (`plain_joint_other`) where every track of `e` carries on slot to slot (`joint_slot`) and none ends loose.
    pub fn inline_other(&self, e: u32, end: usize) -> Option<(u32, usize)> {
        if !self.edge_ok(e) {
            return None;
        }
        let node = self.end_node(e, end as u32);
        if !self.node_ok(node) {
            return None;
        }
        let (o, which) = self.plain_joint_other(node, e)?;
        let which = which as usize;
        let loose = |p: u32, w: usize, s: usize| self.edge_recs[p as usize].recs()[s].join[w] == Join::Loose;
        let pairs = (0..self.edge_recs[e as usize].n() as usize).all(|s| self.joint_slot(e, end, o, which, s).is_some_and(|t| !loose(e, end, s) && !loose(o, which, t)));
        (self.edge_ok(o) && pairs).then_some((o, which))
    }

    /// Like `inline_other`, ignoring crossover singles in `gone` at the joint.
    fn inline_other_skip(&self, e: u32, end: usize, gone: &[u32]) -> Option<(u32, usize)> {
        if gone.is_empty() || !self.edge_ok(e) {
            return self.inline_other(e, end);
        }
        let node = self.end_node(e, end as u32);
        if !self.node_ok(node) || !self.ports_at(node).ends().iter().any(|&c| gone.contains(&(c >> 1))) {
            return self.inline_other(e, end);
        }
        if self.platform_len(node) > 0 {
            return None;
        }
        let mut other = None;
        let mut count = 0usize;
        for &c in self.ports_at(node).ends() {
            let p = c >> 1;
            if gone.contains(&p) {
                continue;
            }
            count += 1;
            if p != e {
                other = Some((p, (c & 1) as usize));
            }
        }
        let (o, which) = other.filter(|_| count == 2)?;
        let n = self.edge_recs[e as usize].n() as usize;
        if !self.edge_ok(o) || self.edge_recs[o as usize].n() as usize != n {
            return None;
        }
        let pairs = (0..n).all(|s| self.track_on_skip(e, end, s, gone).is_some_and(|(pe, pw, _)| pe == o && pw == which));
        pairs.then_some((o, which))
    }

    /// T-5418: where track `slot` of piece `e` (its end `end`) carries on, walking what `through` allows: the piece,
    /// its end there, and the track's slot on it. Works for any track count; `corridor_step` moves whole bundles.
    pub fn track_step(&self, e: u32, end: usize, slot: usize, through: Through) -> Option<(u32, usize, usize)> {
        if through == Through::Plain {
            let (o, which) = self.inline_other(e, end)?;
            return Some((o, which, self.joint_slot(e, end, o, which, slot)?));
        }
        if through == Through::OneToOne {
            return self.track_on(e, end, slot);
        }
        if let Some(next) = self.track_on_past_crossover(e, end, slot) {
            return Some(next);
        }
        if through == Through::PastCrossover {
            return None;
        }
        let node = self.end_node(e, end as u32);
        if !self.node_ok(node) || self.platform_len(node) > 0 {
            return None;
        }
        let p = &self.ports_at(node);
        let mine = p.find(e, end as u32)?;
        let my_side = p.side[mine];
        let m = self.edge_recs[e as usize].n();
        let mut other: Option<(u32, usize)> = None;
        for j in 0..p.n as usize {
            if j == mine {
                continue;
            }
            let (q, qw) = (p.end[j] >> 1, (p.end[j] & 1) as usize);
            if !self.edge_ok(q) {
                return None;
            }
            if self.host_run(q).is_some() {
                continue;
            }
            let qn = self.edge_recs[q as usize].n();
            if qn >= m {
                if p.side[j] == my_side || qn != m || other.is_some() || self.end_node(q, 1 - qw as u32) == node {
                    return None;
                }
                other = Some((q, qw));
            }
        }
        let (o, which) = other?;
        let s = self.joint_slot(e, end, o, which, slot)?;
        let loose = |piece: u32, w: usize, sl: usize| self.edge_recs[piece as usize].recs()[sl].join[w] == Join::Loose;
        (!loose(e, end, slot) && !loose(o, which, s)).then_some((o, which, s))
    }

    /// `ports_at(n)` without its crossovers: the pieces the line itself runs on along. A tail merge is a real joint and
    /// stays, as does a crossover that is the only way on.
    pub(crate) fn line_ports(&self, n: u32) -> std::borrow::Cow<'_, Ports> {
        let all = self.ports_at(n);
        if all.n <= 2 {
            return all;
        }
        let line = |c: u32| !self.laid_crossover(c >> 1) || self.merges_tail(c >> 1) == Some(true);
        let keep: Vec<usize> = (0..all.n as usize).filter(|&j| line(all.end[j])).collect();
        if keep.len() == all.n as usize {
            return all;
        }
        std::borrow::Cow::Owned(Ports {
            n: keep.len() as u16,
            end: keep.iter().map(|&j| all.end[j]).collect(),
            side: keep.iter().map(|&j| all.side[j]).collect(),
            rank: keep.iter().map(|&j| all.rank[j]).collect(),
        })
    }

    /// T-5121 Stage 3 / T-5260: step a full `n`-track bundle (`n >= 2`; single track goes by `track_step`) from `(e, w)`
    /// across its endpoint node onto the unique continuing `n`-track piece of the same family (through plain joints,
    /// existing crossover nodes, and branch nodes where a single-track siding splits off, stopping at stations or
    /// multi-way junctions). Returns `(next_e, next_w, slot_map)` where `slot_map[s]` is the slot on `next_e` that slot
    /// `s` of `e` continues onto.
    pub fn corridor_step(&self, e: u32, w: u32) -> Option<(u32, u32, Vec<usize>)> {
        if !self.edge_ok(e) {
            return None;
        }
        let n = self.edge_recs[e as usize].n() as usize;
        if n < 2 {
            return None;
        }
        let node = self.end_node(e, w);
        if !self.node_ok(node) || self.platform_len(node) > 0 {
            return None;
        }
        let fam = self.edge_kind[e as usize].spec().family;
        let alike = |oe: u32| oe != e && self.edge_ok(oe) && self.edge_recs[oe as usize].n() as usize == n && self.edge_kind[oe as usize].spec().family == fam;
        let mut target: Option<(u32, u32)> = None;
        let mut map = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let mut strict_ok = true;
        for s in 0..n {
            let Some((oe, ow, os)) = self.track_on_past_crossover(e, w as usize, s) else {
                strict_ok = false;
                break;
            };
            if !alike(oe) || os >= n || seen[os] || target.is_some_and(|t| t != (oe, ow as u32)) {
                strict_ok = false;
                break;
            }
            target = Some((oe, ow as u32));
            seen[os] = true;
            map.push(os);
        }
        if strict_ok {
            return target.map(|(oe, ow)| (oe, ow, map));
        }
        // Fallback when a 1-track branch shares a slot at `node`: accept the unique same-count, same-family piece on
        // the opposite side if every slot of `(e, w)` maps cleanly to a distinct slot on it.
        let p = &self.node_ports[node as usize];
        let j = p.find(e, w)?;
        let mut cand: Option<(u32, u32)> = None;
        for q in 0..p.n as usize {
            let (oe, ow) = (p.end[q] >> 1, p.end[q] & 1);
            if p.side[q] == p.side[j] || !alike(oe) {
                continue;
            }
            if cand.is_some() {
                return None;
            }
            cand = Some((oe, ow));
        }
        let (oe, ow) = cand?;
        let mut map = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        let recs = self.edge_recs[e as usize].recs();
        let target_end = oe << 1 | ow;
        for s in 0..n {
            let os = if recs[s].join[w as usize].is_link() {
                let mut found = None;
                for (o, slot) in self.linked_ends(e << 1 | w, s) {
                    if o == target_end {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(slot);
                    }
                }
                found?
            } else {
                self.joint_slot(e, w as usize, oe, ow as usize, s)?
            };
            if os >= n || seen[os] {
                return None;
            }
            seen[os] = true;
            map.push(os);
        }
        Some((oe, ow, map))
    }

    /// T-5415 section 4.1: the corridor from piece `e` out of its end `w`, by `corridor_step`: each piece on, the end it
    /// is entered by and the slot map from the piece before, until the corridor stops or comes back onto a piece it
    /// passed (`seen`, which the walk extends).
    pub fn corridor_walk<'s>(&'s self, e: u32, w: u32, seen: &'s mut Vec<u32>) -> impl Iterator<Item = (u32, u32, Vec<usize>)> + 's {
        let mut at = (e, w);
        std::iter::from_fn(move || {
            let (ne, nw, map) = self.corridor_step(at.0, at.1).filter(|x| !seen.contains(&x.0))?;
            seen.push(ne);
            at = (ne, 1 - nw);
            Some((ne, nw, map))
        })
    }

    /// The pieces past end `end` of `e` through inline nodes (`inline_other`) for `need` m or until `keep` refuses a step
    /// (from piece, its end, onto piece, its end): each with the end it is entered at and whether it runs against `e`;
    /// and whether they reach `need`.
    fn walk_inline(&self, e: u32, end: usize, need: f64, gone: &[u32], keep: impl Fn(u32, usize, u32, usize) -> bool) -> (Vec<(u32, usize, bool)>, bool) {
        let (mut out, mut seen) = (vec![], vec![e]);
        let (mut p, mut pend, mut rev, mut left) = (e, end, false, need);
        // (within 1 µm of a piece's end is at it)
        while left > 1e-6 {
            let Some((o, which)) = self.inline_other_skip(p, pend, gone).filter(|&(o, w)| !seen.contains(&o) && keep(p, pend, o, w)) else { return (out, false) };
            // (two pieces meeting at the same end face each other)
            rev ^= which == pend;
            seen.push(o);
            out.push((o, which, rev));
            left -= self.edge_len[o as usize];
            (p, pend) = (o, 1 - which);
        }
        (out, true)
    }

    /// T-5418: the windows covering chainage `s - half` to `s + half` of `e` across inline nodes (and any crossover
    /// singles in `gone`), in order along `e`, and whether they cover all of it (they stop where the corridor ends sooner).
    pub(super) fn corridor_span_skip(&self, e: u32, s: f64, half: f64, gone: &[u32]) -> (Vec<Win>, bool) {
        let len = self.edge_len[e as usize];
        let mut wins = vec![Win { piece: e, from: (s - half).max(0.0), to: (s + half).min(len), rev: false }];
        let mut whole = true;
        for end in [0, 1] {
            let need = if end == 0 { half - s } else { s + half - len };
            let (steps, all) = self.walk_inline(e, end, need, gone, |_, _, _, _| true);
            whole &= all;
            let mut left = need;
            let side = steps.into_iter().map(|(o, which, rev)| {
                let lo = self.edge_len[o as usize];
                let take = left.min(lo);
                left -= lo;
                let (from, to) = if which == 0 { (0.0, take) } else { (lo - take, lo) };
                Win { piece: o, from, to, rev }
            });
            if end == 0 {
                let mut back: Vec<Win> = side.collect();
                back.reverse();
                wins.splice(0..0, back);
            } else {
                wins.extend(side);
            }
        }
        (wins, whole)
    }

    /// Pieces along `l`'s track covering `[lo, hi]` relative to `l.chain` in the group's frame:
    /// `(piece, key, rev_vs_l_piece, l_chain_in_piece)`.
    pub(super) fn lane_corridor(&self, l: &super::spread::Lane, lo: f64, hi: f64, gone: &[u32]) -> Vec<(u32, u8, bool, f64)> {
        let (l_lo, l_hi) = if l.turned { (l.chain - hi, l.chain - lo) } else { (l.chain + lo, l.chain + hi) };
        self.track_corridor(l.piece, l.slot, l.chain, l_lo, l_hi, gone).0
    }

    pub(super) fn track_span(&self, piece: u32, slot: usize, s: f64, half: f64, gone: &[u32]) -> (Vec<(Win, u8)>, bool) {
        let (corridor, whole) = self.track_corridor(piece, slot, s, s - half, s + half, gone);
        let wins = corridor.into_iter().map(|(piece, key, rev, mid)| {
            let from = (mid - half).max(0.0);
            let to = (mid + half).min(self.edge_len[piece as usize]);
            (Win { piece, from, to, rev }, key)
        }).collect();
        (wins, whole)
    }

    fn track_corridor(&self, piece: u32, slot: usize, chain: f64, lo: f64, hi: f64, gone: &[u32]) -> (Vec<(u32, u8, bool, f64)>, bool) {
        let mut out = vec![(piece, self.edge_recs[piece as usize].recs()[slot].key, false, chain)];
        let mut whole = true;
        for end in [0usize, 1] {
            let mut left = if end == 0 { -lo } else { hi - self.edge_len[piece as usize] };
            let mut dist = if end == 0 { chain } else { self.edge_len[piece as usize] - chain };
            let (mut p, mut pend, mut slot, mut rev) = (piece, end, slot, false);
            while left > 1e-6 {
                let Some((o, which, nslot)) = self.track_on_skip(p, pend, slot, gone).filter(|&(o, _, _)| !out.iter().any(|x| x.0 == o)) else {
                    whole = false;
                    break;
                };
                rev ^= which == pend;
                let olen = self.edge_len[o as usize];
                let ochain = if which == 0 { -dist } else { olen + dist };
                out.push((o, self.edge_recs[o as usize].recs()[nslot].key, rev, ochain));
                dist += olen;
                left -= olen;
                (p, pend, slot) = (o, 1 - which, nslot);
            }
        }
        (out, whole)
    }

    /// T-5418: the point of `span`'s windows nearest (x, y): its window, chainage there and distance.
    pub fn project_span(&self, span: &[Win], x: f64, y: f64) -> (Win, f64, f64) {
        span.iter()
            .map(|w| {
                let sp = self.project(w.piece, x, y).0.clamp(w.from, w.to);
                let (px, py, _) = geom::pos_at(self.edge_pieces(w.piece), sp);
                (*w, sp, super::frame::wrap_dx(x - px).hypot(y - py))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .expect("a span holds its own piece")
    }

    /// T-5418: the run of `e` between nodes that are not inline, along which its rails run on as laid (`rails_run_on`; a
    /// split never changes that).
    pub fn corridor_run(&self, e: u32) -> Run {
        let same_off = |p: u32, pend: usize, o: u32, which: usize| {
            self.rails_run_on(self.end_node(p, pend as u32), p << 1 | pend as u32, &self.edge_recs[p as usize], o << 1 | which as u32)
        };
        let len = self.edge_len[e as usize];
        let (mut total, mut start, mut ends) = (len, 0.0, [(e, 0), (e, 1)]);
        for end in [0, 1] {
            let (steps, _) = self.walk_inline(e, end, f64::INFINITY, &[], same_off);
            let more: f64 = steps.iter().map(|&(o, ..)| self.edge_len[o as usize]).sum();
            total += more;
            if end == 0 {
                start = more;
            }
            if let Some(&(o, which, _)) = steps.last() {
                ends[end] = (o, 1 - which);
            }
        }
        Run { len: total, start, ends }
    }

    /// A route drawn beside a station can jog around its platforms and still belong to the same bundle.
    pub(super) fn same_bundle(&self, a: u32, b: u32) -> bool {
        let (ba, bb) = (self.edge_bundle[a as usize], self.edge_bundle[b as usize]);
        ba.is_some() && ba.id == bb.id
    }

    /// Passing tracks can be farther out than the narrowest pitch. Deleting inner tracks can exceed even the widest pitch.
    pub fn lane_gap_max(&self, a: &Lane, b: &Lane, joined: bool, k: f64) -> f64 {
        if joined {
            (TRACK_PITCH_MAX_M + LANE_SLACK_M) * k
        } else if self.same_bundle(a.piece, b.piece) {
            f64::INFINITY
        } else {
            LANE_GAP_M * k
        }
    }

    /// T-4031..T-4775: whether the pieces `d` (its end `end`) and `od` (its end `which`), meeting there with their rails
    /// running on (`rails_run_on`), are one track in every other respect a join keeps: both alike in state and count, kind
    /// and limit and ramp, running the same ways (T-3094, T-4033, set by the player T-4775), with the same tracks in the
    /// blueprint (T-4085), no track apart at the joint (T-4031, T-4067). Stored eases are not compared: a split cuts
    /// each track's profile and a join concatenates it (`joined_eases`), so eased pieces join as any others do (T-5427).
    fn alike_across(&self, d: &EdgeData, end: usize, od: &EdgeData, which: usize) -> bool {
        let flip = end == which;
        let (way, own) = (od.tracks.single_way(), d.tracks.single_way());
        let sense = if flip && matches!(way, 1 | 2) { 3 - way } else { way };
        let along = if flip { od.tracks.reversed() } else { od.tracks.clone() };
        let per = |t: &Tracks| t.recs().iter().map(|r| (r.planned, r.set)).collect::<Vec<_>>();
        let ways = |t: &Tracks| t.ways(self.right_hand);
        let unlike = (od.tracks.n() > 1 && ways(&along) != ways(&d.tracks)) || per(&along) != per(&d.tracks);
        let apart = d.tracks.apart_at(end) || od.tracks.apart_at(which);
        !(unlike || apart || od.built != d.built || od.off != d.off || od.tracks.n() != d.tracks.n() || od.kind != d.kind || sense != own || od.limit != d.limit || od.ramp != d.ramp)
    }

    /// T-5418b, T-5427: the stored records of pieces joined end to end into one with `keep`'s tracks, `parts` in the
    /// joined piece's order, each (piece, whether it runs against the joined piece, its tracks, how its line runs along
    /// the joined one, `lateral::beside_s`): the profiles concatenated, so no rail moves. None where a track would exceed
    /// the merge limit.
    pub fn joined_eases(&self, keep: &Tracks, parts: &[(u32, bool, &Tracks, &[[f64; 2]])]) -> Option<Vec<crate::track::lateral::TrackEase>> {
        let mut start = 0.0;
        let parts: Vec<crate::track::lateral::Part> = parts
            .iter()
            .map(|&(q, flip, t, along)| {
                let (len, from) = (self.edge_len[q as usize], start);
                start += crate::track::lateral::beside_s(along, len);
                let keys = t.recs().iter().map(|r| (r.key, keep.joined_key(t, r.key, flip))).collect();
                crate::track::lateral::Part { along, eases: t.eases(), len, start: from, flip, keys }
            })
            .collect();
        Some(crate::track::lateral::concat(&parts)).filter(|e| crate::track::lateral::fits(e))
    }

    /// T-5427 (`unjoin_near`'s rule for two pieces, and the old-save converter's): the records of piece `o` (its end
    /// `which`) joined at end `end` of `e` into one with `e`'s tracks, where the two are one track (`alike_across`) and
    /// those records fit on one piece; None where they cannot be joined.
    pub fn join_across(&self, e: u32, end: usize, o: u32, which: usize) -> Option<Vec<crate::track::lateral::TrackEase>> {
        let (d, od) = (self.edge_data(e)?, self.edge_data(o)?);
        let on = self.rails_run_on(self.end_node(e, end as u32), e << 1 | end as u32, &d.tracks, o << 1 | which as u32);
        if !on || !d.tracks.blueprint_nodes().is_empty() || !od.tracks.blueprint_nodes().is_empty() || !self.alike_across(&d, end, &od, which) {
            return None;
        }
        let (mine, theirs) = ((e, false, &d.tracks, &[][..]), (o, end == which, &od.tracks, &[][..]));
        self.joined_eases(&d.tracks, &if end == 0 { [theirs, mine] } else { [mine, theirs] })
    }

    /// T-244, T-1964, T-5418: the piece across inline node `end` of `e` and its end there, where the two can be joined
    /// into one (`join_across`); None at any other node.
    pub fn joint_joinable(&self, e: u32, end: usize) -> Option<(u32, u32)> {
        let (o, which) = self.inline_other(e, end)?;
        self.join_across(e, end, o, which).map(|_| (o, which as u32))
    }
}

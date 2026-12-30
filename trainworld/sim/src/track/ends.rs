//! T-5474, T-6114 (R3-R6, notes/T-5474.md): where every laid track's ends — route ends included — meet the rails across
//! their nodes, stored on it as one `TrackEase` record when it is laid (`TrackWorld::end_ops`) or first stored on load
//! (`TrackWorld::store_missing_ends`), so the map draws only stored profiles (`drawn.rs`). "Joined" means paired or
//! hand-linked, ways aside. A track end already on a rail it joins stays; one that is not is eased onto one, in this
//! order:
//! - **One track**: a track that connects (or is linked) to one track only of the straightest piece across meets it.
//! - **Rank**: a piece meeting one of as many tracks meets it track for track, in order across the node.
//! - **Nearest**: single track meeting several tracks of a piece whose end there it does not lay meets the nearest.
//!
//! Track it does not lay stays put; at each node single track is placed first, so a double meeting only single track
//! (no other of its tracks already on it) closes onto that single's line.

use std::collections::{HashMap, HashSet};

use super::compile::TrackId;
use super::drawn::Lead;
use super::lateral::{ease_sum, min_ramp_len, old_ramp, q, ramp_lens, LineOff, Shape, TrackEase};
use super::net::{EdgeData, EndsState, Network, NodePlace, Where};
use super::world::TrackRemap;

/// Placement precision, m: rails this close meet.
pub(crate) const MEET_M: f64 = 1e-3;
/// I5's join tolerance, m: a drawn gap this small is joined (polylines_tests.rs `JOIN_M`).
pub(crate) const LEAD_M: f64 = 0.5;

/// End moves owed per (piece, track key), m at its a and b, before they are stored.
type Owed = HashMap<(u32, u8), [LineOff; 2]>;

/// What an edit laid, marked by the code that lays the track (`Op::Laid`) for `end_eases`:
/// the track ends it laid (`edge << 1 | end`), and the joints where a piece took in track the edit laid (a lengthened
/// loop its newly doubled stretch): `(piece, chainage m, side)`, the piece's records whose window's `side` bound is the
/// joint (side 0: starting at it) losing their ramp there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaidEnds {
    pub ends: Vec<u32>,
    /// Track-specific laid ends `(edge << 1 | end, track_key)`: only the named track(s) at that piece end are laid.
    pub tracks: Vec<(u32, u8)>,
    /// Signed moves in the laid frame, before the station owns the push.
    pub moves: Vec<(u32, u8, LineOff)>,
    pub joints: Vec<(u32, f64, usize)>,
    /// T-6080: newly drawn strokes (pieces in a->b order) whose unset tracks carry ways from their ends (`carried_ways`).
    pub runs: Vec<Vec<u32>>,
    /// (Piece, reversed, key) in segment order, so only the added rail takes a way from its ends.
    pub added: Vec<Vec<(u32, bool, u8)>>,
    /// Set by a removal: the pieces it keeps only to hold a platform. Read off the op (`Network::moving`), never stored.
    pub stubs: Option<Vec<u32>>,
}

impl LaidEnds {
    /// A new alignment or a widened single lays the whole piece. Otherwise only new keys are laid.
    pub(crate) fn gained(net: &Network, piece: u32, data: &EdgeData) -> Self {
        let i = piece as usize;
        if !net.edge_ok(piece) || (net.edge_tracks[i] == 1 && data.tracks.n() >= 2)
            || net.edge_a[i] != data.a || net.edge_b[i] != data.b
            || net.pis.get(net.edge_pis[i]) != data.pis || net.laid_ramps(piece) != data.ramps || net.edge_shift[i] != data.shift
        {
            return Self::of(&[piece]);
        }
        let keys: Vec<_> = data.tracks.recs().iter().map(|r| r.key)
            .filter(|&k| net.edge_recs[i].slot_of(k).is_none()).collect();
        Self::tracks(piece, &keys)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ends.is_empty() && self.tracks.is_empty() && self.moves.is_empty() && self.joints.is_empty() && self.runs.is_empty() && self.added.is_empty()
    }

    pub(super) fn added_ends(run: &[(u32, bool, u8)]) -> [(u32, u8); 2] {
        let (a, rev_a, ka) = run[0];
        let (b, rev_b, kb) = run[run.len() - 1];
        [(a << 1 | rev_a as u32, ka), (b << 1 | !rev_b as u32, kb)]
    }

    /// Every end of `pieces`.
    pub fn of(pieces: &[u32]) -> Self {
        Self { ends: pieces.iter().flat_map(|&e| [e << 1, e << 1 | 1]).collect(), ..Default::default() }
    }

    /// Both ends of specific tracks (`keys`) on piece `piece`.
    pub fn tracks(piece: u32, keys: &[u8]) -> Self {
        Self {
            tracks: keys.iter().flat_map(|&k| [(piece << 1, k), (piece << 1 | 1, k)]).collect(),
            ..Default::default()
        }
    }

    /// T-6080: every end of `pieces`, also marked as one newly drawn run (`runs`) for lay-time way copying.
    pub fn run(pieces: &[u32]) -> Self {
        Self { runs: if pieces.is_empty() { vec![] } else { vec![pieces.to_vec()] }, ..Self::of(pieces) }
    }

    pub(crate) fn push(&mut self, other: &Self) {
        self.ends.extend_from_slice(&other.ends);
        self.tracks.extend_from_slice(&other.tracks);
        self.moves.extend_from_slice(&other.moves);
        self.joints.extend_from_slice(&other.joints);
        self.runs.extend(other.runs.iter().cloned());
        self.added.extend(other.added.iter().cloned());
    }

    pub(crate) fn follow_cut(&mut self, cut: &TrackRemap) {
        let TrackRemap::Split { edge, new_edge, len1, .. } = *cut else { return };
        let both_ends = self.ends.contains(&(edge << 1)) && self.ends.contains(&(edge << 1 | 1));
        for c in &mut self.ends {
            if let Some((np, _, Where::End(nw), _)) = cut.end(*c >> 1, 0, (*c & 1) as u8) {
                *c = np << 1 | nw as u32;
            }
        }
        if both_ends {
            self.ends.extend([edge << 1 | 1, new_edge << 1]);
        }
        let mut both_keys = vec![];
        for &(c, k) in &self.tracks {
            if c == (edge << 1) && !both_keys.contains(&k) && self.tracks.contains(&(edge << 1 | 1, k)) {
                both_keys.push(k);
            }
        }
        for (c, k) in &mut self.tracks {
            if let Some((np, nk, Where::End(nw), _)) = cut.end(*c >> 1, *k, (*c & 1) as u8) {
                (*c, *k) = (np << 1 | nw as u32, nk);
            }
        }
        for k in both_keys {
            self.tracks.extend([(edge << 1 | 1, k), (new_edge << 1, k)]);
        }
        for (c, k, _) in &mut self.moves {
            if let Some((np, nk, Where::End(nw), _)) = cut.end(*c >> 1, *k, (*c & 1) as u8) {
                (*c, *k) = (np << 1 | nw as u32, nk);
            }
        }
        for (p, s, side) in &mut self.joints {
            if *p == edge && ((*s > len1 + 1e-9) || ((*s - len1).abs() <= 1e-9 && *side == 0)) {
                if let Some((np, _, ns, _)) = cut.place(*p, 0, (*s).max(len1)) {
                    (*p, *s) = (np, ns);
                }
            }
        }
        for run in &mut self.runs {
            if let Some(i) = run.iter().position(|&p| p == edge) {
                run.insert(i + 1, new_edge);
            }
        }
        for run in &mut self.added {
            if let Some(i) = run.iter().position(|&(p, _, _)| p == edge) {
                let (_, rev, key) = run[i];
                run.insert(i + usize::from(!rev), (new_edge, rev, key));
            }
        }
    }
}

/// A track's end: its piece's end (`edge << 1 | end`) and key.
type TrackAt = (u32, u8);
#[derive(Clone, Default)]
pub(super) struct MeetingPairs {
    pub pieces: HashSet<u32>,
    nodes: std::collections::BTreeMap<u32, MeetingNode>,
}

#[derive(Clone, Default)]
struct MeetingNode {
    /// Where it is a planned node: the piece that runs on through it, and how far along.
    host: Option<(u32, f64)>,
    /// Its joined rails that met, and those apart that are to meet once a push moves them (`Network::wide_join`), with
    /// where each lay.
    joins: HashMap<[TrackAt; 2], Option<[LineOff; 2]>>,
}

impl MeetingPairs {
    pub(crate) fn follow_cut(&mut self, cut: &TrackRemap) {
        let TrackRemap::Split { edge, new_edge, len1, .. } = *cut else { return };
        if self.pieces.contains(&edge) {
            self.pieces.insert(new_edge);
        }
        for met in self.nodes.values_mut() {
            // Which ends of the piece at this node are the new piece's now.
            let moved = match met.host {
                Some((e, s)) if e == edge => {
                    if (s - len1).abs() <= MEET_M {
                        met.host = None;
                        [true, false]
                    } else if s > len1 {
                        met.host = Some((new_edge, s - len1));
                        [true, true]
                    } else {
                        continue;
                    }
                }
                _ => [false, true],
            };
            met.joins = met.joins.drain().map(|(mut pair, mut lay)| {
                for r in pair.iter_mut().filter(|r| r.0 >> 1 == edge && moved[(r.0 & 1) as usize]) {
                    r.0 = new_edge << 1 | r.0 & 1;
                }
                if pair[0] > pair[1] {
                    pair.reverse();
                    if let Some(l) = &mut lay { l.reverse(); }
                }
                (pair, lay)
            }).collect();
        }
    }
}

fn replace_end(recs: &mut Vec<TrackEase>, key: u8, len: f64, w: usize, cover: f64, by: LineOff) -> LineOff {
    let s = [0.0, len][w];
    let pos = if w == 0 { cover } else { len - cover };
    let target = by + ease_sum(recs, key, s);
    let mut flat = TrackEase::slide_to_end(key, [target; 2], [0.0, len], [len; 2], Shape::Smooth);
    let mut old_cut = None;
    let other = [len, 0.0][w];
    for r in recs.iter_mut().filter(|r| r.key == key && r.holds(s)) {
        // The platform's flat uses both amplitudes for one end. Leaving half creates a sliver on each shrink.
        if r.win[1 - w] != flat.win[1 - w] && r.is_flat() && r.pos == flat.pos && r.len == flat.len && r.shape == flat.shape {
            old_cut = Some(r.win[1 - w]);
            r.drop_end(0);
            r.drop_end(1);
        } else {
            // Only clear end w's ramp when its tail is already 0 at the far end (a split-off piece can carry a longer ramp).
            let mut only = *r;
            only.drop_end(1 - w);
            if !r.holds(other) || only.value(other).out() <= 1e-9 {
                r.drop_end(w);
            }
        }
    }
    if let Some(cut) = old_cut {
        // Uncover the original blend before sampling it at the new platform edge.
        for r in recs.iter_mut().filter(|r| r.key == key && r.win[w] == cut) {
            r.win[w] = flat.win[w];
        }
    }
    let mut delta = LineOff::left(target.gap(ease_sum(recs, key, pos)));
    if cover > 0.0 {
        if cover >= len {
            recs.retain(|r| r.key != key);
            delta = LineOff::ZERO;
        } else {
            // The ramp holds its initial value back to the joint so I3 can attribute it to this end.
            flat.hold(target, delta);
            let cut = q(pos);
            flat.win[1 - w] = cut;
            for r in recs.iter_mut().filter(|r| r.key == key) {
                r.win[w] = if w == 0 { r.win[w].max(cut) } else { r.win[w].min(cut) };
            }
            recs.retain(|r| r.key != key || !r.is_zero());
        }
        recs.push(flat);
    }
    delta
}

impl Network {
    fn joined_rails(&self, node: u32) -> impl Iterator<Item = [TrackAt; 2]> + '_ {
        self.joined_at(node).into_iter().map(|(a, b)| {
            let mut pair = [a, b].map(|(e, w, slot)| (e << 1 | w as u32, self.edge_recs[e as usize].recs()[slot].key));
            pair.sort_unstable();
            pair
        })
    }

    fn rails_at_join(&self, n: u32, pair: [TrackAt; 2]) -> [LineOff; 2] {
        pair.map(|(c, key)| self.track_off_at(c >> 1, key, self.port_s(n, c)))
    }

    pub(super) fn rail_gap_at_join(&self, n: u32, pair: [TrackAt; 2]) -> f64 {
        let [a, b] = self.rails_at_join(n, pair);
        self.off_across(n, pair[0].0, a, pair[1].0).gap(b).abs()
    }

    /// Whether `pair` is a stored join at node `n` between two pieces of 2+ tracks: its rails are to meet, where a single's
    /// onto a double can stay apart (its lead).
    fn wide_join(&self, n: u32, pair: [TrackAt; 2]) -> bool {
        let [a, b] = pair.map(|(c, key)| self.end_id_at(n, c >> 1, key, (c & 1) as usize));
        pair.iter().all(|r| self.edge_tracks[(r.0 >> 1) as usize] >= 2) && self.conns_at(n).binary_search(&(a.min(b), a.max(b))).is_ok()
    }

    pub(super) fn unmet_joins(&self, joined: &[[u32; 3]], over: f64) -> Vec<([u32; 3], [TrackAt; 2], [bool; 2])> {
        joined.iter().filter_map(|&join @ [node, a, b]| {
            let ends = self.node_ends(node);
            // A blueprint host meets its branch partway along the piece.
            let find = |id| ends.iter().find(|x| x.at.id == id);
            let pair = [find(a)?, find(b)?];
            let rails = pair.map(|x| (x.edge << 1 | x.w as u32, self.edge_recs[x.edge as usize].recs()[x.slot].key));
            let [left, right] = pair.map(|x| self.end_pos_m(node, x));
            // A later batch can replace the pair or remove one of its ends.
            (left.gap(right).abs() > over && self.wide_join(node, rails)).then(|| (join, rails, self.real_ends(node, rails)))
        }).collect()
    }

    /// Which of `rails` end at node `n`: at a planned node the host runs on through it.
    fn real_ends(&self, n: u32, rails: [TrackAt; 2]) -> [bool; 2] {
        rails.map(|(c, _)| self.end_node(c >> 1, c & 1) == n)
    }

    pub(super) fn stored_joins(&self) -> Vec<[u32; 3]> {
        (0..self.node_count() as u32)
            .filter(|&n| self.node_ok(n) && self.port_count(n) >= 2)
            .flat_map(|n| self.conns_at(n).iter().map(move |&(a, b)| [n, a, b]))
            .collect()
    }

    /// Ease unmet stored joins between 2+ track pieces once on load, without dropping any join.
    pub(super) fn meet_old_joins(&mut self) {
        let mut laid = LaidEnds::default();
        for (_, rails, real) in self.unmet_joins(&self.stored_joins(), LEAD_M) {
            laid.tracks.extend((0..2).filter(|&i| real[i]).map(|i| rails[i]));
        }
        if laid.tracks.is_empty() {
            return;
        }
        for (e, eases) in self.end_eases(&laid) {
            self.edge_recs[e as usize].set_eases(eases);
            self.touch.edges.push(e);
        }
        let touched = self.take_touch();
        if !touched.is_empty() {
            self.derive(&touched);
        }
    }

    /// Capture each node before its first push changes, including station removal before the spread batches.
    pub(super) fn meeting_pairs(&self, pieces: impl Iterator<Item = u32>, met: &mut MeetingPairs) {
        for e in pieces.filter(|&e| self.edge_ok(e) && met.pieces.insert(e)) {
            let planned = self.edge_recs[e as usize].blueprint_nodes().iter().map(|b| b.node);
            for n in [self.edge_a[e as usize], self.edge_b[e as usize]].into_iter().chain(planned) {
                met.nodes.entry(n).or_insert_with(|| MeetingNode {
                    host: self.blueprint_host(n).map(|(host, _, b)| (host, b.chainage())),
                    joins: self.joined_rails(n).filter_map(|p| {
                        if self.rail_gap_at_join(n, p) <= MEET_M { return Some((p, None)); }
                        self.wide_join(n, p).then(|| (p, Some(self.rails_at_join(n, p))))
                    }).collect(),
                });
            }
        }
    }

    /// Existing lead gaps stay open. A removal can also take tracks away, so match surviving joins by key.
    pub(super) fn stale_ends(&self, met: MeetingPairs) -> LaidEnds {
        let mut laid = LaidEnds::default();
        let mut mends = vec![];
        for (node, was) in met.nodes {
            let mut mend = vec![];
            for pair in self.joined_rails(node).filter(|&p| self.rail_gap_at_join(node, p) > MEET_M) {
                let Some(lay) = was.joins.get(&pair) else { continue };
                let real = self.real_ends(node, pair);
                // The extension follows the station, even when its old ramp outlives the last push.
                let mut follows = [1, 0].map(|from: usize| real[1 - from] && met.pieces.contains(&(pair[from].0 >> 1)));
                if let Some(lay) = lay {
                    if self.rails_at_join(node, pair).iter().zip(lay).all(|(now, was)| now.gap(*was).abs() <= MEET_M) {
                        continue;
                    }
                    if follows == [true; 2] { follows = self.end_to_lay(node, pair); }
                }
                // Built track that met has to meet again, or the edit is refused.
                let built = pair.iter().all(|r| self.edge_built[(r.0 >> 1) as usize]);
                let to = if lay.is_none() && built { &mut laid.tracks } else { &mut mend };
                to.extend((0..2).filter(|&i| follows[i]).map(|i| pair[i]));
            }
            if !mend.is_empty() { mends.push(mend); }
        }
        // No edit is refused for a curve too tight at a planned branch's join or one apart before it: that mend is left out.
        // Mostly all of them pass at once.
        let with = |laid: &LaidEnds, mends: &[Vec<TrackAt>]| {
            let mut all = laid.clone();
            all.tracks.extend(mends.iter().flatten());
            all
        };
        let all = with(&laid, &mends);
        if mends.is_empty() || !self.laid_tight(&all) {
            return all;
        }
        for mend in mends {
            let more = with(&laid, &[mend]);
            if !self.laid_tight(&more) { laid = more; }
        }
        laid
    }

    /// Of two joined ends a station pushes both of, those to lay again: the one that joins no other track at `n`, then the
    /// one eased off, as the other lies where its station pushes it.
    fn end_to_lay(&self, n: u32, pair: [TrackAt; 2]) -> [bool; 2] {
        let alone = pair.map(|r| self.joined_rails(n).filter(|p| p.contains(&r)).count() == 1);
        let eased = pair.map(|r| self.eased_end(r));
        [alone, eased].into_iter().find(|v| v[0] != v[1]).unwrap_or([true; 2])
    }

    fn eased_end(&self, (c, key): TrackAt) -> bool {
        let e = c >> 1;
        let laid = self.eases_laid(e);
        let eases = laid.as_deref().unwrap_or_else(|| self.edge_recs[e as usize].eases());
        ease_sum(eases, key, if c & 1 == 0 { 0.0 } else { self.edge_len[e as usize] }).out() > MEET_M
    }

    /// Track `t`'s offset at its piece's end `w` plus `owed`.
    fn end_off(&self, n: u32, t: TrackId, w: usize, owed: &Owed) -> LineOff {
        let tr = self.track(t);
        let s = self.port_s(n, tr.piece << 1 | w as u32);
        let base = self.track_rail(t).stored_at(s);
        if self.end_node(tr.piece, w as u32) == n { base + owed.get(&(tr.piece, tr.key)).map_or(LineOff::ZERO, |d| d[w]) } else { base }
    }

    /// Of ports `of` at node `n`, the one running most nearly straight on from port `j`.
    fn straightest(&self, n: u32, j: usize, of: impl Iterator<Item = usize>) -> Option<usize> {
        let p = self.ports_at(n);
        let heading = |i: usize| {
            let c = p.end[i];
            super::geom::pos_at(self.edge_pieces(c >> 1), self.port_s(n, c)).2 + (c & 1) as f64 * std::f64::consts::PI
        };
        let h = heading(j);
        of.max_by(|&a, &b| (-(heading(a) - h).cos()).total_cmp(&-(heading(b) - h).cos()))
    }

    /// T-7128: one-time load migration for saves below `BRANCH_BODY_LEVEL`. At each node of 3+ single ends with none
    /// marked, excludes crossover legs (`is_crossover` or `crossover_across`), compares remaining legs on the multi-end
    /// side a short way out (up to 25 m) against the lone end's extrapolated continuation, and marks every other leg on
    /// that side; on a remaining tie (symmetric Y) marks nothing. Also marks real single ends leaving a single-track
    /// blueprint host. Never touches `TrackRec::way`.
    pub(crate) fn mark_old_branches(&mut self) {
        const LOOK_M: f64 = 25.0;
        const TIE_RAD: f64 = 1e-3;
        let wrap = |a: f64| a.sin().atan2(a.cos());
        let heading_out = |e: u32, w: usize, dist: f64| {
            let len = self.edge_len[e as usize];
            let s = if w == 0 { dist.min(len) } else { (len - dist).max(0.0) };
            super::geom::pos_at(self.edge_pieces(e), s).2 + w as f64 * std::f64::consts::PI
        };
        let mut to_mark: Vec<(u32, usize)> = vec![];
        for n in 0..self.node_count() as u32 {
            if !self.node_ok(n) {
                continue;
            }
            let p = &self.node_ports[n as usize];
            if let Some((host, _, _)) = self.blueprint_host(n) {
                if self.edge_tracks[host as usize] == 1
                    && p.ends().iter().all(|&c| self.edge_tracks[(c >> 1) as usize] == 1)
                    && !p.ends().iter().any(|&c| self.edge_recs[(c >> 1) as usize].is_branch_end((c & 1) as usize))
                {
                    for &c in p.ends() {
                        to_mark.push((c >> 1, (c & 1) as usize));
                    }
                }
                continue;
            }
            if p.n < 3 {
                continue;
            }
            if (0..p.n as usize).any(|j| self.edge_tracks[(p.end[j] >> 1) as usize] != 1)
                || (0..p.n as usize).any(|j| self.edge_recs[(p.end[j] >> 1) as usize].is_branch_end((p.end[j] & 1) as usize))
            {
                continue;
            }
            let (mut s0, mut s1) = (vec![], vec![]);
            for j in 0..p.n as usize {
                if p.side[j] == 0 { s0.push(j); } else { s1.push(j); }
            }
            let (lone, many) = match (s0.len(), s1.len()) {
                (1, m) if m >= 2 => (s0[0], s1),
                (m, 1) if m >= 2 => (s1[0], s0),
                _ => continue,
            };
            let cands: Vec<usize> = many
                .iter()
                .copied()
                .filter(|&j| !self.edge_recs[(p.end[j] >> 1) as usize].is_crossover())
                .collect();
            let through = match cands.as_slice() {
                [] => continue,
                &[only] => only,
                _ => {
                    let lc = p.end[lone];
                    let (le, lw) = (lc >> 1, (lc & 1) as usize);
                    let lone_len = self.edge_len[le as usize];
                    let h_lone_0 = heading_out(le, lw, 0.0);
                    let mut scored: Vec<(usize, f64)> = cands
                        .iter()
                        .map(|&j| {
                            let c = p.end[j];
                            let (ce, cw) = (c >> 1, (c & 1) as usize);
                            let d = LOOK_M.min(self.edge_len[ce as usize]).min(lone_len);
                            let h_lone_d = heading_out(le, lw, d);
                            let expected = h_lone_0 + std::f64::consts::PI + wrap(h_lone_0 - h_lone_d);
                            let err = wrap(heading_out(ce, cw, d) - expected).abs();
                            (j, err)
                        })
                        .collect();
                    scored.sort_by(|a, b| a.1.total_cmp(&b.1));
                    if (scored[1].1 - scored[0].1).abs() < TIE_RAD {
                        let non_xo: Vec<usize> = scored
                            .iter()
                            .take_while(|&&(_, e)| (e - scored[0].1).abs() < TIE_RAD)
                            .map(|&(j, _)| j)
                            .filter(|&j| !self.crossover_across(p.end[j] >> 1))
                            .collect();
                        if non_xo.len() == 1 { non_xo[0] } else { continue }
                    } else {
                        scored[0].0
                    }
                }
            };
            for j in many {
                if j != through {
                    let c = p.end[j];
                    to_mark.push((c >> 1, (c & 1) as usize));
                }
            }
        }
        for (e, w) in to_mark {
            self.edge_recs[e as usize].mark_branch(w, true);
        }
    }

    /// The track ends across node `n` that track end `x` (an index into its `ends`) connects to: its hand links where it
    /// is linked, else its pairs (`pairs`, ways aside, for end placement) or its moves either way (`None`, for leads);
    /// as (port, track).
    fn reached(&self, n: u32, x: usize, pairs: Option<&super::bundle_ways::At>) -> Vec<(usize, TrackId)> {
        let (p, nt) = (self.ports_at(n), self.node_compiled(n));
        let end = self.end_at(n, &nt.ends[x]);
        let j = end.port as usize;
        let t = nt.ends[x].track;
        let (c, tr) = (p.end[j], self.track(t));
        let mut v: Vec<(usize, TrackId)> = if end.linked {
            let slot = self.edge_recs[tr.piece as usize].slot_of(tr.key).map_or(usize::MAX, |s| s as usize);
            self.linked_ends(c, slot)
                .into_iter()
                .filter_map(|(o, s)| {
                    let key = self.edge_recs[(o >> 1) as usize].recs().get(s)?.key;
                    Some((self.ports_at(n).find(o >> 1, o & 1)?, self.piece_tracks(o >> 1).find(|&u| self.track(u).key == key)?))
                })
                .collect()
        } else if let Some(at) = pairs {
            let slot = self.edge_recs[tr.piece as usize].slot_of(tr.key).map_or(usize::MAX, |s| s as usize);
            let w = (c & 1) as usize;
            at.ends
                .iter()
                .position(|o| o.edge == tr.piece && o.w == w && o.slot == slot)
                .into_iter()
                .flat_map(|i| &at.conn[i])
                .filter_map(|&y| {
                    let o = &at.ends[y];
                    let key = self.edge_recs[o.edge as usize].recs().get(o.slot)?.key;
                    Some((o.at.port as usize, self.piece_tracks(o.edge).find(|&u| self.track(u).key == key)?))
                })
                .collect()
        } else {
            self.end_moves(n, x).map(|y| (self.end_at(n, &nt.ends[y]).port as usize, nt.ends[y].track)).collect()
        };
        v.retain(|&(q, _)| p.side[q] != p.side[j]);
        v.sort_unstable_by_key(|&(q, u)| (q, u.0));
        v.dedup();
        v
    }

    /// Where track end `x` of node `n` should meet across it (node heading), None where it stays.
    fn end_target(&self, n: u32, x: usize, pairs: &super::bundle_ways::At, ends: &HashSet<u32>, owed: &Owed) -> Option<NodePlace> {
        let (p, nt) = (self.ports_at(n), self.node_compiled(n));
        let (j, t) = (self.end_at(n, &nt.ends[x]).port as usize, nt.ends[x].track);
        let at = |q: usize, u: TrackId| self.place_of(n, q, self.end_off(n, u, (p.end[q] & 1) as usize, owed));
        let count = |q: usize| self.edge_tracks[(p.end[q] >> 1) as usize];
        let cands = self.reached(n, x, Some(pairs));
        let mine = at(j, t);
        if cands.is_empty() || cands.iter().any(|&(q, u)| at(q, u).gap(mine).abs() <= MEET_M) {
            return None;
        }
        let q = self.straightest(n, j, cands.iter().map(|c| c.0))?;
        let on_q: Vec<TrackId> = cands.iter().filter(|c| c.0 == q).map(|c| c.1).collect();
        let ranked = |k: usize| {
            let mut v: Vec<(TrackId, NodePlace)> = self.piece_tracks(p.end[k] >> 1).map(|u| (u, at(k, u))).collect();
            v.sort_by(|a, b| b.1.node_left_m().total_cmp(&a.1.node_left_m()));
            v
        };
        if let [u] = on_q[..] {
            Some(at(q, u))
        } else if count(q) == count(j) {
            let r = ranked(j).iter().position(|v| v.0 == t)?;
            ranked(q).get(r).map(|&(_, off)| off)
        } else if count(j) == 1 && !ends.contains(&p.end[q]) {
            on_q.iter()
                .map(|&u| at(q, u))
                .min_by(|a, b| a.gap(mine).abs().total_cmp(&b.gap(mine).abs()))
        } else {
            None
        }
    }

    /// Free room past each end's cover, whether a platform stands on the piece, and each end's cover.
    pub(crate) fn end_room(&self, e: u32) -> ([f64; 2], bool, [f64; 2]) {
        let len = self.edge_len[e as usize];
        let mut room = [len, len];
        let mut cover = [0.0_f64; 2];
        let mut has_plat = false;
        let mut span = |a: f64, b: f64| {
            has_plat = true;
            for (w, (start, stop)) in [(a, b), (len - b, len - a)].into_iter().enumerate() {
                if start <= 0.0 {
                    cover[w] = cover[w].max(stop.min(len));
                } else {
                    room[w] = room[w].min(start);
                }
            }
        };
        for p in self.platforms_on(e, 0.0) {
            let half = self.platform_len(p.node) as f64 / 2.0;
            span(p.mid - half, p.mid + half);
        }
        for w in 0..2u32 {
            let m = self.end_node(e, w);
            if !self.node_ok(m) || self.platform_len(m) == 0 {
                continue;
            }
            let reach = self.platform_reach(m);
            if w == 0 { span(0.0, reach); } else { span(len - reach, len); }
        }
        ([0, 1].map(|w| (room[w] - cover[w]).max(0.0)), has_plat, cover)
    }

    /// Of the pieces `laid` names, those whose stored records change, each with its whole new list: every laid end
    /// eased onto the track it meets (`end_target`), each track's two ends in one record laid by
    /// `ramp_lens`. An end eased again, and a joint where kept track took in laid track, has the ramps that sat there
    /// replaced, not stacked.
    pub fn end_eases(&self, laid: &LaidEnds) -> Vec<(u32, Vec<TrackEase>)> {
        let live = |e: u32| self.edge_ok(e);
        let ends: HashSet<u32> = laid.ends.iter().copied().filter(|&c| live(c >> 1)).collect();
        let track_ends: HashSet<(u32, u8)> = laid.tracks.iter().copied().filter(|&(c, _)| live(c >> 1)).collect();
        let mut nodes: Vec<u32> = ends
            .iter()
            .copied()
            .chain(track_ends.iter().map(|&(c, _)| c))
            .map(|c| self.end_node(c >> 1, c & 1))
            .filter(|&n| self.node_ok(n) && self.port_count(n) >= 2)
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        let push_free = self.ends_state == EndsState::PushFree;
        let mut rooms = HashMap::new();
        let mut room_of = |e: u32| *rooms.entry(e).or_insert_with(|| self.end_room(e));
        let mut owed = Owed::new();
        for &(c, key, by) in laid.moves.iter().filter(|&&(c, _, _)| live(c >> 1)) {
            owed.entry((c >> 1, key)).or_default()[(c & 1) as usize] = by;
        }
        for n in nodes {
            let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
            let pairs = self.node_at(n);
            let single = |c: u32| self.edge_tracks[(c >> 1) as usize] == 1;
            let mut order: Vec<_> = nt.ends.iter().enumerate()
                .filter_map(|(x, te)| {
                    // A virtual end supplies a target but never owes an ease on the host.
                    let j = te.port.real(p)?;
                    let c = p.end[j];
                    (ends.contains(&c) || track_ends.contains(&(c, self.track(te.track).key))).then_some((x, j))
                })
                .collect();
            if push_free {
                // Only room before the first platform counts when choosing which end should move.
                let mut free_at = |c: u32| {
                    let (room, _, cover) = room_of(c >> 1);
                    let w = (c & 1) as usize;
                    if cover[w] > 0.0 { 0.0 } else { room[w] }
                };
                order.sort_by(|&(_, a), &(_, b)| {
                    let (ca, cb) = (p.end[a], p.end[b]);
                    (!single(ca)).cmp(&(!single(cb))).then_with(|| free_at(cb).total_cmp(&free_at(ca)))
                });
            } else {
                order.sort_by_key(|&(_, j)| !single(p.end[j]));
            }
            for (x, j) in order {
                let (t, w) = (nt.ends[x].track, (p.end[j] & 1) as usize);
                let Some(v) = self.end_target(n, x, &pairs, &ends, &owed) else { continue };
                let by = LineOff::left(self.off_for(n, j, v).gap(self.end_off(n, t, w, &owed)));
                let id = (p.end[j] >> 1, self.track(t).key);
                owed.entry(id).or_default()[w] += by;
            }
        }
        let mut pieces: Vec<u32> = owed.keys().map(|k| k.0).chain(laid.joints.iter().map(|j| j.0).filter(|&e| live(e))).collect();
        pieces.sort_unstable();
        pieces.dedup();
        let mut out = vec![];
        for e in pieces {
            let (len, n) = (self.edge_len[e as usize], self.edge_tracks[e as usize] as usize);
            let tracks = &self.edge_recs[e as usize];
            let was = self.eases_laid(e).map_or_else(|| tracks.eases().to_vec(), |r| r.to_vec());
            let mut recs = was.clone();
            for &(_, at, side) in laid.joints.iter().filter(|j| j.0 == e) {
                recs.iter_mut().filter(|r| (r.win_m()[side] - at).abs() <= MEET_M).for_each(|r| r.drop_end(side));
            }
            let mut keys: Vec<(u8, [LineOff; 2])> = owed.iter().filter(|o| o.0 .0 == e).map(|o| (o.0 .1, *o.1)).collect();
            keys.sort_unstable_by_key(|k| k.0);
            let (room, has_plat, cover) = if push_free { room_of(e) } else { ([len, len], false, [0.0; 2]) };
            let pos = [cover[0], len - cover[1]];
            let mut jump = [0.0_f64; 2];
            for (key, d) in &mut keys {
                let key = *key;
                let owes = [0, 1].map(|w| d[w].out() > 1e-4 || (cover[w] > 0.0
                    && laid.moves.iter().any(|&(c, k, _)| (c, k) == (e << 1 | w as u32, key))));
                if !owes[0] && !owes[1] {
                    continue;
                }
                // A single needs both offsets in one blend even when the ends were laid separately.
                if n == 1 && cover == [0.0; 2] {
                    for r in recs.iter_mut().filter(|r| r.key == key && r.holds(0.0) && r.holds(len)) {
                        d[0] += r.value(0.0);
                        d[1] += r.value(len);
                        r.drop_end(0);
                        r.drop_end(1);
                    }
                }
                for w in (0..2).filter(|&w| owes[w]) {
                    d[w] = replace_end(&mut recs, key, len, w, cover[w], d[w]);
                }
                jump = [0, 1].map(|w| jump[w].max(d[w].out()));
            }
            // Blend wider ends only where the ramps meet. Longer pieces return to their own pitch.
            let wider_ends = || {
                let mut delta = [[LineOff::ZERO; 2]; super::tracks::MAX_TRACKS];
                for &(key, d) in &keys {
                    delta[key as usize] = d;
                }
                let pitch = tracks.pitch_m();
                let at = |slot: usize, w: usize| tracks.slot_off_m(slot) + delta[tracks.recs()[slot].key as usize][w];
                (1..n).all(|s| (0..2).all(|w| at(s - 1, w).gap(at(s, w)) > pitch))
            };
            let mut shared = ramp_lens(jump, len, |total| !has_plat && (n == 1 || (total >= len && wider_ends())));
            if push_free && has_plat {
                let r_min = self.edge_kind[e as usize].spec().min_radius;
                for k in 0..2 {
                    let floor = min_ramp_len(jump[k], r_min);
                    shared[k] = shared[k].min(room[k].max(floor)).min(len - cover[k]);
                }
            }
            for (key, d) in keys {
                let (shape, rlen) = if push_free { (Shape::Smooth, shared) } else { old_ramp(n, d, len) };
                if d.iter().any(|v| v.out() > 1e-4) && rlen.iter().any(|&r| r > 1e-6) {
                    recs.push(TrackEase::slide_to_end(key, d, pos, rlen, shape));
                }
            }
            recs.retain(TrackEase::has_ramp);
            if recs != was {
                out.push((e, recs));
            }
        }
        out
    }

    /// The lead links at the end nodes of `pieces` (R9, I5: every stored move is drawn). A move between track ends
    /// that do not meet across a node gets one lead, along the piece of the end more tracks reach (the higher piece end
    /// on a tie). A single's move onto a wider piece always runs along the wider one.
    pub fn leads_at(&self, pieces: &[u32]) -> Vec<Lead> {
        let mut nodes: Vec<u32> = pieces.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| self.piece_nodes(e)).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut out = vec![];
        for n in nodes.into_iter().filter(|&n| self.node_ok(n)) {
            let (p, nt) = (self.ports_at(n), self.node_compiled(n));
            let count = |q: usize| self.edge_tracks[(p.end[q] >> 1) as usize];
            for (x, te) in nt.ends.iter().enumerate() {
                let j = self.end_at(n, te).port as usize;
                let t = te.track;
                let c = p.end[j];
                let reached = self.reached(n, x, None);
                let fan = |q: usize, u: TrackId| nt.ends.iter().position(|e| e.track == u && self.end_at(n, e).port as usize == q).map_or(0, |y| self.reached(n, y, None).len());
                let mine = (reached.len(), c);
                let onto = reached.iter().copied().filter(|&(q, u)| match (count(j) == 1, count(q) == 1) {
                    (true, false) => true,
                    (false, true) => false,
                    _ => (fan(q, u), p.end[q]) > mine,
                });
                for (q, u) in onto {
                    let drawn = |tr_id: TrackId, w: usize| {
                        let tr = self.track(tr_id);
                        let s = self.port_s(n, tr.piece << 1 | w as u32);
                        self.track_off_at(tr.piece, tr.key, s)
                    };
                    let from = self.off_for(n, q, self.place_of(n, j, drawn(t, (c & 1) as usize)));
                    let to = drawn(u, (p.end[q] & 1) as usize);
                    if to.gap(from).abs() > LEAD_M {
                        out.push(Lead { node: n, piece: p.end[q] >> 1, single: c >> 1, track: t, to_track: u, end: (p.end[q] & 1) as u8, from, to });
                    }
                }
            }
        }
        out
    }

    /// The tracks across node `n` that `track`'s end (`end`: 0 a, 1 b) on `piece` moves to (`reached` with `None`).
    pub(crate) fn reached_tracks(&self, n: u32, piece: u32, end: u8, track: TrackId) -> Vec<TrackId> {
        if !self.node_ok(n) {
            return vec![];
        }
        let (p, nt) = (self.ports_at(n), self.node_compiled(n));
        let target = piece << 1 | end as u32;
        let Some(x) = nt.ends.iter().position(|te| te.track == track && p.end[self.end_at(n, te).port as usize] == target) else {
            return vec![];
        };
        self.reached(n, x, None).into_iter().map(|(_, u)| u).collect()
    }
}

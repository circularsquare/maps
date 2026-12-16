//! T-5474, T-6114 (R3-R6, notes/T-5474.md): where every laid track's ends — route ends included — meet the rails across
//! their nodes, stored on it as one `TrackEase` record when it is laid (`TrackWorld::end_ops`) or first stored on load
//! (`TrackWorld::store_missing_ends`), so the map draws only stored profiles (`drawn.rs`). "Joined" means paired or
//! hand-linked, ways aside. A track end already on a rail it joins stays; one that is not is eased onto one, in this
//! order:
//! - **Join**: single track whose end has a join that counts meets the outermost track across on the join's side.
//! - **One track**: a track that connects (or is linked by hand) to one track only of the straightest piece across meets it.
//! - **Rank**: a piece meeting one of as many tracks meets it track for track, in order across the node.
//! - **Nearest**: single track meeting several tracks of a piece whose end there it does not lay meets the nearest.
//!
//! Track it does not lay stays put; at each node single track is placed first, so a double meeting only single track
//! (no other of its tracks already on it) closes onto that single's line.

use std::collections::{HashMap, HashSet};

use super::compile::{TrackId, WAY_AB, WAY_BA};
use super::drawn::Lead;
use super::geom;
use super::lateral::{fits, min_ramp_len, old_ramp, ramp_lens, Shape, TrackEase};
use super::net::{EdgeData, EndsState, Join, Network};
use super::params::TRACK_PITCH_M;

/// Placement precision, m: rails this close meet.
pub(crate) const MEET_M: f64 = 1e-3;
/// I5's join tolerance, m: a drawn gap this small is joined (polylines_tests.rs `JOIN_M`).
pub(crate) const LEAD_M: f64 = 0.5;

/// Which rail frame `end_eases` reads on both sides of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndFrame {
    /// Station-free offsets for tests of stored geometry.
    Laid,
    /// Edits, sketches and mends meet the same drawn rail.
    Drawn,
}

/// End moves owed per (piece, track key), m at its a and b, before they are stored.
type Owed = HashMap<(u32, u8), [f64; 2]>;

/// What an edit laid, marked by the code that lays the track (`Op::Laid`) for `end_eases`:
/// the track ends it laid (`edge << 1 | end`), and the joints where a piece took in track the edit laid (a lengthened
/// loop its newly doubled stretch): `(piece, chainage m, side)`, the piece's records whose window's `side` bound is the
/// joint (side 0: starting at it) losing their ramp there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LaidEnds {
    pub ends: Vec<u32>,
    /// Track-specific laid ends `(edge << 1 | end, track_key)`: only the named track(s) at that piece end are laid.
    pub tracks: Vec<(u32, u8)>,
    pub joints: Vec<(u32, f64, usize)>,
    /// T-6080: newly drawn strokes (pieces in a->b order) whose unset tracks carry ways from their ends (`carried_ways`).
    pub runs: Vec<Vec<u32>>,
}

impl LaidEnds {
    /// A new alignment or a widened single lays the whole piece. Otherwise only new keys are laid.
    pub(crate) fn gained(net: &Network, piece: u32, data: &EdgeData) -> Self {
        let i = piece as usize;
        if !net.edge_ok(piece) || (net.edge_tracks[i] == 1 && data.tracks.n() >= 2)
            || net.edge_a[i] != data.a || net.edge_b[i] != data.b
            || net.pis.get(net.edge_pis[i]) != data.pis || net.edge_thru[i] != data.thru
        {
            return Self::of(&[piece]);
        }
        let keys: Vec<_> = data.tracks.recs().iter().map(|r| r.key)
            .filter(|&k| net.edge_recs[i].slot_of(k).is_none()).collect();
        Self::tracks(piece, &keys)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.ends.is_empty() && self.tracks.is_empty() && self.joints.is_empty() && self.runs.is_empty()
    }

    /// Every end of `pieces`.
    pub fn of(pieces: &[u32]) -> Self {
        Self { ends: pieces.iter().flat_map(|&e| [e << 1, e << 1 | 1]).collect(), tracks: vec![], joints: vec![], runs: vec![] }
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
        Self { ends: pieces.iter().flat_map(|&e| [e << 1, e << 1 | 1]).collect(), tracks: vec![], joints: vec![], runs: if pieces.is_empty() { vec![] } else { vec![pieces.to_vec()] } }
    }
}

type RailEnd = (u32, u8);
#[derive(Clone, Default)]
pub(super) struct MeetingPairs {
    pub pieces: HashSet<u32>,
    nodes: std::collections::BTreeMap<u32, HashSet<[RailEnd; 2]>>,
}

impl Network {
    fn joined_rails(&self, node: u32) -> impl Iterator<Item = [RailEnd; 2]> + '_ {
        self.joined_at(node).into_iter().map(|(a, b)| {
            let mut pair = [a, b].map(|(e, w, slot)| (e << 1 | w as u32, self.edge_recs[e as usize].recs()[slot].key));
            pair.sort_unstable();
            pair
        })
    }

    pub(super) fn rail_gap_at_join(&self, pair: [RailEnd; 2]) -> f64 {
        let [a, b] = pair.map(|(c, key)| {
            let rail = self.rail(c >> 1, key);
            if c & 1 == 0 { rail.off_at(0.0) } else { -rail.off_at(rail.len()) }
        });
        (a + b).abs()
    }

    /// Capture each node before its first push changes, including station removal before the spread batches.
    pub(super) fn meeting_pairs(&self, pieces: impl Iterator<Item = u32>, met: &mut MeetingPairs) {
        for e in pieces.filter(|&e| self.edge_ok(e) && met.pieces.insert(e)) {
            for n in [self.edge_a[e as usize], self.edge_b[e as usize]] {
                met.nodes.entry(n).or_insert_with(|| self.joined_rails(n).filter(|&p| self.rail_gap_at_join(p) <= MEET_M).collect());
            }
        }
    }

    /// Existing lead gaps stay open. A removal can also take tracks away, so match surviving joins by key.
    pub(super) fn stale_ends(&self, met: MeetingPairs) -> LaidEnds {
        let mut laid = LaidEnds::default();
        for (node, pairs) in met.nodes {
            for pair @ [a, b] in self.joined_rails(node) {
                if pairs.contains(&pair) && self.rail_gap_at_join(pair) > MEET_M {
                    // The extension follows the station, even when its old ramp outlives the last push.
                    for (from, to) in [(a, b), (b, a)] {
                        if met.pieces.contains(&(from.0 >> 1)) {
                            laid.tracks.push(to);
                        }
                    }
                }
            }
        }
        laid
    }

    /// Track `t`'s offset at its piece's end `w` in `frame`, plus `owed`.
    fn end_off(&self, t: TrackId, w: usize, owed: &Owed, frame: EndFrame) -> f64 {
        let tr = self.track(t);
        let s = if w == 0 { 0.0 } else { self.edge_len[tr.piece as usize] };
        let base = match frame {
            EndFrame::Laid => self.track_laid_at(tr.piece, tr.key, s),
            EndFrame::Drawn => self.track_rail(t).stored_at(s),
        };
        base + owed.get(&(tr.piece, tr.key)).map_or(0.0, |d| d[w])
    }

    /// The heading leaving node-side end `c` (`edge << 1 | end`) along its piece.
    fn out_heading(&self, c: u32) -> f64 {
        let (e, w) = (c >> 1, c & 1);
        let pcs = self.edge_pieces(e);
        if w == 0 { geom::pos_at(pcs, 0.0).2 } else { geom::pos_at(pcs, self.edge_len[e as usize]).2 + std::f64::consts::PI }
    }

    /// Of ports `of` at node `n`, the one running most nearly straight on from port `j`.
    fn straightest(&self, n: u32, j: usize, of: impl Iterator<Item = usize>) -> Option<usize> {
        let p = &self.node_ports[n as usize];
        let h = self.out_heading(p.end[j]);
        of.max_by(|&a, &b| (-(self.out_heading(p.end[a]) - h).cos()).total_cmp(&-(self.out_heading(p.end[b]) - h).cos()))
    }

    /// A track's offset at node `n`'s port `j` as seen along the node's heading is `sign * off` (as `compile_node`).
    pub(super) fn port_sign(&self, n: u32, j: usize) -> f64 {
        let p = &self.node_ports[n as usize];
        if (p.end[j] & 1 == 0) == (p.side[j] == 1) { 1.0 } else { -1.0 }
    }

    /// The track ends across node `n` that track end `x` (an index into its `ends`) connects to: its hand links where it
    /// is linked, else its pairs (`pairs`, ways aside, for end placement) or its moves either way (`None`, for leads);
    /// as (port, track).
    fn reached(&self, n: u32, x: usize, pairs: Option<&super::bundle_ways::At>) -> Vec<(usize, TrackId)> {
        let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
        let Some(j) = nt.ends[x].port.real(p) else { return vec![] };
        let t = nt.ends[x].track;
        let (c, tr) = (p.end[j], self.track(t));
        let mut v: Vec<(usize, TrackId)> = if tr.linked[(c & 1) as usize] {
            let slot = self.edge_recs[tr.piece as usize].slot_of(tr.key).map_or(usize::MAX, |s| s as usize);
            self.linked_ends(c, slot)
                .into_iter()
                .filter_map(|(o, s)| {
                    let key = self.edge_recs[(o >> 1) as usize].recs().get(s)?.key;
                    Some((p.find(o >> 1, o & 1)?, self.piece_tracks(o >> 1).find(|&u| self.track(u).key == key)?))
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
            self.end_moves(n, x).filter_map(|y| Some((nt.ends[y].port.real(p)?, nt.ends[y].track))).collect()
        };
        v.retain(|&(q, _)| p.side[q] != p.side[j]);
        v.sort_unstable_by_key(|&(q, u)| (q, u.0));
        v.dedup();
        v
    }

    /// Whether single track `t`, at its end `c`, holds an adjacent wider piece's other tracks apart when laid
    /// (`end_target`): a two-way single whose side join counts.
    fn holds_double_apart(&self, c: u32, t: TrackId) -> bool {
        self.track(t).way == WAY_AB | WAY_BA && self.side_join_applies(c)
    }

    /// Where track end `x` of node `n` should meet across it (in `frame`, node heading), None where it stays.
    fn end_target(&self, n: u32, x: usize, pairs: &super::bundle_ways::At, ends: &HashSet<u32>, owed: &Owed, frame: EndFrame) -> Option<f64> {
        let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
        let (j, t) = (nt.ends[x].port.real(p)?, nt.ends[x].track);
        let (c, tr) = (p.end[j], self.track(t));
        let at = |q: usize, u: TrackId| self.port_sign(n, q) * self.end_off(u, (p.end[q] & 1) as usize, owed, frame);
        let count = |q: usize| self.edge_tracks[(p.end[q] >> 1) as usize];
        let cands = self.reached(n, x, Some(pairs));
        let mine = at(j, t);
        if cands.is_empty() || cands.iter().any(|&(q, u)| (at(q, u) - mine).abs() <= MEET_M) {
            return None;
        }
        if count(j) == 1 && !tr.linked[(c & 1) as usize] && self.side_join_applies(c) {
            let left = self.end_join(c) == Join::Left;
            let side = if p.side[j] == 1 { 1.0 } else { -1.0 };
            let picked = (0..p.n as usize)
                .filter(|&q| p.side[q] != p.side[j] && count(q) >= 2)
                .flat_map(|q| self.piece_tracks(p.end[q] >> 1).map(move |u| (q, u)))
                .map(|(q, u)| side * at(q, u))
                .reduce(|a, b| if (left && b > a) || (!left && b < a) { b } else { a });
            return Some(match picked {
                Some(val) => side * val,
                None => side * if left { TRACK_PITCH_M / 2.0 } else { -TRACK_PITCH_M / 2.0 },
            });
        }
        let q = self.straightest(n, j, cands.iter().map(|c| c.0))?;
        let on_q: Vec<TrackId> = cands.iter().filter(|c| c.0 == q).map(|c| c.1).collect();
        let ranked = |k: usize| {
            let mut v: Vec<(TrackId, f64)> = self.piece_tracks(p.end[k] >> 1).map(|u| (u, at(k, u))).collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v
        };
        if let [u] = on_q[..] {
            let onto = at(q, u);
            // (a two-way side-joined single holds a wider piece's other tracks apart when one is already on it;
            // otherwise it closes onto the single, as a passing loop beside the single it was laid off)
            let none = Owed::new();
            let stored = |o: TrackId| self.port_sign(n, j) * self.end_off(o, (c & 1) as usize, &none, frame);
            let kept = count(j) >= 2 && count(q) == 1 && self.holds_double_apart(p.end[q], u) && self.piece_tracks(p.end[j] >> 1).any(|o| (stored(o) - onto).abs() <= MEET_M);
            (!kept).then_some(onto)
        } else if count(q) == count(j) {
            let r = ranked(j).iter().position(|v| v.0 == t)?;
            ranked(q).get(r).map(|&(_, off)| off)
        } else if count(j) == 1 && !ends.contains(&p.end[q]) {
            on_q.iter()
                .map(|&u| at(q, u))
                .min_by(|a, b| (a - mine).abs().total_cmp(&(b - mine).abs()))
        } else {
            None
        }
    }

    /// Distance from each end of piece `e` to the first platform on `e` (including platforms running on from an
    /// adjacent piece and stations standing on either end node), and whether any platform stands on `e`. Returns
    /// `([len, len], false)` when none.
    pub(crate) fn end_room(&self, e: u32) -> ([f64; 2], bool) {
        let len = self.edge_len[e as usize];
        let mut room = [len, len];
        let mut has_plat = false;
        for p in self.platforms_on(e, 0.0) {
            has_plat = true;
            let half = self.platform_len(p.node) as f64 / 2.0;
            room[0] = room[0].min((p.mid - half).clamp(0.0, len));
            room[1] = room[1].min((len - (p.mid + half)).clamp(0.0, len));
        }
        for w in 0..2u32 {
            let m = self.end_node(e, w);
            if !self.node_ok(m) || self.platform_len(m) == 0 {
                continue;
            }
            has_plat = true;
            let reach = self.platform_reach(m);
            room[w as usize] = 0.0;
            room[1 - w as usize] = room[1 - w as usize].min((len - reach).clamp(0.0, len));
        }
        (room, has_plat)
    }

    /// Of the pieces `laid` names, those whose stored records change, each with its whole new list: every laid end
    /// eased onto the track it meets (`end_target`, in `frame`), each track's two ends in one record laid by
    /// `ramp_lens`. An end eased again, and a joint where kept track took in laid track, has the ramps that sat there
    /// replaced, not stacked.
    pub fn end_eases(&self, laid: &LaidEnds, frame: EndFrame) -> Vec<(u32, Vec<TrackEase>)> {
        let live = |e: u32| self.edge_ok(e);
        let ends: HashSet<u32> = laid.ends.iter().copied().filter(|&c| live(c >> 1)).collect();
        let track_ends: HashSet<(u32, u8)> = laid.tracks.iter().copied().filter(|&(c, _)| live(c >> 1)).collect();
        let mut nodes: Vec<u32> = ends
            .iter()
            .copied()
            .chain(track_ends.iter().map(|&(c, _)| c))
            .map(|c| self.end_node(c >> 1, c & 1))
            .filter(|&n| self.node_ok(n) && self.node_ports[n as usize].n >= 2)
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        let push_free = self.ends_state == EndsState::PushFree;
        let mut rooms: HashMap<u32, ([f64; 2], bool)> = HashMap::new();
        let mut room_of = |e: u32| -> ([f64; 2], bool) { *rooms.entry(e).or_insert_with(|| self.end_room(e)) };
        let mut owed = Owed::new();
        for n in nodes {
            let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
            let pairs = self.node_at(n);
            let single = |c: u32| self.edge_tracks[(c >> 1) as usize] == 1;
            let mut order: Vec<_> = nt.ends.iter().enumerate()
                .filter_map(|(x, te)| {
                    let j = te.port.real(p)?;
                    let c = p.end[j];
                    (ends.contains(&c) || track_ends.contains(&(c, self.track(te.track).key))).then_some((x, j))
                })
                .collect();
            if push_free {
                order.sort_by(|&(_, a), &(_, b)| {
                    let (ca, cb) = (p.end[a], p.end[b]);
                    (!single(ca)).cmp(&(!single(cb))).then_with(|| {
                        let ra = room_of(ca >> 1).0[(ca & 1) as usize];
                        let rb = room_of(cb >> 1).0[(cb & 1) as usize];
                        rb.total_cmp(&ra)
                    })
                });
            } else {
                order.sort_by_key(|&(_, j)| !single(p.end[j]));
            }
            for (x, j) in order {
                let (t, w) = (nt.ends[x].track, (p.end[j] & 1) as usize);
                let Some(v) = self.end_target(n, x, &pairs, &ends, &owed, frame) else { continue };
                let by = self.port_sign(n, j) * v - self.end_off(t, w, &owed, frame);
                let id = (p.end[j] >> 1, self.track(t).key);
                owed.entry(id).or_insert([0.0; 2])[w] += by;
            }
        }
        let mut pieces: Vec<u32> = owed.keys().map(|k| k.0).chain(laid.joints.iter().map(|j| j.0).filter(|&e| live(e))).collect();
        pieces.sort_unstable();
        pieces.dedup();
        let mut out: Vec<(u32, Vec<TrackEase>)> = vec![];
        for e in pieces {
            let (len, n) = (self.edge_len[e as usize], self.edge_tracks[e as usize] as usize);
            let tracks = &self.edge_recs[e as usize];
            let mut recs = tracks.eases().to_vec();
            for &(_, at, side) in laid.joints.iter().filter(|j| j.0 == e) {
                recs.iter_mut().filter(|r| (r.win_m()[side] - at).abs() <= MEET_M).for_each(|r| r.d[side] = 0);
            }
            let mut keys: Vec<(u8, [f64; 2])> = owed.iter().filter(|o| o.0 .0 == e).map(|o| (o.0 .1, *o.1)).collect();
            keys.sort_unstable_by_key(|k| k.0);
            let mut jump = [0.0_f64; 2];
            for (key, d) in &mut keys {
                let key = *key;
                let owes = d.map(|v| v.abs() > 1e-4);
                if !owes[0] && !owes[1] {
                    continue;
                }
                // A single needs both offsets in one blend even when the ends were laid separately.
                if n == 1 {
                    for r in recs.iter_mut().filter(|r| r.key == key && r.holds(0.0) && r.holds(len)) {
                        d[0] += r.value(0.0);
                        d[1] += r.value(len);
                        r.d = [0, 0];
                    }
                }
                for w in (0..2).filter(|&w| owes[w]) {
                    let s = if w == 0 { 0.0 } else { len };
                    for r in recs.iter_mut().filter(|r| r.key == key && r.holds(s)) {
                        let mut kept = *r;
                        kept.d[w] = 0;
                        d[w] += r.value(s) - kept.value(s);
                        *r = kept;
                    }
                }
                jump = [0, 1].map(|w| jump[w].max(d[w].abs()));
            }
            // Blend wider ends only where the ramps meet. Longer pieces return to their own pitch.
            let wider_ends = || {
                let mut delta = [[0.0; 2]; super::tracks::MAX_TRACKS];
                for &(key, d) in &keys {
                    delta[key as usize] = d;
                }
                let pitch = tracks.pitch_m();
                let at = |slot: usize, w: usize| tracks.slot_off_m(slot) + delta[tracks.recs()[slot].key as usize][w];
                (1..n).all(|s| (0..2).all(|w| at(s - 1, w) - at(s, w) > pitch))
            };
            let (room, has_plat) = if push_free { room_of(e) } else { ([len, len], false) };
            let mut shared = ramp_lens(jump, len, |total| !has_plat && (n == 1 || (total >= len && wider_ends())));
            if push_free && has_plat {
                let r_min = self.edge_kind[e as usize].spec().min_radius;
                for k in 0..2 {
                    let floor = min_ramp_len(jump[k], r_min);
                    shared[k] = shared[k].min(room[k].max(floor));
                }
            }
            for (key, d) in keys {
                let (shape, rlen) = if push_free { (Shape::Smooth, shared) } else { old_ramp(n, d, len) };
                if d.iter().any(|v| v.abs() > 1e-4) && rlen.iter().any(|&r| r > 1e-6) {
                    recs.push(TrackEase::from_m(key, d, [0.0, len], rlen, shape));
                }
            }
            recs.retain(|r| r.d != [0, 0]);
            if recs != self.edge_recs[e as usize].eases() && fits(&recs) {
                out.push((e, recs));
            }
        }
        out
    }

    /// The lead links at the end nodes of `pieces` (R9, I5: every stored move is drawn). A move between track ends
    /// that do not meet across a node gets one lead from the one track's end along the other's piece:
    /// - a single's end gets a lead along each wider piece across to every track its moves reach there whose end is
    ///   drawn apart from it;
    /// - between two tracks of multi-track pieces of different counts, the lead runs along the piece of the end
    ///   more tracks reach (fan-in; the higher piece end on a tie), so each move is drawn once.
    pub fn leads_at(&self, pieces: &[u32]) -> Vec<Lead> {
        let mut nodes: Vec<u32> = pieces.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| [self.edge_a[e as usize], self.edge_b[e as usize]]).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut out = vec![];
        for n in nodes.into_iter().filter(|&n| self.node_ok(n)) {
            let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
            let count = |q: usize| self.edge_tracks[(p.end[q] >> 1) as usize];
            for (x, te) in nt.ends.iter().enumerate() {
                let Some(j) = te.port.real(p) else { continue };
                let t = te.track;
                let c = p.end[j];
                let reached = self.reached(n, x, None);
                let onto: Vec<(usize, TrackId)> = if count(j) == 1 {
                    reached.into_iter().filter(|v| count(v.0) >= 2).collect()
                } else {
                    let fan = |q: usize, u: TrackId| nt.ends.iter().position(|e| e.port.real(p) == Some(q) && e.track == u).map_or(0, |y| self.reached(n, y, None).len());
                    let mine = (reached.len(), c);
                    reached.iter().copied().filter(|&(q, u)| count(q) >= 2 && (fan(q, u), p.end[q]) > mine).collect()
                };
                for (q, u) in onto {
                    let drawn = |tr_id: TrackId, w: usize| {
                        let tr = self.track(tr_id);
                        let s = if w == 0 { 0.0 } else { self.edge_len[tr.piece as usize] };
                        self.track_off_at(tr.piece, tr.key, s)
                    };
                    let from = (self.port_sign(n, q) * self.port_sign(n, j) * drawn(t, (c & 1) as usize)) as f32;
                    let to = drawn(u, (p.end[q] & 1) as usize) as f32;
                    if (to - from).abs() as f64 > LEAD_M {
                        out.push(Lead { node: n, piece: p.end[q] >> 1, single: c >> 1, track: t, end: (p.end[q] & 1) as u8, from, to });
                    }
                }
            }
        }
        out
    }
}

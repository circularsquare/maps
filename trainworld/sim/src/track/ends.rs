//! T-5474 (R3-R6, notes/T-5474.md): where a laid track's ends meet the rails across their nodes, stored on it as one
//! `TrackEase` record when it is laid (`TrackWorld::end_ops`) or an old save is loaded (`Network::store_all_ends`), so
//! the map draws only stored profiles (`drawn.rs`). A track end already on a rail it connects to stays; one that is not
//! is eased onto one, in this order:
//! - **Join**: single track whose end has a join that counts meets the outermost track across on the join's side.
//! - **One track**: a track that connects (or is linked by hand) to one track only of the straightest piece across meets it.
//! - **Rank**: a piece meeting one of as many tracks meets it track for track, in order across the node.
//! - **Nearest**: single track meeting several tracks of a piece it does not lay meets the nearest.
//!
//! Track it does not lay stays put; at each node single track is placed first, so a double meeting only single track
//! (no other of its tracks already on it) closes onto that single's line.

use std::collections::{HashMap, HashSet};

use super::compile::{TrackId, WAY_AB, WAY_BA};
use super::drawn::Lead;
use super::geom;
use super::lateral::{ease_sum, fits, taper_lens, Shape, TrackEase};
use super::net::{Join, Network};
use super::params::TRACK_PITCH_M;

/// Rails this close, m, meet.
const MEET_M: f64 = 1e-3;
/// A lead is drawn between tracks this far apart, m, or more.
const LEAD_M: f64 = 0.5;

/// End moves owed per (piece, track key), m at its a and b, before they are stored.
type Owed = HashMap<(u32, u8), [f64; 2]>;

impl Network {
    /// Track `t`'s drawn offset at its piece's end `w` (own frame, as `track_off_at`), with what `owed` adds there.
    fn end_off(&self, t: TrackId, w: usize, owed: &Owed) -> f64 {
        let tr = self.track(t);
        let s = if w == 0 { 0.0 } else { self.edge_len[tr.piece as usize] };
        let add = owed.get(&(tr.piece, tr.key)).map_or(0.0, |d| d[w]);
        tr.off as f64 + ease_sum(self.edge_recs[tr.piece as usize].eases(), tr.key, s) + self.spread_push_at(tr.piece, tr.key, s, &[]) + add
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
    fn port_sign(&self, n: u32, j: usize) -> f64 {
        let p = &self.node_ports[n as usize];
        if (p.end[j] & 1 == 0) == (p.side[j] == 1) { 1.0 } else { -1.0 }
    }

    /// The track ends across node `n` that track end `x` (an index into its `ends`) connects to: its hand links where it
    /// is linked, else its moves either way; as (port, track).
    fn reached(&self, n: u32, x: usize) -> Vec<(usize, TrackId)> {
        let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
        let (j, t) = (nt.ends[x].port as usize, nt.ends[x].track);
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
        } else {
            nt.moves.iter().filter_map(|&(a, b)| if a as usize == x { Some(b) } else if b as usize == x { Some(a) } else { None }).map(|y| (nt.ends[y as usize].port as usize, nt.ends[y as usize].track)).collect()
        };
        v.retain(|&(q, _)| p.side[q] != p.side[j]);
        v.sort_unstable_by_key(|&(q, u)| (q, u.0));
        v.dedup();
        v
    }

    /// Whether single track `t`, at its end `c`, draws a lead to each other track of the double across it reaches
    /// (`leads_at`): a two-way single whose join counts.
    fn leads_off(&self, c: u32, t: TrackId) -> bool {
        self.track(t).way == WAY_AB | WAY_BA && self.side_join_applies(c)
    }

    /// Where track end `x` of node `n` should meet across it (node frame), None where it stays.
    fn end_target(&self, n: u32, x: usize, laid: &HashSet<u32>, owed: &Owed) -> Option<f64> {
        let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
        let (j, t) = (nt.ends[x].port as usize, nt.ends[x].track);
        let (c, tr) = (p.end[j], self.track(t));
        let at = |q: usize, u: TrackId| self.port_sign(n, q) * self.end_off(u, (p.end[q] & 1) as usize, owed);
        let count = |q: usize| self.edge_tracks[(p.end[q] >> 1) as usize];
        let cands = self.reached(n, x);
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
                .reduce(|a, b| if left { a.max(b) } else { a.min(b) })
                .unwrap_or(if left { TRACK_PITCH_M / 2.0 } else { -TRACK_PITCH_M / 2.0 });
            return Some(side * picked);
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
            // (a wider piece another of whose tracks is already on that single track stays where the single draws a lead
            // to it; with no lead it closes onto the single, as a passing loop beside the single it was laid off)
            let none = Owed::new();
            let stored = |o: TrackId| self.port_sign(n, j) * self.end_off(o, (c & 1) as usize, &none);
            let kept = count(j) >= 2 && count(q) == 1 && self.leads_off(p.end[q], u) && self.piece_tracks(p.end[j] >> 1).any(|o| (stored(o) - onto).abs() <= MEET_M);
            (!kept).then_some(onto)
        } else if count(q) == count(j) {
            let r = ranked(j).iter().position(|v| v.0 == t)?;
            ranked(q).get(r).map(|v| v.1)
        } else if count(j) == 1 && !laid.contains(&(p.end[q] >> 1)) {
            on_q.iter().map(|&u| at(q, u)).min_by(|a, b| (a - mine).abs().total_cmp(&(b - mine).abs()))
        } else {
            None
        }
    }

    /// Of `pieces` (tracks being laid), those whose stored records change, each with its whole new list: every end
    /// eased onto the track it meets (`end_target`), each track's two ends in one record laid by `taper_lens`.
    pub fn end_eases(&self, pieces: &[u32]) -> Vec<(u32, Vec<TrackEase>)> {
        let laid: HashSet<u32> = pieces.iter().copied().filter(|&e| self.edge_ok(e) && !self.edge_kind[e as usize].is_busway()).collect();
        let mut nodes: Vec<u32> = laid.iter().flat_map(|&e| [self.edge_a[e as usize], self.edge_b[e as usize]]).filter(|&n| self.node_ok(n) && self.node_ports[n as usize].n >= 2).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let mut owed = Owed::new();
        for n in nodes {
            let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
            let single = |x: usize| self.edge_tracks[(p.end[nt.ends[x].port as usize] >> 1) as usize] == 1;
            let order = (0..nt.ends.len()).filter(|&x| single(x)).chain((0..nt.ends.len()).filter(|&x| !single(x)));
            for x in order.collect::<Vec<_>>() {
                let j = nt.ends[x].port as usize;
                if !laid.contains(&(p.end[j] >> 1)) {
                    continue;
                }
                let Some(v) = self.end_target(n, x, &laid, &owed) else { continue };
                let (t, w) = (nt.ends[x].track, (p.end[j] & 1) as usize);
                let by = self.port_sign(n, j) * v - self.end_off(t, w, &owed);
                owed.entry((p.end[j] >> 1, self.track(t).key)).or_insert([0.0; 2])[w] += by;
            }
        }
        let mut owed: Vec<((u32, u8), [f64; 2])> = owed.into_iter().collect();
        owed.sort_unstable_by_key(|v| v.0);
        let mut out: Vec<(u32, Vec<TrackEase>)> = vec![];
        for ((e, key), d) in owed {
            let (len, n) = (self.edge_len[e as usize], self.edge_tracks[e as usize] as usize);
            let rlen = taper_lens(n, d, len);
            if d.iter().all(|v| v.abs() <= 1e-4) || rlen.iter().all(|&r| r <= 1e-6) {
                continue;
            }
            if out.last().map_or(true, |o| o.0 != e) {
                out.push((e, self.edge_recs[e as usize].eases().to_vec()));
            }
            out.last_mut().unwrap().1.push(TrackEase::from_m(key, d, [0.0, len], rlen, Shape::of(n)));
        }
        out.retain(|o| fits(&o.1));
        out
    }

    /// A save from before stored ends (`ends_known`): every track's ends stored once, as `end_eases` lays them.
    pub fn store_all_ends(&mut self) {
        let all: Vec<u32> = (0..self.edge_count() as u32).collect();
        for (e, recs) in self.end_eases(&all) {
            self.edge_recs[e as usize].set_eases(recs);
        }
        self.ends_known = true;
    }

    /// The lead links at the end nodes of `pieces` (R9, I5: every stored move is drawn). A move between track ends
    /// that do not meet across a node gets one lead from the one track's end along the other's piece:
    /// - a two-way single joined onto a double meets one of its tracks; each other track its moves reach on the
    ///   straightest double gets a lead along that double from it;
    /// - between two tracks of multi-track pieces (an old save's junction), the lead runs along the piece of the end
    ///   more tracks reach (fan-in; the higher piece end on a tie), so each move is drawn once.
    pub fn leads_at(&self, pieces: &[u32]) -> Vec<Lead> {
        let mut nodes: Vec<u32> = pieces.iter().filter(|&&e| self.edge_ok(e)).flat_map(|&e| [self.edge_a[e as usize], self.edge_b[e as usize]]).collect();
        nodes.sort_unstable();
        nodes.dedup();
        let none = Owed::new();
        let mut out = vec![];
        for n in nodes.into_iter().filter(|&n| self.node_ok(n)) {
            let (p, nt) = (&self.node_ports[n as usize], self.node_compiled(n));
            let count = |q: usize| self.edge_tracks[(p.end[q] >> 1) as usize];
            for (x, te) in nt.ends.iter().enumerate() {
                let (j, t) = (te.port as usize, te.track);
                let c = p.end[j];
                let reached = self.reached(n, x);
                let onto: Vec<(usize, TrackId)> = if count(j) == 1 {
                    if !self.leads_off(c, t) {
                        continue;
                    }
                    let doubles = (0..p.n as usize).filter(|&q| p.side[q] != p.side[j] && count(q) >= 2);
                    let Some(q) = self.straightest(n, j, doubles) else { continue };
                    reached.into_iter().filter(|v| v.0 == q).collect()
                } else {
                    let fan = |q: usize, u: TrackId| nt.ends.iter().position(|e| e.port as usize == q && e.track == u).map_or(0, |y| self.reached(n, y).len());
                    let mine = (reached.len(), c);
                    reached.iter().copied().filter(|&(q, u)| count(q) >= 2 && (fan(q, u), p.end[q]) > mine).collect()
                };
                for (q, u) in onto {
                    let from = (self.port_sign(n, q) * self.port_sign(n, j) * self.end_off(t, (c & 1) as usize, &none)) as f32;
                    let to = self.end_off(u, (p.end[q] & 1) as usize, &none) as f32;
                    if (to - from).abs() as f64 > LEAD_M {
                        out.push(Lead { node: n, piece: p.end[q] >> 1, single: c >> 1, track: t, end: (p.end[q] & 1) as u8, from, to });
                    }
                }
            }
        }
        out
    }
}

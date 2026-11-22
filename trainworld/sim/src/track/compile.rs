//! The compile (T-3444 stage 3a1, notes/T-3444-design/01-model.md "The derived graph", 05-sim.md section 1): each
//! piece is a bundle of its tracks, and the compile turns pieces and nodes into the graph the sim runs on, one track
//! per derived edge. Each track has a stable id, its way, its offset from the piece's centre line and its partner;
//! each track end at a node has its place across the node in metres; and each node holds the moves a train may make
//! from one track end to another, and apart from them its turn moves (stage 3a2). Routing, line checks, capacity's
//! keys and crossing tests, the flat-junction badge and the train guard all read it, so they agree by construction
//! (as since T-3137).
//!
//! Stations are still nodes, and line paths in memory name a piece and a direction (`edge << 1 | dir`, with
//! `path_edge`, `path_dir`); the save names each entry's track too (`TrackSpan`, stage 3c). A piece holds at most one
//! track each way, so `track_of` maps an entry to its track and `span_of` to its span; the port masks of
//! `moves_after` are the same view of the move list. A piece of more tracks needs paths held as spans in memory too.
//!
//! **Ids.** A piece's tracks take a block of ids (at least two) the first time it is compiled, kept with the piece's
//! id while the piece lives, dies and comes back (an undo), and replaced only when the piece needs more tracks than
//! its block holds. A network compiled from scratch (a load) numbers the blocks in piece order, the track running a
//! to b first: the order of the old `edge * 2 + dir` keys, which capacity sorts by. An unrelated edit keeps every
//! other id.

use super::net::{path_dir, path_edge, Join, Network, Ports, MAX_PORTS};
use super::params::{END_GAP_M, TRACK_PITCH_M};

/// Directions a track carries: a to b, b to a.
pub const WAY_AB: u8 = 1;
pub const WAY_BA: u8 = 2;

/// `Network::node_unusable`: one-way track pointing into the node with no way on, and pointing
/// out of it with no way in.
pub const UNUSABLE_IN: u8 = 1;
pub const UNUSABLE_OUT: u8 = 2;

/// A derived track id. Never an index into a piece's arrays (`edge_len`, `edge_pieces`): `Track::piece` is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TrackId(pub u32);

/// One track of a piece.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Track {
    /// The piece it is a track of; `u32::MAX` for an id no live piece uses.
    pub piece: u32,
    /// Its record's key in the piece (`TrackRec::key`).
    pub key: u8,
    /// `WAY_AB`, `WAY_BA` or both.
    pub way: u8,
    /// From the piece's centre line, m, positive to the left looking from a to b.
    pub off: f32,
    /// The track a return run uses (05-sim section 6): on double track the partner its record names (the piece's
    /// other track), on single track itself where it runs both ways, else none. Partners never cross pieces, so
    /// quad's two pairs keep their own.
    pub partner: Option<TrackId>,
    /// No move through the node starts or ends on it at the piece's end a, b (`Join::Loose`); its turns stay.
    pub loose: [bool; 2],
}

const NO_TRACK: Track = Track { piece: u32::MAX, key: 0, way: 0, off: 0.0, partner: None, loose: [false; 2] };

/// One track's end at a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackEnd {
    pub track: TrackId,
    /// The piece end it belongs to, as an index into the node's `Ports`.
    pub port: u8,
    /// Trains run into the node on it, and out of the node on it.
    pub arrive: bool,
    pub leave: bool,
    /// Across the node, m, positive to the left looking along the node's heading.
    pub pos: f32,
}

/// A node's track ends and moves, compiled with its ports.
#[derive(Clone, Debug, Default)]
pub struct NodeTracks {
    pub ends: Vec<TrackEnd>,
    /// (arriving track end, leaving track end), indices into `ends`: a move a train may make without turning back.
    pub moves: Vec<(u8, u8)>,
    /// The moves by piece end: per arriving port, a bit per port a train may leave by.
    pub to: [u8; MAX_PORTS],
    /// Turn moves (01-model "Node" 4, 05-sim section 3), apart from `moves` so crossing tests, badges and the
    /// search's through moves never see them: (arriving track end, leaving track end) on the same side of the node.
    /// At a station, every arriving end to every leaving end on its side (a line may reverse there onto another
    /// branch, as it always could); at a bare end, each track to its partner. Nowhere else.
    pub turns: Vec<(u8, u8)>,
    /// The turn moves by piece end, as `to`.
    pub turn_to: [u8; MAX_PORTS],
}

/// The derived graph (`Network::dg`).
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    /// Per piece id: its block's first id and size, and how many tracks it has now (0 while dead).
    block: Vec<(u32, u8, u8)>,
    tracks: Vec<Track>,
    nodes: Vec<NodeTracks>,
}

/// The tracks of a piece of `n` tracks, in id order (a to b first, then across from the right): way, offset, the
/// partner's index in the list, and the track's slot from the left looking a to b (its record's place,
/// `EdgeData::tracks`). `single` is the way of a single track's one track. Across, the layout runs right to left
/// looking from a to b, 4 m apart about the centre line, in doubles side by side (01-model's default A B A B, each
/// double's two tracks partners): each double's right track carries a to b with right-hand running, and an odd last
/// track both ways, its own partner. Pieces hold one or two tracks until paths name tracks (stage c, T-4033), so more
/// than two is not yet run.
fn layout(n: usize, single: u8, right_hand: bool) -> Vec<(u8, f32, Option<usize>, usize)> {
    if n == 1 {
        return vec![(single, 0.0, (single == WAY_AB | WAY_BA).then_some(0), 0)];
    }
    let (right, left) = if right_hand { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
    let odd_last = |s: usize| s + 1 == n && n % 2 == 1;
    let mut slots: Vec<(u8, f32, usize)> = (0..n)
        .map(|s| {
            let way = if odd_last(s) { WAY_AB | WAY_BA } else if s % 2 == 0 { right } else { left };
            (way, ((s as f64 - (n as f64 - 1.0) / 2.0) * TRACK_PITCH_M) as f32, s)
        })
        .collect();
    slots.sort_by_key(|t| t.0 & WAY_AB == 0);
    let mut at = vec![0; n];
    for (k, t) in slots.iter().enumerate() {
        at[t.2] = k;
    }
    slots.iter().map(|&(way, off, s)| (way, off, Some(at[if odd_last(s) { s } else { s ^ 1 }]), n - 1 - s)).collect()
}

/// T-3954: a stretch of a line's path in authored terms, as the save names it: the piece (one bundle per piece until
/// stations stop splitting track, stage 4a), the slot of its track from the left looking a to b (TWT7's order of a
/// bundle's tracks; None on a piece no longer there, a broken line's), and the direction. In memory paths stay
/// derived entries (`edge << 1 | dir`), which every consumer reads; `Network::span_of` and `entry_of` are the one
/// crossing between the two, exact while a piece has at most one track each way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackSpan {
    pub piece: u32,
    pub slot: Option<u8>,
    pub dir: u8,
}

impl TrackSpan {
    pub fn entry_of(&self) -> u32 {
        self.piece << 1 | self.dir as u32
    }
}

/// The slot (TWT7's order, from the left looking a to b) of the track running `dir` on a piece of `tracks` tracks:
/// single track's one track whichever way it runs, double track's right one carrying a to b with right-hand running
/// (as `layout` lays them). None for any other count, which no piece has yet.
pub fn span_slot(tracks: u8, right_hand: bool, dir: u8) -> Option<u8> {
    match tracks {
        1 => Some(0),
        2 => Some(((dir == 0) == right_hand) as u8),
        _ => None,
    }
}

/// The ends set in a bit mask of `Ports` indices, ascending.
pub fn ends_in(mask: u8) -> impl Iterator<Item = usize> {
    (0..MAX_PORTS).filter(move |&k| mask >> k & 1 != 0)
}

impl Network {
    // ---- tracks

    /// The live tracks of piece `e`, in id order.
    pub fn piece_tracks(&self, e: u32) -> impl Iterator<Item = TrackId> {
        let (first, _, n) = self.dg.block.get(e as usize).copied().unwrap_or((0, 0, 0));
        (first..first + n as u32).map(TrackId)
    }

    pub fn track(&self, t: TrackId) -> Track {
        self.dg.tracks.get(t.0 as usize).copied().unwrap_or(NO_TRACK)
    }

    /// The size of the track id space (for tables indexed by track).
    pub fn track_id_count(&self) -> usize {
        self.dg.tracks.len()
    }

    /// Piece `e` is single track running one way.
    pub fn one_way_single(&self, e: u32) -> bool {
        let mut ts = self.piece_tracks(e);
        matches!((ts.next(), ts.next()), (Some(t), None) if self.track(t).way != WAY_AB | WAY_BA)
    }

    /// The track a path entry runs on; None where no track of its piece runs its way.
    pub fn track_of(&self, p: u32) -> Option<TrackId> {
        let want = if path_dir(p) == 0 { WAY_AB } else { WAY_BA };
        self.piece_tracks(path_edge(p)).find(|&t| self.dg.tracks[t.0 as usize].way & want != 0)
    }

    /// T-3954 (05-sim section 6): the entry a return run takes for path entry `p` run backward: its track's partner,
    /// the other way. None where the track has no partner (a one-way single) or the partner does not run that way.
    /// On today's pieces it is `p ^ 1` exactly where that entry runs (`partner_is_reverse` in the tests).
    pub fn partner_entry(&self, p: u32) -> Option<u32> {
        let partner = self.track(self.track_of(p)?).partner?;
        let q = self.track(partner).piece << 1 | (1 - path_dir(p));
        (self.track_of(q) == Some(partner)).then_some(q)
    }

    /// T-3954: a path entry as a span of the track it runs on, as the save names it (`TrackSpan`).
    pub fn span_of(&self, p: u32) -> TrackSpan {
        let e = path_edge(p);
        let slot = if self.edge_ok(e) { span_slot(self.edge_tracks[e as usize], self.right_hand, path_dir(p) as u8) } else { None };
        TrackSpan { piece: e, slot, dir: path_dir(p) as u8 }
    }

    /// Piece `e`'s tracks again (an edit touched it, or the way of its single track changed). Its ids stay where its
    /// track count fits its block.
    pub(super) fn compile_piece(&mut self, e: u32) {
        let i = e as usize;
        if self.dg.block.len() <= i {
            self.dg.block.resize(i + 1, (0, 0, 0));
        }
        let n = if self.edge_ok(e) { self.edge_tracks[i] as usize } else { 0 };
        let (mut first, mut size, _) = self.dg.block[i];
        if n > size as usize {
            for t in first..first + size as u32 {
                self.dg.tracks[t as usize] = NO_TRACK;
            }
            // at least two, so single track doubled keeps its block
            first = self.dg.tracks.len() as u32;
            size = n.max(2) as u8;
            self.dg.tracks.resize(self.dg.tracks.len() + size as usize, NO_TRACK);
        }
        let single = match self.edge_way(e) {
            1 => WAY_AB,
            2 => WAY_BA,
            _ => WAY_AB | WAY_BA,
        };
        let tracks = if n == 0 { vec![] } else { layout(n, single, self.right_hand) };
        let recs = self.edge_recs[i].recs().to_vec();
        // the id of the track in slot `s`
        let id_at = |s: usize| tracks.iter().position(|t| t.3 == s).map(|k| TrackId(first + k as u32));
        for k in 0..size as usize {
            self.dg.tracks[first as usize + k] = match tracks.get(k) {
                Some(&(way, off, partner, slot)) => {
                    let r = recs[slot];
                    let partner = if n == 1 { partner.map(|j| TrackId(first + j as u32)) } else { r.partner.and_then(|p| recs.iter().position(|q| q.key == p)).and_then(id_at) };
                    Track { piece: e, key: r.key, way, off, partner, loose: r.join.map(|j| j == Join::Loose) }
                }
                None => NO_TRACK,
            };
        }
        self.dg.block[i] = (first, size, n as u8);
    }

    // ---- nodes

    pub fn node_compiled(&self, n: u32) -> &NodeTracks {
        static NONE: NodeTracks = NodeTracks { ends: vec![], moves: vec![], to: [0; MAX_PORTS], turns: vec![], turn_to: [0; MAX_PORTS] };
        self.dg.nodes.get(n as usize).unwrap_or(&NONE)
    }

    /// The width of piece `e`'s tracks, centre to centre of the outer two (0 for single track).
    fn piece_width(&self, e: u32) -> f64 {
        let offs = self.piece_tracks(e).map(|t| self.track(t).off as f64);
        let (lo, hi) = offs.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| (lo.min(o), hi.max(o)));
        if lo.is_finite() { hi - lo } else { 0.0 }
    }

    /// Node `n`'s track ends and moves from its ports (`derive_node`: sides, ranks) and its pieces' tracks. Piece
    /// ends on one side sit in rank order, neighbours half their widths plus `END_GAP_M` apart (05-sim "Node
    /// positions": two doubles 8 m, so a quad's ends never interleave with a neighbour's), and each track end lies at
    /// its track's offset from its piece end's place. A move runs from a track bringing trains in to a track taking
    /// them out through an end on the node's other side.
    pub(super) fn compile_node(&mut self, n: u32) {
        let i = n as usize;
        if self.dg.nodes.len() <= i {
            self.dg.nodes.resize(i + 1, NodeTracks::default());
        }
        let p: Ports = self.node_ports[i];
        let k = if self.node_ok(n) { p.n as usize } else { 0 };
        let mut place = [0.0f64; MAX_PORTS];
        for side in 0..2u8 {
            let mut idx: Vec<usize> = (0..k).filter(|&j| p.side[j] == side).collect();
            idx.sort_by_key(|&j| p.rank[j]);
            let mut at = 0.0;
            for (r, &j) in idx.iter().enumerate() {
                if r > 0 {
                    let w = |q: usize| self.piece_width(p.end[q] >> 1);
                    at += (w(idx[r - 1]) + w(j)) / 2.0 + END_GAP_M;
                }
                place[j] = at;
            }
        }
        let mut nt = NodeTracks::default();
        for j in 0..k {
            let c = p.end[j];
            // a piece runs a to b outward from its end a, and an end on side 1 leaves along the heading: the
            // track's offset as seen along the heading
            let sign = if (c & 1 == 0) == (p.side[j] == 1) { 1.0 } else { -1.0 };
            // trains leave the node through end a on a track running a to b
            let (out, inn) = if c & 1 == 0 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
            for t in self.piece_tracks(c >> 1) {
                let tr = self.track(t);
                nt.ends.push(TrackEnd { track: t, port: j as u8, arrive: tr.way & inn != 0, leave: tr.way & out != 0, pos: (place[j] + sign * tr.off as f64) as f32 });
            }
        }
        let station = k > 0 && self.platform_len(i as u32) > 0;
        let bare = k > 0 && !station && self.turn_end(n);
        let loose = |x: &TrackEnd| self.track(x.track).loose[(p.end[x.port as usize] & 1) as usize];
        for (a, x) in nt.ends.iter().enumerate() {
            for (b, y) in nt.ends.iter().enumerate() {
                if !(x.arrive && y.leave) {
                    continue;
                }
                if p.side[x.port as usize] != p.side[y.port as usize] {
                    if loose(x) || loose(y) {
                        continue;
                    }
                    nt.moves.push((a as u8, b as u8));
                    nt.to[x.port as usize] |= 1 << y.port;
                } else if station || (bare && x.port == y.port && self.track(x.track).partner == Some(y.track)) {
                    nt.turns.push((a as u8, b as u8));
                    nt.turn_to[x.port as usize] |= 1 << y.port;
                }
            }
        }
        self.dg.nodes[i] = nt;
    }

    /// Takes the moves between ends `i` and `j` of node `n` out of its table, both ways (a test of what reads it).
    #[cfg(test)]
    pub(crate) fn drop_moves(&mut self, n: u32, i: usize, j: usize) {
        let nt = &mut self.dg.nodes[n as usize];
        let ends = nt.ends.clone();
        let between = |a: u8, b: u8| {
            let (x, y) = (ends[a as usize].port as usize, ends[b as usize].port as usize);
            (x, y) == (i, j) || (x, y) == (j, i)
        };
        nt.moves.retain(|&(a, b)| !between(a, b));
        nt.to = [0; MAX_PORTS];
        for &(a, b) in &nt.moves {
            nt.to[ends[a as usize].port as usize] |= 1 << ends[b as usize].port;
        }
    }

    /// Takes node `n`'s turn moves out of its table (a test of what reads them).
    #[cfg(test)]
    pub(crate) fn drop_turns(&mut self, n: u32) {
        let nt = &mut self.dg.nodes[n as usize];
        nt.turns.clear();
        nt.turn_to = [0; MAX_PORTS];
    }

    /// The track end of path entry `p` at node `n`: arriving there (`arrive`) or leaving.
    fn end_of(&self, n: u32, p: u32, arrive: bool) -> Option<&TrackEnd> {
        let t = self.track_of(p)?;
        let port = self.node_ports[n as usize].find(path_edge(p), if arrive { 1 - path_dir(p) } else { path_dir(p) })?;
        self.node_compiled(n).ends.iter().find(|x| x.track == t && x.port as usize == port)
    }

    /// The node a path entry arrives at, its index there, and the ends a train may leave by
    /// without turning back (`NodeTracks::to`).
    pub fn moves_after(&self, p: u32) -> (u32, Option<usize>, u8) {
        let (_, node) = self.path_nodes(p);
        let i = self.node_ports[node as usize].find(path_edge(p), 1 - path_dir(p));
        let on = match (i, self.track_of(p)) {
            (Some(i), Some(_)) => self.node_compiled(node).to[i],
            _ => 0,
        };
        (node, i, on)
    }

    /// Whether a train may run on from path entry `p` into `q` through their node without turning
    /// back.
    pub fn move_ok(&self, p: u32, q: u32) -> bool {
        let (node, _, to) = self.moves_after(p);
        self.node_ports[node as usize].find(path_edge(q), path_dir(q)).is_some_and(|j| to >> j & 1 != 0) && self.track_of(q).is_some()
    }

    /// Whether a train may turn back from path entry `p` into `q` at their node: a turn move the node's table holds.
    pub fn turn_ok(&self, p: u32, q: u32) -> bool {
        let (node, i, _) = self.moves_after(p);
        let (Some(i), Some(_)) = (i, self.track_of(p)) else { return false };
        self.node_ports[node as usize].find(path_edge(q), path_dir(q)).is_some_and(|j| self.node_compiled(node).turn_to[i] >> j & 1 != 0) && self.track_of(q).is_some()
    }

    /// The crossing rule's positions of the move from path entry `p` into `q` at node `n`: its track's place on the
    /// node's side 0, then on side 1. Two moves cross at the node when `(a1 - a2)(b1 - b2) < 0`.
    pub fn move_at(&self, n: u32, p: u32, q: u32) -> (f64, f64) {
        let a = self.end_of(n, p, true).map_or(0.0, |x| x.pos as f64);
        let b = self.end_of(n, q, false).map_or(0.0, |x| x.pos as f64);
        let side_in = self.node_ports[n as usize].find(path_edge(p), 1 - path_dir(p)).map_or(0, |i| self.node_ports[n as usize].side[i]);
        if side_in == 0 { (a, b) } else { (b, a) }
    }

    /// Every move through node `n` as the crossing rule's positions (`move_at`).
    pub fn node_move_places(&self, n: u32) -> Vec<(f64, f64)> {
        let p = &self.node_ports[n as usize];
        let nt = self.node_compiled(n);
        nt.moves
            .iter()
            .map(|&(a, b)| {
                let (x, y) = (&nt.ends[a as usize], &nt.ends[b as usize]);
                if p.side[x.port as usize] == 0 { (x.pos as f64, y.pos as f64) } else { (y.pos as f64, x.pos as f64) }
            })
            .collect()
    }

    /// The ends of node `n` on the other side from end `i`: those its tracks connect to, whichever way they run.
    pub fn port_links(&self, n: u32, i: usize) -> u8 {
        let p = &self.node_ports[n as usize];
        (0..p.n as usize).filter(|&j| p.side[j] != p.side[i]).fold(0, |m, j| m | 1 << j)
    }

    /// T-3164: one-way single track at node `n` that no train can use, from its moves. Bit `UNUSABLE_IN`: an end whose
    /// track brings trains in with no move on (one-way pieces pointing into each other); bit `UNUSABLE_OUT`: an end
    /// whose track takes trains out that no move reaches (pointing away from each other). A bare end (a stub still
    /// being drawn) and a station (a line may end there) say nothing.
    pub fn node_unusable(&self, n: u32) -> u8 {
        let i = n as usize;
        let p = &self.node_ports[i];
        if p.n < 2 || self.platform_len(i as u32) > 0 {
            return 0;
        }
        let nt = self.node_compiled(n);
        let mut out = 0;
        for (k, x) in nt.ends.iter().enumerate() {
            let e = p.end[x.port as usize] >> 1;
            if self.edge_crossover[e as usize] || !self.one_way_single(e) {
                continue;
            }
            if x.arrive && !nt.moves.iter().any(|m| m.0 as usize == k) {
                out |= UNUSABLE_IN;
            }
            if x.leave && !nt.moves.iter().any(|m| m.1 as usize == k) {
                out |= UNUSABLE_OUT;
            }
        }
        out
    }
}

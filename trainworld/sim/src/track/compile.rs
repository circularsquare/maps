//! The compile (T-3444 stage 3a1, notes/T-3444-design/01-model.md "The derived graph", 05-sim.md section 1): each
//! piece is a bundle of its tracks, and the compile turns pieces and nodes into the graph the sim runs on, one track
//! per derived edge. Each track has a stable id, its way, its offset from the piece's centre line and its partner;
//! each track end at a node has its place across the node in metres; and each node holds the moves a train may make
//! from one track end to another, and apart from them its turn moves (stage 3a2). Routing, line checks, capacity's
//! keys and crossing tests, the flat-junction badge and the train guard all read it, so they agree by construction
//! (as since T-3137).
//!
//! Stations are still nodes. A line path's entry names a piece, a track of it by key and a direction (`net::entry`,
//! T-4033): `track_of` maps it to its track, `span_of` to the slot the save names (`TrackSpan`), `moves_from` and
//! `turns_from` to the entries a train may take on through its node, which the route search walks.
//!
//! **Ids.** A piece's tracks take a block of ids (at least two) the first time it is compiled, kept with the piece's
//! id while the piece lives, dies and comes back (an undo), and replaced only when the piece needs more tracks than
//! its block holds. A network compiled from scratch (a load) numbers the blocks in piece order, the track running a
//! to b first: the order of the old `edge * 2 + dir` keys, which capacity sorts by. An unrelated edit keeps every
//! other id.

use super::drawn::Rail;
use super::lateral::LineOff;
use super::net::conns::EndAt;
use super::net::{entry, entry_field, part_field, path_dir, path_edge, path_key, path_part, path_span, with_field, with_part, with_span, Join, Network, PathEntry, Ports, Priced};
use super::params::{TrackKind, END_GAP_M, SHARED_NODE_CLEAR, TRACK_PITCH_M};
use super::{frame, geom};

/// T-3972: how many nodes `Network::passes_beside` carries two tracks through plain joints each way looking for where they
/// part and meet: a station on a joint (2) and a piece or two more.
const PASS_REACH: usize = 4;

/// Directions a track carries: a to b, b to a.
pub const WAY_AB: u8 = 1;
pub const WAY_BA: u8 = 2;

/// `Network::node_unusable`: a track end its node should connect that no move through the node
/// (node move or stub turn) starts or ends on — `UNUSABLE_IN` when it carries trains in,
/// `UNUSABLE_OUT` when it carries them out (both on an unused two-way end).
pub const UNUSABLE_IN: u8 = 1;
pub const UNUSABLE_OUT: u8 = 2;

/// One host piece window in a `HostRun::chain`: chainage `[lo, hi]` on `piece`, traversed forward (`same_dir`) or back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HostStep {
    pub(crate) piece: u32,
    pub(crate) same_dir: bool,
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    pub(crate) whole: bool,
    /// How far left of the single its line runs, m looking along the single from its `a` end; 0 on its own.
    pub(crate) aside: f64,
}

/// One stretch along a piece to the next blueprint node (when `view.planned_stations`) or piece end (`!view.planned_stations`),
/// carrying the path entry (or entries, when `!view.planned_stations` crosses unbuilt anchor-station cuts) it stands for.
#[derive(Clone, Debug)]
pub(in crate::track) struct Stretch {
    pub far: u32,
    pub step: HostStep,
    pub entries: Vec<PathEntry>,
}

/// The line of a single, to tell whether host track runs along it (`Network::host_run`).
struct SingleLine {
    /// At a quarter, half and three quarters of it.
    at: [(f64, f64, f64); 3],
    len_tol: f64,
    /// How much the single turns in all, radians.
    turn: f64,
}

impl SingleLine {
    /// Whether host track `len` long whose line runs `aside` of the single is as long as the single, `e_len`, which
    /// goes `slant` m across it.
    fn length_fits(&self, len: f64, e_len: f64, aside: f64, slant: f64) -> bool {
        (len - e_len).abs() <= self.len_tol + aside.abs() * self.turn + slant * slant / e_len
    }
    /// Whether all along the single the host pieces of `chain`, which are as long, run no farther to either side of it
    /// than they do at its ends.
    fn on_hosts(&self, net: &Network, chain: &[HostStep], slant: f64) -> bool {
        let len: f64 = chain.iter().map(|c| c.hi - c.lo).sum();
        self.at.iter().all(|&(u, x, y)| {
            let mut d = u * len;
            let beside = chain.iter().find(|c| {
                let here = d <= c.hi - c.lo;
                if !here {
                    d -= c.hi - c.lo;
                }
                here
            });
            beside.is_some_and(|c| {
                let left = net.left_near(c.piece, if c.same_dir { c.lo + d } else { c.hi - d }, x, y);
                lies_between(if c.same_dir { -left } else { left }, [c.aside, c.aside - slant])
            })
        })
    }
}

fn lies_between(aside: f64, [a, b]: [f64; 2]) -> bool {
    aside >= a.min(b) - 0.5 && aside <= a.max(b) + 0.5
}

/// Host pieces and end offsets of a crossover or tail-merge single (`Network::host_run`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HostRun {
    /// `false` for a crossover (2+ tracks at both ends), `true` for a tail merge (2+ at one end, 1 at the other).
    pub(crate) tail: bool,
    /// Host piece stretches beside the single from its `a` end to its `b` end.
    pub(crate) chain: Vec<HostStep>,
    /// Lateral offset of its rail at its `a` and `b` ends, m left of a line along the host's from the single's `a` end.
    pub(crate) offs: [LineOff; 2],
}

/// One host piece stretch in a `HostRun::chain` with its cumulative chainage `[s0, s1]` along the chain
/// and its window `[lo, hi]` on `piece`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HostSpan {
    pub(crate) piece: u32,
    pub(crate) same_dir: bool,
    pub(crate) s0: f64,
    pub(crate) s1: f64,
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    pub(crate) aside: f64,
}

impl HostSpan {
    /// The offset, counted as `HostRun::offs`, of a rail `off` from the host piece's line, and the other way round.
    pub(crate) fn off_in_single(self, off: LineOff) -> LineOff {
        off.on_copy(self.same_dir) + LineOff::left(self.aside)
    }
    pub(crate) fn off_in_host(self, off: LineOff) -> LineOff {
        (off + LineOff::left(-self.aside)).on_copy(self.same_dir)
    }

    /// Host piece chainage corresponding to single chainage `s_e`.
    pub(crate) fn to_host(self, s_e: f64, e_len: f64, chain_len: f64) -> f64 {
        let m_len = self.s1 - self.s0;
        let d = ((s_e / e_len) * chain_len - self.s0).clamp(0.0, m_len);
        if self.same_dir { self.lo + d } else { self.hi - d }
    }

    /// Single chainage corresponding to host piece chainage `s_m`.
    pub(crate) fn to_single(self, s_m: f64, e_len: f64, chain_len: f64) -> f64 {
        let d = if self.same_dir { s_m - self.lo } else { self.hi - s_m };
        ((self.s0 + d) / chain_len * e_len).clamp(0.0, e_len)
    }
}

impl HostRun {
    pub(crate) fn only_host(&self) -> Option<u32> {
        (self.chain.len() == 1 && self.chain[0].whole).then(|| self.chain[0].piece)
    }

    /// Each host piece stretch along the chain with its cumulative `[s0, s1]` from the single's `a` end, and total chain length.
    pub(crate) fn spans(&self, _net: &Network) -> (Vec<HostSpan>, f64) {
        let mut cum = 0.0;
        let mut spans = Vec::with_capacity(self.chain.len());
        for &step in &self.chain {
            let len = step.hi - step.lo;
            spans.push(HostSpan { piece: step.piece, same_dir: step.same_dir, s0: cum, s1: cum + len, lo: step.lo, hi: step.hi, aside: step.aside });
            cum += len;
        }
        (spans, cum)
    }
}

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
    pub off: LineOff,
    /// The track a return run uses (05-sim section 6): on double track the partner its record names (the piece's
    /// other track), on single track itself where it runs both ways, else none. Partners never cross pieces, so
    /// quad's two pairs keep their own.
    pub partner: Option<TrackId>,
    /// No move through the node starts or ends on it at the piece's end a, b (`Join::Loose`); its turns stay.
    pub loose: [bool; 2],
    /// T-4067: at end a, b, linked by hand (`Join::Link`): its moves there are only to the track ends its node pairs it with.
    pub linked: [bool; 2],
    /// T-4826: the ids of its track ends (`TrackRec::end`).
    pub end: [u32; 2],
}

impl Track {
    /// T-4067: an end of it takes none of `Auto`'s moves (loose, or linked by hand).
    pub fn apart(&self) -> bool {
        self.loose.contains(&true) || self.linked.contains(&true)
    }
}

const NO_TRACK: Track = Track { piece: u32::MAX, key: 0, way: 0, off: LineOff::ZERO, partner: None, loose: [false; 2], linked: [false; 2], end: [0; 2] };

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PortIx(u16);

impl PortIx {
    pub(crate) fn real(self, p: &Ports) -> Option<usize> {
        (self.0 < p.n).then_some(self.0 as usize)
    }
}

impl Network {
    pub(crate) fn port_end(&self, n: u32, ix: PortIx) -> (u32, Option<(u32, &super::tracks::BlueprintNode)>) {
        let p = &self.node_ports[n as usize];
        let host = ix.real(p).is_none().then(|| {
            let (_, i, b) = self.blueprint_host(n).unwrap();
            (i, b)
        });
        (p.end[ix.0 as usize], host)
    }

    pub(crate) fn end_at(&self, n: u32, x: &TrackEnd) -> EndAt {
        let (c, host) = self.port_end(n, x.port);
        let (tr, w) = (self.track(x.track), (c & 1) as usize);
        let id = self.end_id_at(n, tr.piece, tr.key, w);
        let (loose, linked) = if host.is_some() { (false, false) } else { (tr.loose[w], tr.linked[w]) };
        EndAt { port: x.port.0, pos: x.pos, id, loose, linked }
    }

    fn path_port(&self, n: u32, e: u32, w: u32) -> Option<usize> {
        let p = &self.node_ports[n as usize];
        if self.dedges.bp_hosts.get(&n) == Some(&e) {
            Some(p.n as usize + (1 - w) as usize)
        } else {
            p.find(e, w)
        }
    }

    pub(super) fn path_side(&self, n: u32, e: u32, w: u32) -> Option<u8> {
        self.path_port(n, e, w).map(|j| self.compiled_port_side(n, PortIx(j as u16)))
    }

    pub(crate) fn compiled_port_side(&self, n: u32, ix: PortIx) -> u8 {
        self.node_ports[n as usize].side[ix.0 as usize]
    }
}

/// One track's end at a node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackEnd {
    pub track: TrackId,
    /// The piece end it belongs to, as an index into the node's `Ports`.
    pub port: PortIx,
    /// Trains run into the node on it, and out of the node on it.
    pub arrive: bool,
    pub leave: bool,
    /// Across the node, m, positive to the left looking along the node's heading.
    pub pos: f32,
}

/// A node's track ends and moves, compiled with its ports.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeTracks {
    pub ends: Vec<TrackEnd>,
    /// (arriving track end, leaving track end), indices into `ends`: a move a train may make without turning back.
    pub moves: Vec<(u16, u16)>,
    /// Turn moves (01-model "Node" 4, 05-sim section 3), apart from `moves` so crossing tests, badges and the
    /// search's through moves never see them: (arriving track end, leaving track end) on the same side of the node.
    /// At a station, every arriving end to every leaving end on its side (a line may reverse there onto another
    /// branch, as it always could); at a bare end, each track to its partner. Nowhere else.
    pub turns: Vec<(u16, u16)>,
    /// Which of two ends on one side lies left of the other, looking along the node's heading: `beside`'s table, one
    /// row per end. Empty at a node of fewer than three pieces, where nothing crosses.
    order: Vec<i8>,
}

impl NodeTracks {
    /// 1 where end `a` lies left of end `b` on their side of the node, -1 right of it, 0 where they share a track.
    pub(crate) fn beside(&self, a: usize, b: usize) -> i8 {
        self.order.get(a * self.ends.len() + b).copied().unwrap_or(0)
    }
}

/// A move through a node as its track ends: the one on side 0, then the one on side 1.
pub type MoveEnds = (u16, u16);

/// A piece end's rails at its node, as drawn without station pushes.
struct EndRails<'a> {
    rails: Vec<Rail<'a>>,
    /// Each rail's place across the node.
    place: Vec<f64>,
    /// Chainage at the node, and at the piece's end leading away from it.
    from: f64,
    to: f64,
    /// The node at `to`.
    far: u32,
}

impl EndRails<'_> {
    /// The chainage `d` out from the node.
    fn out(&self, d: f64) -> f64 {
        self.from + d.copysign(self.to - self.from)
    }

    fn reach(&self) -> f64 {
        (self.to - self.from).abs()
    }

    /// Each rail over the first `d` from the node.
    fn chords(&self, d: f64) -> Vec<Vec<geom::Piece>> {
        let s = self.out(d.min(self.reach()));
        self.rails.iter().map(|r| r.chords(self.from.min(s), self.from.max(s))).collect()
    }
}

/// Where rail `.0` of one piece end meets rail `.1` of another: the chainages, and whether they overlap there.
type RailHit = (usize, usize, f64, f64, bool);

fn rail_pairs_hit(a: &[Vec<geom::Piece>], b: &[Vec<geom::Piece>]) -> Vec<RailHit> {
    let one = std::slice::from_ref::<Vec<geom::Piece>>;
    let mut out = vec![];
    for (i, p) in a.iter().enumerate() {
        for (j, q) in b.iter().enumerate() {
            out.extend(Network::chord_hits(one(p), one(q), false).into_iter().map(|(s, t, overlap, ..)| (i, j, s, t, overlap)));
        }
    }
    out
}

/// Rails closer than this at the node start on one track.
const SAME_START_M: f64 = TRACK_PITCH_M / 2.0;

/// The derived graph (`Network::dg`).
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    /// Per piece id: its block's first id and size, and how many tracks it has now (0 while dead).
    block: Vec<(u32, u8, u8)>,
    /// T-4116: every block a piece has had, for the pieces that outgrew their first (piece, first id, size), sorted. A
    /// piece takes the first of its blocks that holds its tracks, so an edit and its inverse with no services worked out
    /// between (a preview, a refused edit) give its tracks their ids back and the running lines' runs still name them.
    homes: Vec<(u32, u32, u8)>,
    tracks: Vec<Track>,
    nodes: Vec<NodeTracks>,
}

/// The way of the track in slot `slot` (from the left looking a to b) of a piece of `n >= 2` tracks whose record
/// sets none (`TrackRec::way` 0): doubles side by side (`left, right` with right-hand running), for 4 tracks grouped by
/// direction (`left, left, right, right`, T-5186), and for odd `n >= 3` the middle track (`n / 2`) runs both ways
/// (T-5140: `[Westbound, Two-way, Eastbound]` on 3-track).
pub fn default_way(n: usize, slot: usize, right_hand: bool) -> u8 {
    let (right, left) = if right_hand { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
    if n % 2 == 1 {
        let mid = n / 2;
        if slot == mid {
            return WAY_AB | WAY_BA;
        }
        let idx = if slot > mid { slot - 1 } else { slot };
        return if idx % 2 == 0 { left } else { right };
    }
    if n == 4 {
        return if slot < 2 { left } else { right };
    }
    let s = n - 1 - slot;
    if s % 2 == 0 { right } else { left }
}

/// The tracks of a piece whose slots run `ways` (from the left looking a to b), in id order (a to b first, then
/// across from the right): the slot and the offset, 4 m apart about the centre line.
fn layout(ways: &[u8]) -> Vec<(usize, f32)> {
    let n = ways.len();
    let mut slots: Vec<usize> = (0..n).rev().collect();
    slots.sort_by_key(|&slot| ways[slot] & WAY_AB == 0);
    slots.into_iter().map(|slot| (slot, (((n - 1 - slot) as f64 - (n as f64 - 1.0) / 2.0) * TRACK_PITCH_M) as f32)).collect()
}

/// T-3954: a stretch of a line's path in authored terms, as the save names it: the piece (one bundle per piece until
/// stations stop splitting track, stage 4a), the slot of its track from the left looking a to b (TWT7's order of a
/// bundle's tracks; None on a piece no longer there, a broken line's), and the direction. In memory an entry names
/// the track by its key (`net::entry`); `Network::span_of` and `span_entry` are the one crossing between the two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackSpan {
    pub piece: u32,
    pub slot: Option<u8>,
    /// The part of the track (`net::path_part`).
    pub part: u32,
    pub dir: u8,
}

/// The slot (TWT7's order, from the left looking a to b) of the track a piece of `tracks` tracks, none of them with
/// a way of its own, has running `dir`: single track's one track whichever way it runs, double track's right one
/// carrying a to b with right-hand running (as `layout` lays them).
pub fn span_slot(tracks: u8, right_hand: bool, dir: u8) -> Option<u8> {
    match tracks {
        1 => Some(0),
        2 => Some(((dir == 0) == right_hand) as u8),
        _ => None,
    }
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

    /// T-4770: every track of piece `e` runs the same one way: one-way single track, or a bundle whose tracks all run
    /// a to b (or all b to a).
    pub fn one_way_piece(&self, e: u32) -> bool {
        let mut ts = self.piece_tracks(e);
        let Some(w) = ts.next().map(|t| self.track(t).way) else { return false };
        w != WAY_AB | WAY_BA && ts.all(|t| self.track(t).way == w)
    }

    /// The track a path entry runs on; None where its piece has no track of its key, or that track does not run its
    /// way.
    pub fn track_of(&self, p: PathEntry) -> Option<TrackId> {
        let want = if path_dir(p) == 0 { WAY_AB } else { WAY_BA };
        let key = path_key(p);
        self.piece_tracks(path_edge(p)).find(|&t| self.dg.tracks[t.0 as usize].key == key).filter(|t| self.dg.tracks[t.0 as usize].way & want != 0)
    }

    /// The entry of track `t` running `dir`.
    pub fn track_entry(&self, t: TrackId, dir: u32) -> PathEntry {
        let tr = self.track(t);
        entry(tr.piece, tr.key, dir)
    }

    /// Each slot's way (`WAY_*`) on piece `e`, as the compile lays them and trains run: single track's from `edge_way`;
    /// on 2+ tracks `Tracks::run_ways` (laid way, or both ways while held until Construct).
    pub fn slot_ways(&self, e: u32) -> Vec<u8> {
        let t = &self.edge_recs[e as usize];
        if t.recs().len() == 1 {
            return vec![match self.edge_way(e) {
                1 => WAY_AB,
                2 => WAY_BA,
                _ => WAY_AB | WAY_BA,
            }];
        }
        t.run_ways(self.right_hand)
    }

    /// Laid way (`WAY_*`) of one `slot` on piece `e` (single track's from `edge_way`; on 2+ tracks `Tracks::way`,
    /// ignoring `holds`).
    pub fn laid_way(&self, e: u32, slot: usize) -> u8 {
        let t = &self.edge_recs[e as usize];
        let n = t.recs().len();
        if slot >= n {
            return 0;
        }
        if n == 1 {
            return match self.edge_way(e) {
                1 => WAY_AB,
                2 => WAY_BA,
                _ => WAY_AB | WAY_BA,
            };
        }
        t.way(slot, self.right_hand)
    }

    /// Way (`WAY_*`) of one `slot` on piece `e` (`slot_ways(e)[slot]` without allocating).
    pub fn slot_way(&self, e: u32, slot: usize) -> u8 {
        let t = &self.edge_recs[e as usize];
        if slot < t.recs().len() && t.recs().len() > 1 && t.holds(slot) {
            return WAY_AB | WAY_BA;
        }
        self.laid_way(e, slot)
    }

    /// Piece `e` of two or more tracks runs ways other than the running side's (`Tracks::own_ways`).
    pub fn piece_own_ways(&self, e: u32) -> bool {
        self.edge_recs[e as usize].own_ways()
    }

    /// `Tracks::shares_a_way` for piece `e`.
    pub fn piece_shares_a_way(&self, e: u32) -> bool {
        self.edge_recs[e as usize].shares_a_way(self.right_hand)
    }

    /// T-4024: what the tracks `of` piece `e` cost against double track, by kind (`Tracks::shares`), from its records
    /// alone, so a price never waits on the compile.
    pub fn track_shares(&self, e: u32, of: Priced) -> [(TrackKind, f64); 2] {
        let (tracks, kind) = (&self.edge_recs[e as usize], self.edge_kind[e as usize]);
        let all = tracks.shares(kind, |_| true);
        if of == Priced::All {
            return all;
        }
        let built = if self.edge_planned(e) { tracks.shares(kind, |t| !t.planned) } else { all };
        if of == Priced::Built { built } else { [0, 1].map(|k| (all[k].0, all[k].1 - built[k].1)) }
    }

    // ---- T-4085: tracks still in the blueprint on a constructed piece (`TrackRec::planned`)

    /// Constructed piece `e` has tracks still in the blueprint.
    pub fn edge_planned(&self, e: u32) -> bool {
        self.edge_ok(e) && self.edge_built[e as usize] && self.edge_recs[e as usize].any_planned()
    }

    /// The pieces Construct all builds: blueprint ones not switched off, and constructed ones with planned tracks.
    pub fn blueprint_edges(&self) -> Vec<u32> {
        (0..self.edge_count() as u32).filter(|&e| self.edge_ok(e) && (!self.edge_built[e as usize] && !self.edge_off[e as usize] || self.edge_planned(e))).collect()
    }

    /// The stations Construct All builds: those still in the blueprint and not switched off, and T-4829 constructed ones
    /// with platform sides held until Construct (`station_planned`).
    pub fn blueprint_stations(&self) -> Vec<u32> {
        (0..self.node_count() as u32).filter(|&n| self.node_ok(n) && self.platform_len(n) > 0 && (!self.station_built(n) && !self.station_off(n) || self.station_built(n) && self.station_planned(n))).collect()
    }

    /// Path entry `p` runs on constructed track: its piece is constructed and its track is not still in the blueprint.
    pub fn entry_built(&self, p: PathEntry) -> bool {
        let e = path_edge(p);
        self.edge_ok(e) && self.edge_built[e as usize] && !self.edge_recs[e as usize].recs().iter().any(|t| t.key == path_key(p) && t.planned)
    }

    /// How many of piece `e`'s tracks are constructed.
    pub fn built_tracks(&self, e: u32) -> u8 {
        if !self.edge_ok(e) || !self.edge_built[e as usize] {
            return 0;
        }
        self.edge_recs[e as usize].recs().iter().filter(|t| !t.planned).count() as u8
    }

    /// Loose additions cannot change a loop or turn. On an isolated piece all tracks are usable.
    pub(crate) fn line_slots(&self, e: u32, built: bool) -> impl ExactSizeIterator<Item = usize> {
        let mut slots = [0; super::tracks::MAX_TRACKS];
        let mut count = 0;
        if self.edge_ok(e) && (!built || self.edge_built[e as usize]) {
            let recs = self.edge_recs[e as usize].recs();
            for (slot, rec) in recs.iter().enumerate() {
                if !built || !rec.planned {
                    slots[count] = slot;
                    count += 1;
                }
            }
            if count > 1 {
                let mut paired = 0;
                for i in 0..count {
                    let slot = slots[i];
                    if recs[slot].end.iter().enumerate().any(|(w, &id)| {
                        let n = self.end_node(e, w as u32);
                        self.port_count(n) >= 2 && if id == 0 {
                            self.has_track_partner(e, w, slot)
                        } else {
                            self.conns_at(n).iter().any(|&(a, b)| a == id || b == id)
                        }
                    }) {
                        slots[paired] = slot;
                        paired += 1;
                    }
                }
                if paired != 0 { count = paired; }
            }
        }
        slots.into_iter().take(count)
    }

    /// What piece `e`'s planned tracks add to its price, US$M: their share of its track, the road crossings being the
    /// piece's and paid with it.
    pub fn planned_cost(&self, e: u32) -> f64 {
        if !self.edge_planned(e) {
            return 0.0;
        }
        let i = e as usize;
        super::cost::track_cost_kinds(self.edge_len[i], self.edge_vert(e), self.edge_water(e), self.edge_terrain(e), self.track_shares(e, Priced::Planned))
    }

    /// High speed if any constructed track of piece `e` is, `of` naming each track's kind: what its built part is
    /// priced at and a change of type is told by. A track still in the blueprint counts for neither. With none built,
    /// the piece's own.
    pub(crate) fn built_edge_kind(&self, e: u32, of: impl Fn(u8) -> TrackKind) -> TrackKind {
        let built = self.edge_recs[e as usize].recs().iter().filter(|t| !t.planned);
        built.map(|t| of(t.key)).reduce(|a, b| if b.is_hsr() { b } else { a }).unwrap_or(self.edge_kind[e as usize])
    }

    /// A constructed piece keeps its road crossings when more tracks are planned beside it. Nothing for a blueprint piece.
    pub(crate) fn built_edge_cost(&self, e: u32) -> f64 {
        if !self.edge_built[e as usize] {
            return 0.0;
        }
        self.edge_cost[e as usize] - self.planned_cost(e)
    }

    /// Whether piece `e` is drawn track by track, each line and train on the track its path names (T-4034): more than
    /// two tracks, or (T-4038) two with explicit ways and no laid side, or (T-4085) a constructed piece with a track still in the
    /// blueprint, which is drawn as blueprint, or (T-4828) a track of it pushed aside by a station's platforms
    /// (`Network::spread_all`). Other pieces draw as one stroke, trains keeping to their side.
    pub fn drawn_by_track(&self, e: u32) -> bool {
        self.edge_ok(e) && (self.edge_tracks[e as usize] > 2
            || (self.piece_own_ways(e) && self.edge_recs[e as usize].laid_side(self.right_hand).is_none())
            || self.edge_planned(e) || self.spread_all().pieces.contains(&e))
    }

    /// The track paired with `t` when its piece is drawn as one pair (`!drawn_by_track`, partner != self); None otherwise.
    pub fn paired_partner(&self, t: TrackId) -> Option<TrackId> {
        let tr = self.track(t);
        tr.partner.filter(|&q| q != t && !self.drawn_by_track(tr.piece))
    }

    /// A planned track still needs its own blueprint stroke.
    pub fn shares_line_stroke(&self, e: u32) -> bool {
        self.edge_ok(e) && self.edge_tracks[e as usize] >= 2 && !self.edge_planned(e)
    }

    /// The entry running `dir` on piece `e` on the first track (in id order) that runs that way: how an entry that
    /// names only a piece and a direction (old saves, the app's) is read. Key 0 where none runs it (a broken line's
    /// entry on a dead piece, or against one-way single track).
    pub fn entry_for(&self, e: u32, dir: u32) -> PathEntry {
        if !self.edge_ok(e) {
            return entry(e, 0, dir);
        }
        let want = if dir == 0 { WAY_AB } else { WAY_BA };
        let ways = self.slot_ways(e);
        let recs = self.edge_recs[e as usize].recs();
        let key = layout(&ways).into_iter().find(|&(s, _)| ways[s] & want != 0).map_or(recs[0].key, |(s, _)| recs[s].key);
        entry(e, key, dir)
    }

    /// Path entry `p` on the track of its piece that runs its way where the track it names no longer does (its key
    /// gone, or the track laid again another way); None where it runs, or no track of its piece runs that way.
    pub fn rekeyed(&self, p: PathEntry) -> Option<PathEntry> {
        self.rekeyed_on(p, false)
    }

    pub(crate) fn rekeyed_on(&self, p: PathEntry, widened: bool) -> Option<PathEntry> {
        let e = path_edge(p);
        // After widening, a stub derived from the new tracks cannot justify keeping the old key.
        if !self.edge_ok(e) || (if widened { self.track_of(p) } else { self.entry_track(p) }).is_some() {
            return None;
        }
        // T-4770 (T-4758 b9): first the partner of the track it names, which runs its way where the side switch turned
        // that track round, so a line keeps to its pair of a quad
        let key = path_key(p);
        if let Some(partner) = self.piece_tracks(e).find(|&t| self.dg.tracks[t.0 as usize].key == key).and_then(|t| self.track(t).partner) {
            let q = with_field(self.track_entry(partner, path_dir(p)), part_field(p));
            if self.track_of(q) == Some(partner) {
                return Some(q);
            }
        }
        let q = with_field(self.entry_for(e, path_dir(p)), part_field(p));
        self.track_of(q).is_some().then_some(q)
    }

    /// T-3954 (05-sim section 6): the entry a return run takes for path entry `p` run backward: its track's partner,
    /// the other way. None where the track has no partner (a one-way single) or the partner does not run that way.
    pub fn partner_entry(&self, p: PathEntry) -> Option<PathEntry> {
        let partner = self.track(self.track_of(p)?).partner?;
        let q = with_field(self.track_entry(partner, 1 - path_dir(p)), part_field(p));
        (self.track_of(q) == Some(partner)).then_some(q)
    }

    /// Path entry `p`'s piece run the other way: on its partner where that runs so (`partner_entry`), else on the
    /// first track that runs that way (`entry_for`; which may be none, so the entry does not run).
    pub fn reverse_entry(&self, p: PathEntry) -> PathEntry {
        self.partner_entry(p).unwrap_or_else(|| with_field(self.entry_for(path_edge(p), 1 - path_dir(p)), part_field(p)))
    }

    /// The entries leaving through port end code `c` (`edge << 1 | end`): one per track of its piece that runs
    /// away from the node there, on the part at that end.
    pub fn port_entries(&self, c: u32) -> impl Iterator<Item = PathEntry> + '_ {
        let (e, which) = (c >> 1, c & 1);
        let want = if which == 0 { WAY_AB } else { WAY_BA };
        let k = self.enter_part(e, which);
        self.piece_tracks(e).filter(move |&t| self.track(t).way & want != 0).map(move |t| with_part(self.track_entry(t, which), k))
    }

    /// T-3954: a path entry as a span of the track it runs on, as the save names it (`TrackSpan`).
    pub fn span_of(&self, p: PathEntry) -> TrackSpan {
        let e = path_edge(p);
        let slot = if self.edge_ok(e) { self.edge_recs[e as usize].slot_of(path_key(p)) } else { None };
        TrackSpan { piece: e, slot, part: part_field(p), dir: path_dir(p) as u8 }
    }

    /// A span as a path entry: the track in its slot (key 0 on a dead piece or a slot past the piece's tracks).
    pub fn span_entry(&self, s: TrackSpan) -> PathEntry {
        let key = s.slot.filter(|_| self.edge_ok(s.piece)).and_then(|k| self.edge_recs[s.piece as usize].recs().get(k as usize)).map_or(0, |r| r.key);
        entry_field(s.piece, key, s.part, s.dir as u32)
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
        let homes = &mut self.dg.homes;
        let at = homes.partition_point(|h| h.0 < e);
        let home = homes[at..].iter().take_while(|h| h.0 == e).find(|h| h.2 as usize >= n).map(|h| (h.1, h.2));
        let to = match home {
            _ if n == 0 || n <= size as usize && home.map_or(true, |h| h.0 == first) => None,
            Some(h) => Some(h),
            None => {
                if size > 0 && !homes[at..].iter().any(|h| h.0 == e) {
                    homes.insert(at, (e, first, size));
                }
                // at least two, so single track doubled keeps its block
                let b = (self.dg.tracks.len() as u32, n.max(2) as u8);
                let end = homes[at..].partition_point(|h| h.0 == e) + at;
                homes.insert(end, (e, b.0, b.1));
                self.dg.tracks.resize(self.dg.tracks.len() + b.1 as usize, NO_TRACK);
                Some(b)
            }
        };
        if let Some((f, s)) = to {
            for t in first..first + size as u32 {
                self.dg.tracks[t as usize] = NO_TRACK;
            }
            (first, size) = (f, s);
        }
        let ways = if n == 0 { vec![] } else { self.slot_ways(e) };
        let tracks = layout(&ways);
        let recs = self.edge_recs[i].recs().to_vec();
        // the id of the track in slot `s`
        let id_at = |s: usize| tracks.iter().position(|t| t.0 == s).map(|k| TrackId(first + k as u32));
        for k in 0..size as usize {
            self.dg.tracks[first as usize + k] = match tracks.get(k) {
                Some(&(slot, off)) => {
                    let (r, way) = (recs[slot], ways[slot]);
                    // single track pairs with itself where it runs both ways, whatever its record says; so does a
                    // track held running both ways (T-4520), its partner still planned
                    let held = self.edge_recs[i].holds(slot);
                    let partner = if n == 1 || held {
                        (way == WAY_AB | WAY_BA).then_some(TrackId(first + k as u32))
                    } else {
                        r.partner.and_then(|p| recs.iter().position(|q| q.key == p)).and_then(id_at)
                    };
                    // (T-4727: a base offset of its own, else its slot's)
                    let off = r.off.map_or(LineOff::left(off as f64), |c| LineOff::left(c.own_line_m() as f32 as f64));
                    Track { piece: e, key: r.key, way, off, partner, loose: r.join.map(|j| j == Join::Loose), linked: r.join.map(Join::is_link), end: r.end }
                }
                None => NO_TRACK,
            };
        }
        self.dg.block[i] = (first, size, n as u8);
    }

    // ---- nodes

    pub fn node_compiled(&self, n: u32) -> &NodeTracks {
        static NONE: NodeTracks = NodeTracks { ends: vec![], moves: vec![], turns: vec![], order: vec![] };
        self.dg.nodes.get(n as usize).unwrap_or(&NONE)
    }

    /// The width of piece `e`'s tracks, centre to centre of the outer two (0 for single track).
    pub(crate) fn piece_width(&self, e: u32) -> f64 {
        let offs = self.piece_tracks(e).map(|t| self.track(t).off.own_line_m());
        let (lo, hi) = offs.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| (lo.min(o), hi.max(o)));
        if lo.is_finite() { hi - lo } else { 0.0 }
    }

    /// Ends share a place unless their drawn rails meet at the node or cross within RANK_D. Places join tracks and pick
    /// the straightest way on; what crosses goes by `order_ends`.
    pub(super) fn compile_node(&mut self, n: u32) {
        let i = n as usize;
        if self.dg.nodes.len() <= i {
            self.dg.nodes.resize(i + 1, NodeTracks::default());
        }
        self.dg.nodes[i] = self.build_node_tracks(n);
    }

    pub(super) fn build_node_tracks(&self, n: u32) -> NodeTracks {
        let i = n as usize;
        let p = self.ports_at(n);
        // Only physical ends can carry Join::Link.
        let real = self.node_ports[i].n as usize;
        let host = self.blueprint_host(n);
        let k = if self.node_ok(n) { p.n as usize } else { 0 };
        let mut onto = vec![None; k];
        let mut count = [0; 2];
        for (j, target) in onto.iter_mut().enumerate() {
            if j < real { *target = self.linked_onto(n, &p, j); }
            if target.is_none() {
                count[p.side[j] as usize] += 1;
            }
        }
        let mut start = vec![0; k + 1];
        let mut layout = Vec::new();
        let mut drawn: Vec<EndRails> = Vec::with_capacity(k);
        let mut compare = vec![false; k];
        for j in 0..k {
            let c = p.end[j];
            let mid = host.filter(|_| j >= real).map(|(_, _, b)| b.chainage());
            for t in self.piece_tracks(c >> 1) {
                let off = mid.map_or_else(|| self.track(t).off, |s| self.node_rail(t).off_at(s));
                layout.push((t, self.place_of(n, j, off).node_left_m()));
            }
            start[j + 1] = layout.len();
            compare[j] = onto[j].is_none() && count[p.side[j] as usize] > 1 && !self.edge_pieces(c >> 1).is_empty();
            let len = self.edge_len[(c >> 1) as usize];
            let from = mid.unwrap_or(if c & 1 == 0 { 0.0 } else { len });
            let rails: Vec<_> = if compare[j] || k >= 3 { self.piece_tracks(c >> 1).map(|t| self.node_rail(t)).collect() } else { vec![] };
            drawn.push(EndRails {
                place: rails.iter().map(|r| self.place_of(n, j, r.off_at(from)).node_left_m()).collect(),
                rails,
                from,
                to: if c & 1 == 0 { len } else { 0.0 },
                far: self.end_node(c >> 1, 1 - (c & 1)),
            });
        }
        let range = |j: usize| start[j]..start[j + 1];
        // Where the rails of two ends that start apart meet within RANK_D; None where they share a starting track.
        let chords: Vec<_> = (0..k).map(|j| if compare[j] { drawn[j].chords(super::net::RANK_D) } else { vec![] }).collect();
        let mut meets: Vec<Option<Vec<RailHit>>> = vec![None; k * k];
        for a in 0..k {
            for b in a + 1..k {
                let apart = p.side[a] == p.side[b] && compare[a] && compare[b]
                    && drawn[a].place.iter().all(|x| drawn[b].place.iter().all(|y| (x - y).abs() >= SAME_START_M));
                if apart {
                    meets[a * k + b] = Some(rail_pairs_hit(&chords[a], &chords[b]));
                }
            }
        }
        let together = |a: usize, b: usize| meets[a.min(b) * k + a.max(b)].as_ref().is_some_and(|hits| hits.is_empty());
        let mut place = vec![0.0; k];
        for side in 0..2u8 {
            let mut idx: Vec<_> = (0..k).filter(|&j| p.side[j] == side && onto[j].is_none()).collect();
            idx.sort_by_key(|&j| p.rank[j]);
            let mut first = 0;
            let mut next = None;
            while first < idx.len() {
                let mut end = first + 1;
                while end < idx.len() && idx[first..end].iter().all(|&a| together(a, idx[end])) {
                    end += 1;
                }
                let group = &idx[first..end];
                // A lone piece's tracks can ease onto the same point. Keep their stored order
                // so Auto pairing cannot feed back through the eases it sets.
                if group.len() > 1 {
                    for &j in group {
                        for (track, &off) in layout[range(j)].iter_mut().zip(&drawn[j].place) {
                            track.1 = off;
                        }
                    }
                }
                let offsets = group.iter().flat_map(|&j| &layout[range(j)]).map(|r| r.1);
                let (lo, hi) = offsets.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), o| (l.min(o), h.max(o)));
                let at = next.map_or(0.0, |x: f64| x - lo);
                for &j in group {
                    place[j] = at;
                }
                next = Some(at + hi + END_GAP_M);
                first = end;
            }
        }
        // The end of the track a crossover leaves, as an index into `layout` (and `ends`, laid in the same order).
        let left = |(q, target): (usize, TrackId)| range(q).find(|&h| layout[h].0 == target).unwrap();
        let mut nt = NodeTracks::default();
        for j in 0..k {
            let (out, inn) = if p.end[j] & 1 == 0 { (WAY_AB, WAY_BA) } else { (WAY_BA, WAY_AB) };
            for &(t, off) in &layout[range(j)] {
                let tr = self.track(t);
                let pos = match onto[j] {
                    Some(on) => place[on.0] + layout[left(on)].1,
                    None => place[j] + off,
                };
                nt.ends.push(TrackEnd { track: t, port: PortIx(j as u16), arrive: tr.way & inn != 0, leave: tr.way & out != 0, pos: pos as f32 });
            }
        }
        if k >= 3 {
            // A crossover's end lies where the track it leaves does, across the node.
            let seat = |j: usize, h: usize| onto[j].map_or((j, h - start[j]), |on| (on.0, left(on) - start[on.0]));
            let sign = |d: f64| if d > 0.0 { 1 } else if d < 0.0 { -1 } else { 0 };
            let ends = nt.ends.len();
            nt.order = vec![0; ends * ends];
            for a in 0..k {
                for b in (a..k).filter(|&b| p.side[b] == p.side[a]) {
                    let pieces = (a != b && compare[a] && compare[b]).then(|| self.order_ends(&drawn[a], &drawn[b], meets[a * k + b].as_deref()));
                    for g in range(a) {
                        for h in range(b) {
                            let ((q, x), (r, y)) = (seat(a, g), seat(b, h));
                            let v = if q == r || (onto[a].is_none() && onto[b].is_none()) {
                                let by_rails = pieces.as_ref().and_then(|v| v[x * range(b).len() + y]);
                                by_rails.unwrap_or_else(|| sign((nt.ends[g].pos - nt.ends[h].pos) as f64))
                            } else {
                                let d = drawn[q].place[x] - drawn[r].place[y];
                                if d.abs() < SAME_START_M { 0 } else { sign(d) }
                            };
                            nt.order[g * ends + h] = v;
                            nt.order[h * ends + g] = -v;
                        }
                    }
                }
            }
        }
        let station = k > 0 && self.platform_len(i as u32) > 0;
        let bare = k > 0 && !station && self.turn_end(n);
        // 01-model "Node" 1 and the node's pairs of track end ids (T-4826, `net/conns.rs`): which track meets which
        let at: Vec<EndAt> = nt
            .ends
            .iter()
            .map(|x| self.end_at(n, x))
            .collect();
        {
            let connect = self.connector(n, &p, &at, true);
            // R9: a crossover's end lies on the track it leaves, so it also meets all that the piece carrying that track on meets.
            let along = |a: usize, b: usize| {
                onto[at[a].port as usize].is_some_and(|on| {
                    let w = left(on);
                    (0..k).filter(|&j| range(j).len() >= 2).flat_map(range).any(|h| connect(h, w) && connect(h, b))
                })
            };
            let connect = |a, b| connect(a, b) || along(a, b) || along(b, a);
            for (a, x) in nt.ends.iter().enumerate() {
                if !x.arrive {
                    continue;
                }
                let first = nt.moves.len();
                for (b, y) in nt.ends.iter().enumerate() {
                    if !y.leave || (x.port.0 as usize >= real && y.port.0 as usize >= real) {
                        continue;
                    }
                    if self.compiled_port_side(n, x.port) != self.compiled_port_side(n, y.port) {
                        if connect(a, b) {
                            nt.moves.push((a as u16, b as u16));
                        }
                    } else if station && y.track == self.turn_track(x.track) || bare && y.track == x.track {
                        // T-5049: a train reverses on its own track (`way == 3`); only a ring takes it to another here
                        nt.turns.push((a as u16, b as u16));
                    }
                }
                // Straightest leaving track first within each leaving port, preserving port order
                // for junction tables and node rows.
                if nt.moves.len() - first > 1 {
                    nt.moves[first..].sort_by(|m1, m2| {
                        let e1 = &nt.ends[m1.1 as usize];
                        let e2 = &nt.ends[m2.1 as usize];
                        e1.port
                            .cmp(&e2.port)
                            .then_with(|| (x.pos - e1.pos).abs().total_cmp(&(x.pos - e2.pos).abs()))
                            .then_with(|| m1.1.cmp(&m2.1))
                    });
                }
            }
        }
        nt
    }

    /// Which rails of piece end `a` lie left (1) or right (-1) of which of `b`, a row for each of `a`'s, where these two
    /// pieces alone show it; None leaves it to their places. `meets` is where they meet within RANK_D, known where they
    /// start apart.
    fn order_ends(&self, a: &EndRails, b: &EndRails, meets: Option<&[RailHit]>) -> Vec<Option<i8>> {
        let pairs = || (0..a.place.len()).flat_map(|i| (0..b.place.len()).map(move |j| (i, j)));
        let gap = |(i, j): (usize, usize)| a.place[i] - b.place[j];
        // A single midway between a double's rails starts exactly half a pitch from both, and shares their start.
        let apart = pairs().all(|ij| gap(ij).abs() >= SAME_START_M + 0.01);
        let d = a.reach().min(b.reach());
        let short;
        let hits = match meets {
            Some(hits) if apart => hits,
            _ if d < super::net::RANK_D => {
                short = rail_pairs_hit(&a.chords(d), &b.chords(d));
                &short
            }
            _ => return vec![None; a.place.len() * b.place.len()],
        };
        let lies = |ij: (usize, usize)| {
            let mine = || hits.iter().filter(move |h| (h.0, h.1) == ij && !self.meet_beyond(a, b, h));
            let swaps = mine().count() % 2 == 1;
            (!mine().any(|h| h.4)).then_some((if (gap(ij) > 0.0) != swaps { 1 } else { -1 }, swaps))
        };
        if apart {
            return pairs().map(|ij| lies(ij).map(|l| l.0)).collect();
        }
        // Rank compares a piece this short at another distance than its neighbour, so rails that cross go first. Rails
        // closer than 0.5 m may only be easing off one track.
        let mut crossed = pairs().filter(|&ij| gap(ij).abs() >= 0.5).filter_map(lies).filter(|l| l.1).map(|l| l.0);
        let side = crossed.next().filter(|&v| crossed.all(|w| w == v));
        vec![side; a.place.len() * b.place.len()]
    }

    /// Whether hit `h` is only the two rails coming together at the node both pieces end at.
    fn meet_beyond(&self, a: &EndRails, b: &EndRails, &(i, j, s, t, _): &RailHit) -> bool {
        a.far == b.far && (a.to - s).abs() < SHARED_NODE_CLEAR && (b.to - t).abs() < SHARED_NODE_CLEAR && {
            let ((x, y, _), (u, v, _)) = (a.rails[i].pos_at(a.to), b.rails[j].pos_at(b.to));
            frame::wrap_dx(x - u).hypot(y - v) < SAME_START_M * self.k_at(y)
        }
    }

    /// The end across node ports `p` from single track at port `j` that holds the link the single's end there holds
    /// (`Join::Link`), on a piece of two or more tracks: its port and track id. None for any other end.
    fn linked_target(&self, n: u32, p: &Ports, j: usize) -> Option<(usize, TrackId)> {
        let [r] = self.edge_recs[(p.end[j] >> 1) as usize].recs() else { return None };
        let w = (p.end[j] & 1) as usize;
        let id = r.end[w];
        if !r.join[w].is_link() || id == 0 {
            return None;
        }
        // the ends its node pairs it with (T-4826)
        let mates: Vec<u32> = self.conns_at(n).iter().filter_map(|&(a, b)| (a == id).then_some(b).or((b == id).then_some(a))).collect();
        (0..p.n as usize).filter(|&q| p.side[q] != p.side[j]).find_map(|q| {
            let (o, end) = (p.end[q] >> 1, (p.end[q] & 1) as usize);
            let recs = self.edge_recs[o as usize].recs();
            let key = recs.iter().find(|t| {
                let id = self.end_id_at(n, o, t.key, end);
                id != 0 && mates.contains(&id)
            }).filter(|_| recs.len() >= 2)?.key;
            let t = self.piece_tracks(o).find(|&t| self.track(t).key == key)?;
            Some((q, t))
        })
    }

    /// Stretch along piece `m` from chainage `start_s` (blueprint-node index `start_ix`, 0 when not at a blueprint
    /// node) in direction `fwd` (`true` = toward B) to the next blueprint node in the same anchor part (when
    /// `view.planned_stations`) or piece end (`!view.planned_stations`). When `!view.planned_stations`, produces one entry per anchor-station
    /// part from `start_s` to `far` so the last entry ends at `far`, matching a running line's own path.
    pub(in crate::track) fn stretch(&self, m: u32, start_s: f64, start_ix: u32, fwd: bool, key: u8, view: super::net::View) -> Stretch {
        let len = self.edge_len[m as usize];
        let dir = u32::from(!fwd);
        let part0 = self.blueprint_part(m, start_s);
        if !view.planned_stations {
            let (far, lo, hi) = if fwd { (self.end_node(m, 1), start_s, len) } else { (self.end_node(m, 0), 0.0, start_s) };
            let n_parts = self.cuts_of(m).len() as u32 + 1;
            let entries: Vec<PathEntry> = if fwd {
                (part0..n_parts).map(|k| super::net::entry_part(m, key, k, dir)).collect()
            } else {
                (0..=part0).rev().map(|k| super::net::entry_part(m, key, k, dir)).collect()
            };
            return Stretch { far, step: HostStep { piece: m, same_dir: fwd, lo, hi, whole: lo == 0.0 && hi == len, aside: 0.0 }, entries };
        }
        let bps = self.edge_recs[m as usize].blueprint_nodes();
        let (far, lo, hi, span) = if fwd {
            match bps.iter().enumerate().find(|&(i, b)| i as u32 + 1 != start_ix && b.chainage() > start_s && self.blueprint_part(m, b.chainage()) == part0) {
                Some((i, b)) => (b.node, start_s, b.chainage(), [start_ix, i as u32 + 1]),
                None => (self.end_node(m, 1), start_s, len, [start_ix, 0]),
            }
        } else {
            match bps.iter().enumerate().rev().find(|&(i, b)| i as u32 + 1 != start_ix && b.chainage() < start_s && self.blueprint_part(m, b.chainage()) == part0) {
                Some((i, b)) => (b.node, b.chainage(), start_s, [i as u32 + 1, start_ix]),
                None => (self.end_node(m, 0), 0.0, start_s, [0, start_ix]),
            }
        };
        let entry = super::net::with_span(super::net::entry_part(m, key, part0, dir), span);
        Stretch { far, step: HostStep { piece: m, same_dir: fwd, lo, hi, whole: lo == 0.0 && hi == len, aside: 0.0 }, entries: vec![entry] }
    }

    /// Stretch along piece `c >> 1` leaving node `n` in direction `c & 1` (`0` = toward B, `1` = toward A).
    pub(in crate::track) fn stretch_from(&self, n: u32, c: u32, key: u8, view: super::net::View) -> Stretch {
        let (m, mw) = (c >> 1, c & 1);
        if !view.planned_stations {
            let s0 = if mw == 0 { 0.0 } else { self.edge_len[m as usize] };
            return self.stretch(m, s0, 0, mw == 0, key, view);
        }
        let s0 = self.port_s(n, c);
        let start_ix = self.edge_recs[m as usize].blueprint_nodes().iter().position(|b| b.node == n).map_or(0, |i| i as u32 + 1);
        self.stretch(m, s0, start_ix, mw == 0, key, view)
    }

    /// What single `e` links by its nodes' pairs: 2+ tracks to single track (a tail merge, true), 2+ tracks to 2+ (a
    /// crossover, false), or neither. A blueprint node counts the tracks it was laid across, since a batch can widen its
    /// host before the node knows the new ones.
    pub(in crate::track) fn merges_tail(&self, e: u32) -> Option<bool> {
        let wide = |w: usize| {
            let (n, id) = (self.end_node(e, w as u32), self.edge_recs[e as usize].recs()[0].end[w]);
            let paired = |x: u32| x != 0 && self.conns_at(n).contains(&(id.min(x), id.max(x)));
            if let Some((_, _, b)) = self.blueprint_host(n).filter(|h| h.2.ids().any(paired)) {
                return Some(b.ends.len() >= 2);
            }
            self.node_ports[n as usize].ends().iter().find_map(|&c| {
                let recs = self.edge_recs[(c >> 1) as usize].recs();
                recs.iter().any(|r| paired(r.end[(c & 1) as usize])).then_some(recs.len() >= 2)
            })
        };
        match [wide(0)?, wide(1)?] {
            [false, false] => None,
            [a, b] => Some(a != b),
        }
    }

    /// Host pieces and end offsets of a crossover or tail-merge single (`Network::host_run`).
    pub(crate) fn host_run(&self, e: u32) -> Option<HostRun> {
        if !self.edge_ok(e) {
            return None;
        }
        let [r] = self.edge_recs[e as usize].recs() else { return None };
        if !r.join[0].is_link() || !r.join[1].is_link() {
            return None;
        }
        let (n_a, n_b) = (self.edge_a[e as usize], self.edge_b[e as usize]);
        if n_a == n_b || !self.node_ok(n_a) || !self.node_ok(n_b) {
            return None;
        }
        let tail = self.merges_tail(e)?;
        // From this piece's own line at each end.
        let mut offs = [LineOff::ZERO; 2];
        for w in 0..2u32 {
            let &(o, slot) = self.linked_ends(e << 1 | w, 0).first()?;
            offs[w as usize] = self.off_across([n_a, n_b][w as usize], o, self.edge_recs[(o >> 1) as usize].slot_off_m(slot), e << 1 | w);
        }
        let host_ok = |m: u32| {
            let n = self.edge_recs[m as usize].n();
            if tail { n == 1 } else { n >= 2 }
        };
        let pa = self.ports_at(n_a);
        let pb = self.ports_at(n_b);
        let (j_a, j_b) = (pa.find(e, 0)?, pb.find(e, 1)?);
        let e_len = self.edge_len[e as usize];
        if self.edge_pieces(e).is_empty() || e_len <= 0.0 {
            return None;
        }
        // How far across its host the single goes: a line drawn from rail to rail does, a copy of the host's doesn't.
        let slant_to = |aside: f64, end: f64| if (aside - end).abs() <= 0.5 { 0.0 } else { aside - end };
        // The rails at its ends lie on two of the host's tracks.
        let crossing = |slant: f64| {
            let offs = [offs[0], offs[1] + LineOff::left(slant)];
            (offs[1].gap(offs[0]).abs() > 0.5).then_some(offs)
        };
        let made = std::cell::OnceCell::new();
        let line = || made.get_or_init(|| self.single_line(e));

        // Fast path: 1-hop host stretch between n_a and n_b on the same side as e.
        for q in 0..pa.n as usize {
            if q == j_a || pa.side[q] != pa.side[j_a] {
                continue;
            }
            let (m, mw) = (pa.end[q] >> 1, pa.end[q] & 1);
            if !host_ok(m) {
                continue;
            }
            let Some(qb) = pb.find(m, 1 - mw) else { continue };
            if pb.side[qb] != pb.side[j_b] {
                continue;
            }
            let (s_a, s_b) = (self.port_s(n_a, m << 1 | mw), self.port_s(n_b, m << 1 | (1 - mw)));
            let (lo, hi) = if mw == 0 { (s_a, s_b) } else { (s_b, s_a) };
            let aside = self.host_aside(n_a, e << 1, pa.end[q]);
            let slant = slant_to(aside, self.host_aside(n_b, e << 1 | 1, pb.end[qb]));
            let Some(offs) = crossing(slant) else { continue };
            let step = HostStep { piece: m, same_dir: mw == 0, lo, hi, whole: lo == 0.0 && hi == self.edge_len[m as usize], aside };
            if hi > lo && line().length_fits(hi - lo, e_len, aside, slant) && line().on_hosts(self, &[step], slant) {
                return Some(HostRun { tail, chain: vec![step], offs });
            }
        }

        // Multi-hop path: walk continuing host stretches lying along e.
        // The host's line at the b end, from the single's, as [least, most] of the pieces there.
        let far = std::cell::OnceCell::new();
        let far = || *far.get_or_init(|| {
            (0..pb.n as usize)
                .filter(|&q| q != j_b && pb.side[q] == pb.side[j_b] && host_ok(pb.end[q] >> 1))
                .map(|q| self.host_aside(n_b, e << 1 | 1, pb.end[q]))
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], x| [lo.min(x), hi.max(x)])
        });
        // Its far end first: a branch starts along its host and is well away from it there. `from` is how far along the single it starts.
        let lies_along = |step: HostStep, from: f64| -> bool {
            let l = step.hi - step.lo;
            if l <= 0.0 || far()[0] > far()[1] {
                return false;
            }
            let [lo, hi] = far();
            let asides = [step.aside.min(step.aside - slant_to(step.aside, lo)), step.aside.max(step.aside - slant_to(step.aside, hi))];
            [l, l.min(10.0) * 0.5].into_iter().all(|d| {
                let (px, py, _) = super::geom::pos_at(self.edge_pieces(step.piece), if step.same_dir { step.lo + d } else { step.hi - d });
                lies_between(self.left_near(e, from + d, px, py), asides)
            })
        };
        for q in 0..pa.n as usize {
            if q == j_a || pa.side[q] != pa.side[j_a] {
                continue;
            }
            let (m, mw) = (pa.end[q] >> 1, pa.end[q] & 1);
            if !host_ok(m) {
                continue;
            }
            let Stretch { far: mut next_n, step: first, .. } = self.stretch_from(n_a, m << 1 | mw, 0, super::net::View::Planned);
            let first = HostStep { aside: self.host_aside(n_a, e << 1, pa.end[q]), ..first };
            if next_n == n_b || !lies_along(first, 0.0) {
                continue;
            }
            let mut chain = vec![first];
            let mut sum_len = first.hi - first.lo;
            let mut cur_e = first.piece;
            let mut cur_out_w = u32::from(first.same_dir);
            let mut aside = first.aside;
            let mut hops = 1usize;
            while hops < 32 && (sum_len <= e_len || line().length_fits(sum_len, e_len, aside, 0.0)) {
                if next_n == n_b {
                    let widest = chain.iter().map(|c| c.aside).fold(0.0, |a: f64, b| if b.abs() > a.abs() { b } else { a });
                    let slant = slant_to(aside, self.host_aside(n_b, e << 1 | 1, cur_e << 1 | cur_out_w));
                    if pb.find(cur_e, cur_out_w).is_some_and(|qb| pb.side[qb] == pb.side[j_b])
                        && line().length_fits(sum_len, e_len, widest, slant)
                        && line().on_hosts(self, &chain, slant)
                    {
                        if let Some(offs) = crossing(slant) {
                            return Some(HostRun { tail, chain, offs });
                        }
                    }
                    break;
                }
                if !self.node_ok(next_n) {
                    break;
                }
                let pn = self.ports_at(next_n);
                let Some(in_q) = pn.find(cur_e, cur_out_w) else { break };
                // Prefer continuing along the same piece past an intermediate blueprint node over following a branch off it.
                let pick = |same_piece: bool| {
                    (0..pn.n as usize)
                        .filter(|&k| pn.side[k] != pn.side[in_q])
                        .map(|k| (pn.end[k] >> 1, pn.end[k] & 1))
                        .filter(|&(ne, _)| (ne == cur_e) == same_piece && host_ok(ne))
                        .map(|(ne, nw)| {
                            let st = self.stretch_from(next_n, ne << 1 | nw, 0, super::net::View::Planned);
                            (st.far, HostStep { aside: aside + self.line_step(next_n, cur_e << 1 | cur_out_w, ne << 1 | nw), ..st.step })
                        })
                        .find(|&(_, ns)| {
                            !chain.iter().any(|c| c.piece == ns.piece && c.lo < ns.hi && ns.lo < c.hi)
                                && lies_along(ns, sum_len)
                        })
                };
                let Some((far, ns)) = pick(true).or_else(|| pick(false)) else { break };
                if let Some(last) = chain.last_mut().filter(|l| l.piece == ns.piece && l.same_dir == ns.same_dir) {
                    if ns.same_dir && (last.hi - ns.lo).abs() < 1e-6 {
                        last.hi = ns.hi;
                        last.whole = last.lo == 0.0 && last.hi == self.edge_len[last.piece as usize];
                    } else if !ns.same_dir && (last.lo - ns.hi).abs() < 1e-6 {
                        last.lo = ns.lo;
                        last.whole = last.lo == 0.0 && last.hi == self.edge_len[last.piece as usize];
                    } else {
                        chain.push(ns);
                    }
                } else {
                    chain.push(ns);
                }
                sum_len += ns.hi - ns.lo;
                aside = ns.aside;
                cur_e = ns.piece;
                cur_out_w = u32::from(ns.same_dir);
                next_n = far;
                hops += 1;
            }
        }
        None
    }

    /// How far left of the line of single end `end` that of piece end `c` beside it at node `n` lies, m looking a to b
    /// along the single.
    fn host_aside(&self, n: u32, end: u32, c: u32) -> f64 {
        let aside = self.place_seen(Some((n, c)), LineOff::ZERO, c & 1 == end & 1) - self.place_seen(Some((n, end)), LineOff::ZERO, true);
        if aside.abs() < 1e-3 { 0.0 } else { aside }
    }

    fn single_line(&self, e: u32) -> SingleLine {
        let (pcs, len) = (self.edge_pieces(e), self.edge_len[e as usize]);
        let at = [0.25, 0.5, 0.75].map(|u| {
            let (x, y, _) = super::geom::pos_at(pcs, len * u);
            (u, x, y)
        });
        SingleLine { at, len_tol: (0.01 * len).max(0.5), turn: pcs.iter().map(|p| (p.k * p.plen).abs()).sum() }
    }

    /// `host_run(e)` when `e` is a crossover (2+ tracks at both ends), `None` for a tail merge or other piece.
    pub(crate) fn crossover(&self, e: u32) -> Option<HostRun> {
        self.host_run(e).filter(|r| !r.tail)
    }

    /// Unsplit 2+ track host running beside an orphaned crossover single `e` whose linked piece at one or both ends was
    /// deleted (both ends still `Join::Link`, same side at `edge_a[e]`, same far node, length and line match).
    pub(crate) fn orphan_host(&self, e: u32) -> Option<u32> {
        if !self.edge_ok(e) {
            return None;
        }
        let [r] = self.edge_recs[e as usize].recs() else { return None };
        if !r.join[0].is_link() || !r.join[1].is_link() {
            return None;
        }
        let (n_a, n_b) = (self.edge_a[e as usize], self.edge_b[e as usize]);
        if n_a == n_b || !self.node_ok(n_a) || !self.node_ok(n_b) {
            return None;
        }
        let pa = &self.node_ports[n_a as usize];
        let j_a = pa.find(e, 0)?;
        let e_len = self.edge_len[e as usize];
        if self.edge_pieces(e).is_empty() || e_len <= 0.0 {
            return None;
        }
        (0..pa.n as usize).find_map(|q| {
            if q == j_a || pa.side[q] != pa.side[j_a] {
                return None;
            }
            let (m, mw) = (pa.end[q] >> 1, pa.end[q] & 1);
            (self.edge_recs[m as usize].n() >= 2
                && self.end_node(m, 1 - mw) == n_b
                && {
                    let aside = self.host_aside(n_a, e << 1, pa.end[q]);
                    let slant = aside - self.host_aside(n_b, e << 1 | 1, m << 1 | (1 - mw));
                    let (line, hi) = (self.single_line(e), self.edge_len[m as usize]);
                    let step = HostStep { piece: m, same_dir: mw == 0, lo: 0.0, hi, whole: true, aside };
                    line.length_fits(hi, e_len, aside, slant) && line.on_hosts(self, &[step], slant)
                })
            .then_some(m)
        })
    }

    /// Marks the crossovers of a network from before the mark was saved, by their shape and the game's list of its own
    /// (one between two single tracks has no shape to tell it by).
    pub(crate) fn mark_laid_crossovers(&mut self) {
        let game = self.laid_by_game();
        for e in 0..self.edge_count() as u32 {
            if self.edge_ok(e) && self.edge_tracks[e as usize] == 1
                && (self.crossover(e).is_some() || self.orphan_host(e).is_some() || game.contains(&e))
            {
                self.edge_recs[e as usize].mark_crossover();
            }
        }
    }

    /// Whether `e` is a crossover, which every walk along track passes by: it carries the mark and is no merge (one
    /// drawn beside a double carries the mark too). While an old save loads, its own crossovers have no mark yet.
    pub(crate) fn is_crossover_single(&self, e: u32) -> bool {
        self.edge_ok(e)
            && (self.edge_recs[e as usize].is_crossover() && self.merges_tail(e) != Some(true)
                || self.unmarked_crossovers && self.crossover(e).is_some())
    }

    /// Crossovers whose sole host piece is the whole of `h`, as their edge ends at `h`'s `a` end.
    pub(crate) fn crossovers_on(&self, h: u32) -> impl Iterator<Item = u32> + '_ {
        let nodes = if self.edge_ok(h) { [self.edge_a[h as usize], self.edge_b[h as usize]] } else { [0, 0] };
        self.crossovers_between(h, nodes)
    }

    /// Crossovers beside piece `h` alone from its end or planned junction `n1` to `n2`, as their edge ends at `n1`.
    pub(crate) fn crossovers_between(&self, h: u32, [n1, n2]: [u32; 2]) -> impl Iterator<Item = u32> + '_ {
        let ok = self.edge_ok(h) && self.edge_tracks[h as usize] >= 2 && self.node_ok(n1) && self.node_ok(n2);
        let ends: &[u32] = if ok { self.node_ports[n1 as usize].ends() } else { &[] };
        ends.iter().copied().filter(move |&c| {
            let s = c >> 1;
            s != h
                && self.edge_tracks[s as usize] == 1
                && self.end_node(s, 1 - (c & 1)) == n2
                && self.crossover(s).is_some_and(|r| matches!(r.chain.as_slice(), [st] if st.piece == h))
        })
    }

    pub(crate) fn is_crossover_host(&self, h: u32) -> bool {
        self.crossovers_on(h).next().is_some()
    }

    /// Slot on edge end `to` paired at the node with track `slot` of edge end `c`.
    pub(crate) fn linked_slot(&self, c: u32, slot: usize, to: u32) -> Option<usize> {
        self.linked_ends(c, slot).into_iter().find_map(|(o, sl)| (o == to).then_some(sl))
    }

    /// Slots of host `h` that a crossover beside it lands on, `c` the crossover's end nearest `h`'s `a`: there, then at
    /// its other end.
    pub(crate) fn crossed_slots(&self, c: u32, h: u32) -> Option<[usize; 2]> {
        Some([self.crossed_slot(c, h << 1)?, self.crossed_slot(c ^ 1, h << 1 | 1)?])
    }

    /// The slot of host end `host` that crossover end `c` at the same node lands on.
    fn crossed_slot(&self, c: u32, host: u32) -> Option<usize> {
        let n = self.end_node(c >> 1, c & 1);
        self.linked_ends(c, 0).into_iter()
            .flat_map(|(ce, oslot)| self.linked_ends_at(n, ce, oslot))
            .find_map(|(o, slot)| (o == host).then_some(slot))
    }

    /// The slower of the two tracks crossover `e` joins, each on the piece beside its end, which `kind` gives by piece and
    /// slot; None where a track is unknown.
    pub(crate) fn crossed_kind(&self, e: u32, run: &HostRun, kind: impl Fn(u32, usize) -> TrackKind) -> Option<TrackKind> {
        let at = |w: u32, step: &HostStep| {
            let slot = self.crossed_slot(e << 1 | w, step.piece << 1 | if step.same_dir { w } else { 1 - w })?;
            Some(kind(step.piece, slot))
        };
        Some(at(0, run.chain.first()?)?.slower(at(1, run.chain.last()?)?))
    }

    /// `linked_target` for a crossover's or tail-merge's end only: a parted double's single or linked branch keeps its
    /// own port rank so crossing tracks between is counted as a flat junction.
    pub(crate) fn linked_onto(&self, n: u32, p: &Ports, j: usize) -> Option<(usize, TrackId)> {
        let e = p.end[j] >> 1;
        if self.edge_recs[e as usize].n() != 1 || self.host_at(n, e).is_some() {
            return None;
        }
        self.host_run(e).and_then(|_| self.linked_target(n, p, j))
    }

    /// Whether port `j` at node `n` is a crossover (or tail-merge) single, including an orphaned crossover single
    /// whose linked piece across `n` was deleted while its host 2+ track piece still runs beside it.
    pub(crate) fn is_crossover_port(&self, n: u32, p: &Ports, j: usize) -> bool {
        self.linked_onto(n, p, j).is_some() || self.orphan_host(p.end[j] >> 1).is_some()
    }

    /// Takes the moves between ends `i` and `j` of node `n` out of its table, both ways (a test of what reads it).
    #[cfg(test)]
    pub(crate) fn drop_moves(&mut self, n: u32, i: usize, j: usize) {
        let nt = &mut self.dg.nodes[n as usize];
        let ends = nt.ends.clone();
        let between = |a: u16, b: u16| {
            let (x, y) = (ends[a as usize].port.0 as usize, ends[b as usize].port.0 as usize);
            (x, y) == (i, j) || (x, y) == (j, i)
        };
        nt.moves.retain(|&(a, b)| !between(a, b));
    }

    /// Takes node `n`'s turn moves out of its table (a test of what reads them).
    #[cfg(test)]
    pub(crate) fn drop_turns(&mut self, n: u32) {
        let nt = &mut self.dg.nodes[n as usize];
        nt.turns.clear();
    }

    /// The track end of path entry `p` at node `n`, arriving there (`arrive`) or leaving, as an index into the node's
    /// `ends`.
    pub(super) fn end_index(&self, n: u32, p: PathEntry, arrive: bool) -> Option<usize> {
        let t = self.entry_track(p)?;
        let port = self.path_port(n, path_edge(p), if arrive { 1 - path_dir(p) } else { path_dir(p) })?;
        self.node_compiled(n).ends.iter().position(|x| x.track == t && x.port.0 as usize == port)
    }

    /// The node a path entry arrives at and the index there of the piece end it arrives by.
    pub fn arrive_at(&self, p: PathEntry) -> (u32, Option<usize>) {
        let (_, node) = self.path_nodes(p);
        (node, self.path_port(node, path_edge(p), 1 - path_dir(p)))
    }

    /// The entries a train arriving on path entry `p` may run on into through its node without turning back (the
    /// node's moves from its track end), with the index of the piece end each leaves by.
    pub fn moves_from(&self, p: PathEntry) -> impl Iterator<Item = (PathEntry, usize)> + '_ {
        self.table_d(p).into_iter().flat_map(move |d| self.table_from(p, d, false).chain(self.cut_from(p, d, false))).map(|(q, k, _)| (q, k))
    }

    /// Like `moves_from`, with whether the move takes a branch side (another move from `p`'s arriving end at that
    /// node has a smaller `|pos|` change in the compiled node table; cut moves are never bent).
    pub fn moves_from_bent(&self, p: PathEntry) -> impl Iterator<Item = (PathEntry, usize, bool)> + '_ {
        self.table_d(p).into_iter().flat_map(move |d| {
            self.table_from_bent(p, d, false, true)
                .map(|(q, k, _, bent)| (q, k, bent))
                .chain(self.cut_from(p, d, false).into_iter().map(|(q, k, _)| (q, k, false)))
        })
    }

    /// T-3972: the tracks a train on track `t` of piece `e`, running a to b (`dir` 0) or back, runs on to at the node
    /// ahead (`ahead`) or comes from at the node behind (the node's moves), each with its piece and the way it runs there.
    fn track_moves(&self, e: u32, t: TrackId, dir: u32, ahead: bool) -> Vec<(TrackId, u32, u32)> {
        let which = if ahead { 1 - dir } else { dir };
        let n = self.end_node(e, which);
        let p = &self.node_ports[n as usize];
        let Some(k) = (0..p.n as usize).find(|&k| p.end[k] == e << 1 | which) else { return vec![] };
        let nt = self.node_compiled(n);
        let Some(i) = nt.ends.iter().position(|x| x.track == t && x.port.0 as usize == k) else { return vec![] };
        nt.moves
            .iter()
            .filter_map(|&(a, b)| {
                let j = if ahead { (a as usize == i).then_some(b) } else { (b as usize == i).then_some(a) }? as usize;
                let x = &nt.ends[j];
                let (c, _) = self.port_end(n, x.port);
                // leaving through its end a a train runs a to b; arriving at its end b it ran a to b
                Some((x.track, c >> 1, if ahead { c & 1 } else { 1 - (c & 1) }))
            })
            .collect()
    }

    /// T-3972 (T-4758 "Passing tracks as real track"): a train on path entry `x` can be passed where it stops at the end
    /// of `x`: another constructed track of its piece runs its way, parting from its own track at a node behind and
    /// meeting it again at a node ahead (carried through plain joints, at most `PASS_REACH` nodes each way), so a train
    /// that does not stop takes that track past one that does (her 11-21: "non-stopping trains can just avoid stopped
    /// trains if they have the option"). Passing tracks and a quad fed by doubles at both ends pass; two tracks side by side
    /// with no turnout between them do not.
    pub fn passes_beside(&self, x: crate::track::derived::DEntry) -> bool {
        let (e, t0, dir) = (self.d_piece(x.edge()), self.d_track(x.edge()), x.dir());
        self.passes_beside_track(e, t0, dir, false)
    }

    /// Whether track `t0` on piece `e` running `dir` (0 = a->b, 1 = b->a) has another track of `e` running the same way
    /// that parts behind and meets ahead within `PASS_REACH` nodes; `include_planned` counts tracks still in the
    /// blueprint on a constructed piece.
    pub fn passes_beside_track(&self, e: u32, t0: TrackId, dir: u32, include_planned: bool) -> bool {
        let want = if dir == 0 { WAY_AB } else { WAY_BA };
        self.edge_ok(e) && self.passing_track_laid(t0, include_planned) && self.piece_tracks(e).any(|t1| {
            t1 != t0 && self.track(t1).way & want != 0 && self.passing_track_laid(t1, include_planned)
                && self.side_meet(e, t0, t1, dir, false, include_planned)
                && self.side_meet(e, t0, t1, dir, true, include_planned)
        })
    }

    fn passing_track_laid(&self, t: TrackId, include_planned: bool) -> bool {
        let tr = self.track(t);
        tr.piece != u32::MAX && (include_planned || !(self.edge_built[tr.piece as usize] && self.edge_recs[tr.piece as usize].recs().iter().any(|r| r.key == tr.key && r.planned)))
    }

    fn side_meet(&self, e: u32, t0: TrackId, t1: TrackId, dir: u32, ahead: bool, include_planned: bool) -> bool {
        let laid = |t| self.passing_track_laid(t, include_planned);
        let (mut a, mut b) = ((t0, e, dir), (t1, e, dir));
        for _ in 0..PASS_REACH {
            let na: Vec<_> = self.track_moves(a.1, a.0, a.2, ahead).into_iter().filter(|x| laid(x.0)).collect();
            let nb: Vec<_> = self.track_moves(b.1, b.0, b.2, ahead).into_iter().filter(|x| laid(x.0)).collect();
            if na.iter().any(|x| nb.iter().any(|y| y.0 == x.0)) {
                return true;
            }
            // T-4858: carry both parallel tracks onto the next shared piece even if a branch or crossover also meets the node
            let next = na.iter().find_map(|x| nb.iter().find(|y| x.1 == y.1 && x.2 == y.2 && x.0 != y.0).map(|y| (*x, *y)));
            match next {
                Some((x, y)) => (a, b) = (x, y),
                None => return false,
            }
        }
        false
    }

    /// The tracks laid on piece `e`, and how many lie side by side past its end `end`: rails starting on one another (a
    /// branch) are one, and crossovers none.
    // Equal-width pieces across a plain joint can be parts of the same platform stretch.
    fn fed_by(&self, mut e: u32, mut end: u32, include_planned: bool) -> Option<(usize, usize)> {
        let laid = |piece| self.piece_tracks(piece).filter(|&t| self.passing_track_laid(t, include_planned));
        let (first, own) = (e, laid(e).count());
        let mut steps = 0;
        while steps < PASS_REACH {
            let n = self.end_node(e, end);
            let p = self.line_ports(n);
            let mine = p.find(e, end)?;
            let across: Vec<u32> = (0..p.n as usize).filter(|&j| p.side[j] != p.side[mine]).map(|j| p.end[j]).collect();
            let &next = across.first()?;
            if p.n != 2 || laid(next >> 1).count() != own {
                let mut at: Vec<f64> = self.node_ends(n).iter()
                    .filter(|x| across.contains(&(x.edge << 1 | x.w as u32)))
                    .filter(|x| laid(x.edge).any(|t| self.track(t).key == self.edge_recs[x.edge as usize].recs()[x.slot].key))
                    .map(|x| self.end_pos_m(n, x).node_left_m())
                    .collect();
                at.sort_by(f64::total_cmp);
                at.dedup_by(|b, a| *b - *a <= super::ends::LEAD_M);
                return Some((own, at.len()));
            }
            // Two crossovers inside the passing tracks must not use up the reach to where they join.
            steps += usize::from(p.n == self.port_count(n));
            (e, end) = (next >> 1, 1 - (next & 1));
            if e == first {
                break;
            }
        }
        Some((own, own))
    }

    /// Passing tracks require at least one continuing side and fewer tracks feeding the station
    /// on every continuing side, regardless of direction. 0 = none, 1 = planned, 2 = built.
    pub fn station_passing_state(&self, n: u32) -> u8 {
        if self.station_data(n).is_none_or(|d| d.one != 0) {
            return 0;
        }
        let ends = match self.anchor_of(n) {
            Some((e, _)) => [(e, 0), (e, 1)],
            None => {
                let p = &self.node_ports[n as usize];
                if self.port_count(n) != 2 || p.side[0] == p.side[1] {
                    return 0;
                }
                [p.end[0], p.end[1]].map(|c| (c >> 1, 1 - (c & 1)))
            }
        };
        if !ends.iter().all(|&(e, _)| self.edge_ok(e)) {
            return 0;
        }
        let has = |include_planned| {
            let mut feeds = ends.iter().filter_map(|&(e, end)| self.fed_by(e, end, include_planned)).peekable();
            feeds.peek().is_some() && feeds.all(|(own, feed)| feed < own)
        };
        if ends.iter().all(|&(e, _)| self.edge_built[e as usize]) && has(false) {
            2
        } else if has(true) {
            1
        } else {
            0
        }
    }

    /// The track a train standing on `t` at a station turns back onto: a ring's other one, else its own.
    pub(crate) fn turn_track(&self, t: TrackId) -> TrackId {
        let r = self.track(t);
        r.partner.filter(|_| self.edge_kind[r.piece as usize].spec().ring).unwrap_or(t)
    }

    /// The entries a train arriving on path entry `p` may turn back onto at its node (the node's turn moves).
    pub fn turns_from(&self, p: PathEntry) -> impl Iterator<Item = (PathEntry, usize)> + '_ {
        self.table_d(p).into_iter().flat_map(move |d| self.table_from(p, d, true).chain(self.cut_from(p, d, true))).map(|(q, k, _)| (q, k))
    }

    /// `moves_from` (`turns`: `turns_from`) for entry `p` on derived edge `d` arriving at a piece's end: the node's
    /// compiled moves, with each entry's derived edge and the index of the piece end it leaves by (nothing at a cut:
    /// `cut_from`).
    pub(super) fn table_from(&self, p: PathEntry, d: u32, turns: bool) -> impl Iterator<Item = (PathEntry, usize, u32)> + '_ {
        self.table_from_bent(p, d, turns, false).map(|(q, k, d, _)| (q, k, d))
    }

    fn table_from_bent(&self, p: PathEntry, d: u32, turns: bool, mark_bent: bool) -> impl Iterator<Item = (PathEntry, usize, u32, bool)> + '_ {
        let t = self.d_track(d);
        let (node, port) = self.arrive_at(p);
        let nt = self.node_compiled(node);
        let from = port.and_then(|port| nt.ends.iter().position(|x| x.track == t && x.port.0 as usize == port));
        let table = if turns { &nt.turns } else { &nt.moves };
        let straight = (mark_bent && !turns).then_some(from).flatten().and_then(|a| {
            let x = nt.ends[a].pos;
            table.iter().filter(|m| m.0 as usize == a)
                .map(|&(_, b)| (x - nt.ends[b as usize].pos).abs())
                .min_by(f32::total_cmp)
                .map(|min| (x, min))
        });
        table.iter().filter(move |m| Some(m.0 as usize) == from).flat_map(move |&(_, b)| {
            let y = &nt.ends[b as usize];
            let bent = straight.is_some_and(|(x, min)| (x - y.pos).abs() > min);
            self.windows_ahead(self.end_entry(node, y, true)).filter_map(move |q| {
                Some((q, y.port.0 as usize, self.d_of(y.track, part_field(q))?, bent))
            })
        })
    }

    /// T-4037: `table_from` for entry `p` arriving at a cut inside its piece (an anchor): the move is the next part on
    /// the same track, and a turn is on its `turn_track` where that runs the other way.
    /// No compiled table holds them, so crossing tests and
    /// badges never see them; the piece end index is `usize::MAX`. Nothing where `p` does not end at a cut.
    pub(super) fn cut_from(&self, p: PathEntry, d: u32, turns: bool) -> Vec<(PathEntry, usize, u32)> {
        let mut out = vec![];
        if !self.at_cut(p) || self.track_of(p).is_none() {
            return out;
        }
        let (k, dir, t) = (path_part(p), path_dir(p), self.d_track(d));
        let u = if turns { self.turn_track(t) } else { t };
        let q = if turns {
            with_part(self.track_entry(u, 1 - dir), k)
        } else {
            with_part(p, if dir == 0 { k + 1 } else { k - 1 })
        };
        if !turns || self.track_of(q) == Some(u) {
            out.extend(self.windows_ahead(q).filter_map(|r| Some((r, usize::MAX, self.d_of(u, part_field(r))?))));
        }
        out
    }

    /// The entries a train may arrive on to turn back into path entry `p` where it starts (the inverse of
    /// `turns_from`): at a cut, the same part on its `turn_track` running the other way; at a node,
    /// its ends' arrivals whose turn moves reach `p`.
    pub fn turns_into(&self, p: PathEntry) -> Vec<PathEntry> {
        if self.from_cut(p) {
            if let Some(u) = self.track_of(p).map(|t| self.turn_track(t)) {
                let q = with_part(self.track_entry(u, 1 - path_dir(p)), path_part(p));
                if self.track_of(q) == Some(u) {
                    return self.windows_into(q).collect();
                }
            }
            return vec![];
        }
        let arrivals = |e: u32, k: u32, dir: u32| {
            self.piece_tracks(e).map(move |u| (u, with_part(self.track_entry(u, dir), k))).filter(|&(u, q)| self.track_of(q) == Some(u)).map(|x| x.1)
        };
        let n = self.path_nodes(p).0;
        let mut out = vec![];
        for &c in self.node_ports[n as usize].ends() {
            let (e, which) = (c >> 1, c & 1);
            out.extend(arrivals(e, self.enter_part(e, which), 1 - which).flat_map(|q| self.windows_into(q)).filter(|&q| self.turns_from(q).any(|x| x.0 == p)));
        }
        out
    }

    /// Whether a train may run on from path entry `p` into `q` through their node without turning
    /// back.
    pub fn move_ok(&self, p: PathEntry, q: PathEntry) -> bool {
        self.moves_from(p).any(|(x, _)| x == q)
    }

    /// Whether a train may turn back from path entry `p` into `q` at their node: a turn move the node's table holds.
    pub fn turn_ok(&self, p: PathEntry, q: PathEntry) -> bool {
        self.turns_from(p).any(|(x, _)| x == q)
    }

    /// T-5543 / T-5348: the entries a train arriving on `p` may run in on to reverse partway past their switch
    /// (two-way or one-way track; `shunt.rs` says how far in).
    pub fn shunts_from(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        let ok = !self.at_cut(p) && self.track_of(p).is_some() && {
            let n = self.path_nodes(p).1;
            self.platform_len(n) == 0 && !self.turn_end(n)
        };
        ok.then(|| self.moves_from(p).map(|x| x.0).chain(self.shunt_in(p)))
            .into_iter()
            .flatten()
            .filter(move |&h| self.shunt_ok(p, h))
    }

    /// Whether a train arriving on `p` (already checked not at a cut, station, track end, or wrong-way leg) may shunt
    /// in on `h`: built non-busway track open to `p`'s mode, reversible (`shunt_back`), with a way out other than `p`.
    fn shunt_ok(&self, p: PathEntry, h: PathEntry) -> bool {
        let eh = path_edge(h);
        // A shunt passing another planned branch uses the window to the part end.
        if path_span(h)[1 - path_dir(h) as usize] != 0 || !self.shunt_track(path_edge(p), eh) {
            return false;
        }
        let Some(back) = self.shunt_back(h) else { return false };
        let p_back = (self.entry_track(p), 1 - path_dir(p));
        self.moves_from(back).map(|x| x.0).chain(self.shunt_out(back)).any(|b| (self.entry_track(b), path_dir(b)) != p_back)
    }

    /// Whether the reversal of a run over `stops` along `path` between `path[k - 1]` and `path[k]` needs no stop: at a
    /// track end, by a stub move, or a shunt past a switch. A stub move alone cannot lend a short reversal a turn.
    pub fn free_turn(&self, e: f64, stops: &[u32], path: &[PathEntry], k: usize) -> bool {
        use super::shunt::Reversal;
        self.turn_end(self.path_nodes(path[k]).0) || match self.reversal(e, stops, path, k) {
            Reversal::Shunt { .. } => true,
            Reversal::ShortShunt => false,
            Reversal::Other => self.stub_move_ok(path[k - 1], path[k]),
        }
    }

    /// Whether any track of node `n` runs through it from its piece end `i` to its piece end `j`.
    pub fn port_moves(&self, n: u32, i: usize, j: usize) -> bool {
        let nt = self.node_compiled(n);
        nt.moves.iter().any(|&(a, b)| nt.ends[a as usize].port.0 as usize == i && nt.ends[b as usize].port.0 as usize == j)
    }

    /// The ends of the move from path entry `p` into `q` at node `n`; None where either has no track there.
    pub fn path_move(&self, n: u32, p: PathEntry, q: PathEntry) -> Option<MoveEnds> {
        Some(self.move_ends(n, (self.end_index(n, p, true)?, self.end_index(n, q, false)?)))
    }

    /// The move between ends `a` and `b` of node `n`, whichever way it runs.
    pub(crate) fn move_ends(&self, n: u32, (a, b): (usize, usize)) -> MoveEnds {
        let on_0 = self.compiled_port_side(n, self.node_compiled(n).ends[a].port) == 0;
        if on_0 { (a as u16, b as u16) } else { (b as u16, a as u16) }
    }

    /// Whether two moves through node `n` cross: their drawn tracks swap sides (R84).
    pub fn moves_cross(&self, n: u32, x: MoveEnds, y: MoveEnds) -> bool {
        let nt = self.node_compiled(n);
        nt.beside(x.0 as usize, y.0 as usize) * nt.beside(x.1 as usize, y.1 as usize) < 0
    }

    /// Through trains stay on one part, but the virtual ends still meet for shunts, drawing and badges.
    fn bp_through(&self, n: u32) -> impl Iterator<Item = (usize, usize)> + '_ {
        let nt = self.node_compiled(n);
        let real = &self.node_ports[n as usize];
        self.dedges.bp_hosts.get(&n).into_iter().flat_map(move |_| {
            nt.ends.iter().enumerate().filter(|(_, x)| x.arrive && x.port.real(real).is_none()).filter_map(|(i, x)| {
                nt.ends.iter().position(|y| y.track == x.track && y.port != x.port && y.leave).map(|j| (i, j))
            })
        })
    }

    pub(super) fn bp_through_from(&self, p: PathEntry) -> impl Iterator<Item = PathEntry> + '_ {
        (path_span(p)[1 - path_dir(p) as usize] != 0).then(|| self.path_nodes(p).1).into_iter().flat_map(move |n| {
            let from = self.end_index(n, p, true);
            self.bp_through(n).filter(move |&(a, _)| Some(a) == from).flat_map(move |(_, b)| {
                self.windows_ahead(self.end_entry(n, &self.node_compiled(n).ends[b], true))
            })
        })
    }

    pub(crate) fn junction_moves(&self, n: u32) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.node_compiled(n).moves.iter().map(|&(a, b)| (a as usize, b as usize)).chain(self.bp_through(n))
    }

    /// The ends of node `n` on the other side from end `i`: those its tracks connect to, whichever way they run.
    pub fn port_links(&self, n: u32, i: usize) -> impl Iterator<Item = usize> + '_ {
        let p = &self.node_ports[n as usize];
        let side = p.side[i];
        (0..self.port_count(n) as usize).filter(move |&j| p.side[j] != side)
    }

    /// Every port of node `n` lies on one side (true for 0 or 1 port: a bare or loose end).
    pub fn one_sided(&self, n: u32) -> bool {
        let p = &self.node_ports[n as usize];
        (1..self.port_count(n) as usize).all(|k| p.side[k] == p.side[0])
    }

    /// The entries over the joins (`connector`) at the end of path entry `p`, or past the cut there, whichever way
    /// `p`'s track and theirs run.
    pub(super) fn joined_ahead(&self, p: PathEntry) -> Vec<PathEntry> {
        if self.at_cut(p) {
            let k = path_part(p);
            return self.windows_ahead(with_part(p, if path_dir(p) == 0 { k + 1 } else { k - 1 })).collect();
        }
        let (n, port) = self.arrive_at(p);
        let nt = self.node_compiled(n);
        let Some(a) = nt.ends.iter().position(|x| port == Some(x.port.0 as usize) && self.track(x.track).key == path_key(p)) else {
            return vec![];
        };
        let ports = self.ports_at(n);
        let at: Vec<EndAt> = nt.ends.iter().map(|x| self.end_at(n, x)).collect();
        let connect = self.connector(n, &ports, &at, true);
        nt.ends.iter().enumerate().filter(|&(b, _)| connect(a, b)).flat_map(|(_, y)| self.windows_ahead(self.end_entry(n, y, true))).collect()
    }

    /// Path entry arriving at (`leave_dir = false`) or leaving (`leave_dir = true`) node `n` on compiled end `y`.
    pub(crate) fn end_entry(&self, n: u32, y: &TrackEnd, leave_dir: bool) -> PathEntry {
        let (ce, host) = self.port_end(n, y.port);
        self.port_entry(ce, self.track(y.track).key, leave_dir, host)
    }

    pub(super) fn leaving_port(&self, n: u32, ce: u32, key: u8) -> PathEntry {
        let host = self.blueprint_host(n).filter(|h| h.0 == ce >> 1).map(|(_, ix, b)| (ix, b));
        self.port_entry(ce, key, true, host)
    }

    fn port_entry(&self, ce: u32, key: u8, leave_dir: bool, host: Option<(u32, &super::tracks::BlueprintNode)>) -> PathEntry {
        let (ye, yw) = (ce >> 1, ce & 1);
        let p = entry(ye, key, if leave_dir { yw } else { 1 - yw });
        match host {
            None => with_part(p, self.enter_part(ye, yw)),
            Some((ix, b)) => {
                let mut span = [0; 2];
                span[yw as usize] = ix;
                with_span(with_part(p, self.blueprint_part(ye, b.chainage())), span)
            }
        }
    }

    /// Compiled end indices at node `n` that end `k` exchanges trains with — by node move, stub turn, or shunt
    /// wrong-way leg (either way; turns on the same end stay out). Shared by `leads_at` (`ends::reached`) and R58
    /// (`unusable_ends`).
    pub(crate) fn end_moves(&self, n: u32, k: usize) -> impl Iterator<Item = usize> + '_ {
        let nt = self.node_compiled(n);
        let (x_in, x_out) = (self.end_entry(n, &nt.ends[k], false), self.end_entry(n, &nt.ends[k], true));
        let wrong_ok = move |a: PathEntry, b: PathEntry| {
            self.stub_move_ok(a, b) || self.stub_shunt_in_ok(a, b) || self.stub_shunt_out_ok(a, b)
        };
        (0..nt.ends.len()).filter(move |&y| {
            y != k
                && (nt.ends[y].track == nt.ends[k].track
                    || nt.moves.iter().any(|&(a, b)| (a as usize == k && b as usize == y) || (a as usize == y && b as usize == k))
                    || wrong_ok(x_in, self.end_entry(n, &nt.ends[y], true))
                    || wrong_ok(self.end_entry(n, &nt.ends[y], false), x_out))
        })
    }

    /// Whether a train turns round at node `n` on its compiled end `k`: on the node's own turns, or back against the track's
    /// way (a stub turn's reversal).
    fn turns_on_end(&self, n: u32, k: usize) -> bool {
        let nt = self.node_compiled(n);
        nt.turns.iter().any(|&(a, b)| a as usize == k || b as usize == k)
            || self.stub_move_ok(self.end_entry(n, &nt.ends[k], false), self.end_entry(n, &nt.ends[k], true))
    }

    /// R58: each compiled end at node `n` that is joined across it (`connector`) and that no train can use: none goes between it
    /// and another end (`end_moves`), nor, at a station, turns round on it (`turns_on_end`). With `UNUSABLE_IN` where its track
    /// carries trains in, `UNUSABLE_OUT` where it carries them out (both on an unused two-way end). None at a one-sided node.
    pub(crate) fn unusable_ends(&self, n: u32) -> Vec<(usize, u8)> {
        if self.one_sided(n) {
            return vec![];
        }
        let nt = self.node_compiled(n);
        let p = self.ports_at(n);
        let at: Vec<EndAt> = nt.ends.iter().map(|x| self.end_at(n, x)).collect();
        let connect = self.connector(n, &p, &at, true);
        let station = self.platform_len(n) > 0;
        nt.ends.iter().enumerate()
            .filter(|&(k, _)| (0..nt.ends.len()).any(|b| connect(k, b)) && self.end_moves(n, k).next().is_none() && !(station && self.turns_on_end(n, k)))
            .map(|(k, x)| (k, if x.arrive { UNUSABLE_IN } else { 0 } | if x.leave { UNUSABLE_OUT } else { 0 }))
            .collect()
    }

    /// R58: what `node_info` says of node `n`: the ways of all its `unusable_ends`.
    pub fn node_unusable(&self, n: u32) -> u8 {
        self.unusable_ends(n).iter().fold(0, |out, x| out | x.1)
    }

    /// Where a station's R58 mark stands: on the first unusable track carrying trains in, else on the first, at its platform's end.
    pub(crate) fn unusable_at(&self, n: u32) -> Option<[f64; 2]> {
        let ends = self.unusable_ends(n);
        let &(k, _) = ends.iter().find(|x| x.1 & UNUSABLE_IN != 0).or(ends.first())?;
        let x = &self.node_compiled(n).ends[k];
        let (ce, host) = self.port_end(n, x.port);
        let (len, reach) = (self.edge_len[ce as usize >> 1], self.platform_reach(n));
        let from = host.map_or(if ce & 1 == 0 { 0.0 } else { len }, |(_, b)| b.chainage());
        let s = if ce & 1 == 0 { from + reach } else { from - reach }.clamp(0.0, len);
        let (x, y, _) = self.track_pos_at(ce >> 1, self.track(x.track).key, s);
        Some([x, y])
    }
}

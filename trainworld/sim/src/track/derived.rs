//! The derived edges runs read (T-4030 stage b, notes/T-4032.md; design 05-sim.md section 1): one track between
//! derived nodes, a window of its piece's chainage. `Run::segs`, the capacity keys, stretches and the run-side
//! geometry are in these terms (`DEntry`), so a track cut inside its piece (01-model's derived stop node, stage e) runs
//! as the same piece split at a node would.
//!
//! **Identity.** A track's first part keeps the track's `TrackId` as its id, so while nothing is cut (every save and
//! game today) the derived edges are the tracks, their ids today's capacity keys, and every reader takes the whole
//! piece exactly as before. Extra parts take ids from `EXTRA_BASE` up (a free list), above every track id, so a track
//! block handed out later never meets one; `d_slot` packs both ranges into one index for per-key tables.
//!
//! Anchors make the cuts (T-4035, `recut`): a station off the track, its node with no ports (as ferry ports and BRT
//! stations are) at its platforms' middle, cuts every track of its piece there, so a run passes it in `Run::nodes` and
//! stops there on a track with a platform. No junction stands at a cut (`d_inner_to`): a train runs straight on into
//! the next part of its track, or at a stop there turns back onto the same part the other way (`Network::table_from`).
//!
//! **Paths in parts** (T-4037): a line path's entry names a part of its track (`net::path_part`), so each entry is one
//! derived entry (`d_entry`, `d_path_entry` back) and every station a path passes, an anchor too, is a node of it.

use super::compile::{TrackId, WAY_AB, WAY_BA};
use super::net::{path_dir, path_edge, path_part, with_part, Network, PathEntry};
use super::service::Run;

/// The first id of extra parts (a track cut inside its piece).
pub const EXTRA_BASE: u32 = 1 << 29;

/// A run's path entry on a derived edge: the edge and the direction along its piece (0 a to b), as a newtype so no
/// piece-entry arithmetic (`>> 1`, `^ 1`) can reach it. `Network::d_pentry` maps it back to its piece's entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct DEntry(u32);

impl DEntry {
    fn new(edge: u32, dir: u32) -> DEntry {
        DEntry(edge << 1 | dir)
    }
    /// The derived edge's id: a section's capacity key.
    pub fn edge(self) -> u32 {
        self.0 >> 1
    }
    /// The direction along its piece: 0 a to b.
    pub fn dir(self) -> u32 {
        self.0 & 1
    }
    /// The packed value, for hashes and fingerprints only (no arithmetic on it).
    pub fn raw(self) -> u32 {
        self.0
    }
    /// An entry on derived edge `edge` (a test's, with no network to name one).
    #[cfg(test)]
    pub(crate) fn of(edge: u32, dir: u32) -> DEntry {
        DEntry::new(edge, dir)
    }
}

/// One part of a cut track: its window of the piece's chainage, the nodes at its two ends (`u32::MAX`: the piece's
/// own end), the part after it along the piece, its place along the piece (the part a path entry names,
/// `net::path_part`) and its running time, s (its share of the piece's `edge_time`, `piece_time`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Part {
    track: TrackId,
    piece: u32,
    s0: f64,
    s1: f64,
    a: u32,
    b: u32,
    next: u32,
    index: u32,
    time: f64,
}

/// The derived edges apart from the tracks (`Network::dedges`): only cut tracks hold anything.
#[derive(Clone, Debug, Default)]
pub struct DerivedEdges {
    /// Per track id: its first part where it is cut, else None (the whole track).
    first: Vec<Option<Part>>,
    /// Per track id: where it is cut, its parts' ids in chainage order (a path entry's part to its derived edge).
    chains: Vec<Vec<u32>>,
    /// Extra parts by id - `EXTRA_BASE`; a dead one has `piece` `u32::MAX`.
    extra: Vec<Part>,
    /// T-4116: per track of a piece ever cut, (piece, key, its extra ids in chainage order), sorted: a track's parts take
    /// the same ids each time it is cut alike (an edit and its inverse with no services worked out between, which can
    /// give its tracks other ids and back), so the running lines' runs still name the same parts.
    owned: Vec<(u32, u8, Vec<u32>)>,
    /// Where pieces are cut: (piece, chainage, the cut's node), sorted.
    cuts: Vec<(u32, f64, u32)>,
}

impl Network {
    #[inline]
    fn part(&self, d: u32) -> Option<&Part> {
        if d >= EXTRA_BASE {
            self.dedges.extra.get((d - EXTRA_BASE) as usize)
        } else {
            self.dedges.first.get(d as usize).and_then(|p| p.as_ref())
        }
    }

    /// Piece `e`'s derived edges again, after the compile laid its tracks (`derive`).
    pub(super) fn derive_parts(&mut self, e: u32) {
        if self.dedges.cuts.is_empty() && self.dedges.extra.is_empty() {
            return;
        }
        let dd = &mut self.dedges;
        for (p, c) in dd.first.iter_mut().zip(dd.chains.iter_mut()).filter(|(p, _)| p.is_some_and(|x| x.piece == e)) {
            *p = None;
            c.clear();
        }
        for p in dd.extra.iter_mut().filter(|p| p.piece == e) {
            p.piece = u32::MAX;
        }
        let cuts: Vec<(f64, u32)> = dd.cuts.iter().filter(|c| c.0 == e).map(|c| (c.1, c.2)).collect();
        let tracks: Vec<(TrackId, u8)> = if cuts.is_empty() || !self.edge_ok(e) { vec![] } else { self.piece_tracks(e).map(|t| (t, self.track(t).key)).collect() };
        // every track of the piece is cut alike, so each part's time is the same on each
        let len = self.edge_len[e as usize];
        let times: Vec<f64> = (0..=cuts.len()).map(|k| self.piece_time(e, if k == 0 { 0.0 } else { cuts[k - 1].0 }, cuts.get(k).map_or(len, |c| c.0))).collect();
        let dd = &mut self.dedges;
        for &(t, key) in &tracks {
            if dd.first.len() <= t.0 as usize {
                dd.first.resize(t.0 as usize + 1, None);
                dd.chains.resize(t.0 as usize + 1, vec![]);
            }
            // parts in chainage order: the track's own id first, then the extra ids its piece and key own, then new ones
            let o = match dd.owned.binary_search_by(|x| (x.0, x.1).cmp(&(e, key))) {
                Ok(o) => o,
                Err(o) => {
                    dd.owned.insert(o, (e, key, vec![]));
                    o
                }
            };
            while dd.owned[o].2.len() < cuts.len() {
                dd.extra.push(Part { track: t, piece: u32::MAX, s0: 0.0, s1: 0.0, a: 0, b: 0, next: u32::MAX, index: 0, time: 0.0 });
                let id = EXTRA_BASE + dd.extra.len() as u32 - 1;
                dd.owned[o].2.push(id);
            }
            let ids: Vec<u32> = std::iter::once(t.0).chain(dd.owned[o].2[..cuts.len()].iter().copied()).collect();
            for (k, &id) in ids.iter().enumerate() {
                let part = Part {
                    track: t,
                    piece: e,
                    s0: if k == 0 { 0.0 } else { cuts[k - 1].0 },
                    s1: cuts.get(k).map_or(f64::INFINITY, |c| c.0),
                    a: if k == 0 { u32::MAX } else { cuts[k - 1].1 },
                    b: cuts.get(k).map_or(u32::MAX, |c| c.1),
                    next: ids.get(k + 1).copied().unwrap_or(u32::MAX),
                    index: k as u32,
                    time: times[k],
                };
                if id >= EXTRA_BASE {
                    dd.extra[(id - EXTRA_BASE) as usize] = part;
                } else {
                    dd.first[id as usize] = Some(part);
                }
            }
            dd.chains[t.0 as usize] = ids;
        }
    }

    /// T-4035: stations `ss`' cuts made again from their records (an anchor cuts every track of its piece at its
    /// platforms' middle, `anchor_of`); the pieces whose cuts that changes, for `derive_parts`. `ss` sorted.
    pub(super) fn recut(&mut self, ss: &[u32]) -> Vec<u32> {
        let add: Vec<(u32, f64, u32)> = ss.iter().filter_map(|&s| self.anchor_of(s).map(|(e, mid)| (e, mid, s))).collect();
        if add.is_empty() && self.dedges.cuts.is_empty() {
            return vec![];
        }
        let mut pieces: Vec<u32> = add.iter().map(|c| c.0).collect();
        let cuts = &mut self.dedges.cuts;
        cuts.retain(|c| {
            let gone = ss.binary_search(&c.2).is_ok();
            if gone {
                pieces.push(c.0);
            }
            !gone
        });
        cuts.extend(add);
        cuts.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        pieces.sort_unstable();
        pieces.dedup();
        pieces
    }

    /// No anchor cuts any piece.
    pub fn dedges_empty(&self) -> bool {
        self.dedges.cuts.is_empty()
    }

    /// The cuts of piece `e` (`recut`), in chainage order: (piece, chainage, node).
    #[inline]
    pub(crate) fn cuts_of(&self, e: u32) -> &[(u32, f64, u32)] {
        let c = &self.dedges.cuts;
        let i = c.partition_point(|x| x.0 < e);
        let j = i + c[i..].partition_point(|x| x.0 == e);
        &c[i..j]
    }

    /// The anchors cutting piece `e` (`recut`), in chainage order.
    pub fn stops_cut_on(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        self.cuts_of(e).iter().map(|c| c.2)
    }

    /// T-4037: the nodes at the ends of part `k` of piece `e`, a to b: the cuts it lies between, or the piece's own
    /// end nodes (every part 0 where nothing cuts the piece).
    #[inline]
    pub fn part_nodes(&self, e: u32, k: u32) -> (u32, u32) {
        let (a, b) = (self.edge_a[e as usize], self.edge_b[e as usize]);
        if self.dedges.cuts.is_empty() {
            return (a, b);
        }
        let c = self.cuts_of(e);
        let k = k as usize;
        (if k == 0 { a } else { c.get(k - 1).map_or(a, |x| x.2) }, c.get(k).map_or(b, |x| x.2))
    }

    /// The part of piece `e` an entry running `dir` from the piece's own end starts on: the first, or running b to a
    /// the last.
    #[inline]
    pub fn enter_part(&self, e: u32, dir: u32) -> u32 {
        if dir == 0 || self.dedges.cuts.is_empty() { 0 } else { self.cuts_of(e).len() as u32 }
    }

    /// Path entry `p` ends at a cut inside its piece, not at the piece's end: no junction stands there, only an
    /// anchor's platforms; a train runs straight on into the next part, or turns back at a stop there.
    #[inline]
    pub fn at_cut(&self, p: PathEntry) -> bool {
        if self.dedges.cuts.is_empty() {
            return false;
        }
        let k = path_part(p);
        if path_dir(p) == 0 { (k as usize) < self.cuts_of(path_edge(p)).len() } else { k > 0 }
    }

    /// Path entry `p` starts at a cut inside its piece.
    #[inline]
    pub fn from_cut(&self, p: PathEntry) -> bool {
        if self.dedges.cuts.is_empty() {
            return false;
        }
        let k = path_part(p);
        if path_dir(p) == 0 { k > 0 } else { (k as usize) < self.cuts_of(path_edge(p)).len() }
    }

    /// The cut anchor `n` makes: its piece and its place among the piece's cuts (part `k` arrives at it a to b, part
    /// `k + 1` b to a).
    pub fn cut_at(&self, n: u32) -> Option<(u32, u32)> {
        let (e, _) = self.anchor_of(n)?;
        self.cuts_of(e).iter().position(|c| c.2 == n).map(|k| (e, k as u32))
    }

    /// T-4037: `path` with an entry over piece `e` named in parts after a new cut, the `k`-th along it, is made
    /// there: the part it cuts becomes its two parts in running order, the later parts move up by one. How a station
    /// placed on a piece rewrites the paths over it.
    pub fn cut_path(&self, path: &[PathEntry], e: u32, k: u32) -> Vec<PathEntry> {
        let mut out = Vec::with_capacity(path.len() + 1);
        for &p in path {
            let j = path_part(p);
            if path_edge(p) != e || j < k {
                out.push(p);
            } else if j > k {
                out.push(with_part(p, j + 1));
            } else if path_dir(p) == 0 {
                out.extend([p, with_part(p, k + 1)]);
            } else {
                out.extend([with_part(p, k + 1), p]);
            }
        }
        out
    }

    /// T-4037: `cut_path` undone: `path` with the `k`-th cut along piece `e` gone (its anchor removed): the two parts
    /// either side of it are one again, the later parts move down by one. A path that turned back at the cut keeps
    /// the turn, inside a part now, which the line check refuses.
    pub fn uncut_path(&self, path: &[PathEntry], e: u32, k: u32) -> Vec<PathEntry> {
        let mut out: Vec<PathEntry> = Vec::with_capacity(path.len());
        for &p in path {
            let j = path_part(p);
            if path_edge(p) != e || j <= k {
                if !(path_edge(p) == e && j == k && out.last() == Some(&p)) {
                    out.push(p);
                }
                continue;
            }
            let q = with_part(p, j - 1);
            if !(j == k + 1 && out.last() == Some(&q)) {
                out.push(q);
            }
        }
        out
    }

    // ---- derived edges

    /// The track derived edge `d` is part of.
    #[inline]
    pub fn d_track(&self, d: u32) -> TrackId {
        self.part(d).map_or(TrackId(d), |p| p.track)
    }

    /// Derived edge `d` is still a live track's (or a live part of one). A run built before an edit took its track away
    /// holds dead ones until it is built again (an answered edit's owed services, T-4272): they map to no entry.
    pub fn d_live(&self, d: u32) -> bool {
        (d < EXTRA_BASE || self.part(d).is_some_and(|p| p.piece != u32::MAX)) && self.track(self.d_track(d)).piece != u32::MAX
    }

    /// The piece derived edge `d` lies on.
    pub fn d_piece(&self, d: u32) -> u32 {
        self.track(self.d_track(d)).piece
    }

    /// Derived edge `d`'s track runs one way: trains on it hold it in that direction only.
    pub fn d_directed(&self, d: u32) -> bool {
        self.track(self.d_track(d)).way != WAY_AB | WAY_BA
    }

    /// An index for derived edge `d` in tables of `d_slots` (extra parts after the track ids).
    #[inline]
    pub fn d_slot(&self, d: u32) -> usize {
        if d >= EXTRA_BASE { self.track_id_count() + (d - EXTRA_BASE) as usize } else { d as usize }
    }

    pub fn d_slots(&self) -> usize {
        self.track_id_count() + self.dedges.extra.len()
    }

    /// The derived edges of piece `e`, each track's parts in turn: what an edit of the piece makes go.
    pub fn d_of_piece(&self, e: u32) -> impl Iterator<Item = u32> + '_ {
        self.piece_tracks(e).flat_map(move |t| std::iter::successors(Some(t.0), move |&d| self.part(d).map(|p| p.next).filter(|&n| n != u32::MAX)))
    }

    // ---- entries

    /// The whole-track path entry (`net::entry`: piece, track key, dir, part 0) derived entry `x` runs along, for the
    /// readers that ask only which track of which piece, which way (a train's place in piece terms, a move's places).
    pub fn d_pentry(&self, x: DEntry) -> PathEntry {
        self.track_entry(self.d_track(x.edge()), x.dir())
    }

    /// The path entry naming derived entry `x` exactly: its piece, track, part and direction (`d_entry` back).
    pub fn d_path_entry(&self, x: DEntry) -> PathEntry {
        with_part(self.d_pentry(x), self.part(x.edge()).map_or(0, |p| p.index))
    }

    /// The derived entry path entry `p` names: its track's part (the whole track where it is not cut; a stub turn's leg
    /// on its own track, `entry_track`). An entry no track runs its way takes its piece's first track, as capacity's
    /// keys always did. None where there is no such track or part.
    pub fn d_entry(&self, p: PathEntry) -> Option<DEntry> {
        let t = self.entry_track(p).or_else(|| self.piece_tracks(path_edge(p)).next())?;
        let k = path_part(p);
        let d = match self.dedges.chains.get(t.0 as usize).filter(|c| !c.is_empty()) {
            Some(c) => *c.get(k as usize)?,
            None if k == 0 => t.0,
            None => return None,
        };
        Some(DEntry::new(d, path_dir(p)))
    }

    /// The window of its piece path entry `p` runs over, m from the piece's end a. None where `d_entry` has no part
    /// for it.
    pub fn path_window(&self, p: PathEntry) -> Option<(f64, f64)> {
        let x = self.d_entry(p)?;
        let (a, b, _) = self.d_window(x.edge());
        Some((a, b))
    }

    /// The derived edge of part `k` of track `t`: the track itself where it is not cut. None for a part it lacks.
    #[inline]
    pub fn d_of(&self, t: TrackId, k: u32) -> Option<u32> {
        match self.dedges.chains.get(t.0 as usize).filter(|c| !c.is_empty()) {
            Some(c) => c.get(k as usize).copied(),
            None => (k == 0).then_some(t.0),
        }
    }

    /// The derived edge path entry `p` runs on: its part of the track it names, where that track runs its way or `p` is
    /// a stub turn's leg (`entry_track`).
    pub fn entry_d(&self, p: PathEntry) -> Option<u32> {
        self.entry_track(p).and_then(|t| self.d_of(t, path_part(p)))
    }

    /// `entry_d` where the track runs `p`'s way (`track_of`): what the node tables lead on from. A stub turn's leg leads
    /// on only by its own moves (`stub_from`).
    pub(super) fn table_d(&self, p: PathEntry) -> Option<u32> {
        self.track_of(p).and_then(|t| self.d_of(t, path_part(p)))
    }

    /// The derived edge of slot `i` of a table of `d_slots` (`d_slot` back).
    #[inline]
    pub fn d_of_slot(&self, i: usize) -> u32 {
        let n = self.track_id_count();
        if i < n { i as u32 } else { EXTRA_BASE + (i - n) as u32 }
    }

    /// Derived edge `d`'s running time, s, at the speed limits (the route search's cost).
    pub fn d_time(&self, d: u32) -> f64 {
        match self.part(d) {
            Some(p) if p.piece == u32::MAX => {
                super::invariants::note_dead(d);
                0.0
            }
            Some(p) => p.time,
            None => self.edge_time.get(self.d_piece(d) as usize).copied().unwrap_or_else(|| { super::invariants::note_dead(d); 0.0 }),
        }
    }

    /// `d_time` for derived edge `d` of path entry `p` (the search's, which knows both).
    #[inline]
    pub(super) fn entry_d_time(&self, p: PathEntry, d: u32) -> f64 {
        match self.part(d) {
            Some(x) => x.time,
            None => self.edge_time[path_edge(p) as usize],
        }
    }

    /// Path entry `p`'s running time, s: its part's share of its piece's.
    pub fn entry_time(&self, p: PathEntry) -> f64 {
        if self.dedges.cuts.is_empty() {
            return self.edge_time[path_edge(p) as usize];
        }
        match self.entry_d(p) {
            Some(d) => self.d_time(d),
            None => self.edge_time[path_edge(p) as usize],
        }
    }

    /// Path entry `p`'s length, m: its part's.
    pub fn entry_len(&self, p: PathEntry) -> f64 {
        if self.dedges.cuts.is_empty() {
            return self.edge_len[path_edge(p) as usize];
        }
        match self.d_entry(p) {
            Some(x) => self.d_len(x),
            None => self.edge_len[path_edge(p) as usize],
        }
    }

    /// Derived edge `d`'s window of its piece's chainage, m, and whether it is the whole piece.
    /// A dead one (a stale run's entry, T-5466: a query answered while an edit's services are owed) has an empty
    /// window rather than a panic that takes the whole model down, noted as I0 (T-5477).
    pub fn d_window(&self, d: u32) -> (f64, f64, bool) {
        let len = |e: u32| self.edge_len.get(e as usize).copied().unwrap_or_else(|| { super::invariants::note_dead(d); 0.0 });
        match self.part(d) {
            None => (0.0, len(self.d_piece(d)), true),
            Some(p) => {
                let l = len(p.piece);
                (p.s0.min(l), p.s1.min(l), false)
            }
        }
    }

    /// Entry `was`, from before an edit, and entry `now` run along the same track the same way: a cut track's parts
    /// past a cut placed or removed take other ids, and a part freed keeps its track.
    pub fn d_same_track(&self, was: DEntry, now: DEntry) -> bool {
        let t = if was.edge() >= EXTRA_BASE { self.part(was.edge()).map(|p| p.track) } else { Some(TrackId(was.edge())) };
        was.dir() == now.dir() && t == Some(self.d_track(now.edge()))
    }

    /// Entry `x`'s length, m.
    pub fn d_len(&self, x: DEntry) -> f64 {
        match self.d_window(x.edge()) {
            (_, len, true) => len,
            (a, b, false) => b - a,
        }
    }

    /// The nodes entry `x` runs from and to.
    pub fn d_nodes(&self, x: DEntry) -> (u32, u32) {
        self.path_nodes(self.d_path_entry(x))
    }

    /// The nodes derived edge `d` runs between (in its piece's a -> b order).
    pub(crate) fn d_end_nodes(&self, d: u32) -> (u32, u32) {
        self.d_nodes(DEntry::new(d, 0))
    }

    /// Entry `x` arrives at a cut inside its piece, not at the piece's end: trains run straight on into the next
    /// part; only an anchor's platform stands there.
    pub fn d_inner_to(&self, x: DEntry) -> bool {
        self.part(x.edge()).is_some_and(|p| if x.dir() == 0 { p.b != u32::MAX } else { p.a != u32::MAX })
    }

    /// The chainage of piece position `s` as an offset along entry `x` from where it starts, where `x`'s window
    /// holds it (from its start, up to but not including its end unless it reaches the piece's end).
    pub fn d_along(&self, x: DEntry, s: f64) -> Option<f64> {
        along_in(self.d_window(x.edge()), x.dir(), self.edge_len[self.d_piece(x.edge()) as usize], s)
    }

    /// The piece chainage (from its a end) `off` metres along entry `x` from where it starts.
    pub fn d_piece_s(&self, x: DEntry, off: f64) -> f64 {
        piece_s_in(self.d_window(x.edge()), x.dir(), off)
    }

    /// A run turns back from `x` into `y` at their node (`turns_back`): at a cut, onto the same part the other way.
    pub fn d_turns_back(&self, x: DEntry, y: DEntry) -> bool {
        self.turns_back(self.d_path_entry(x), self.d_path_entry(y))
    }

    /// The crossing rule's positions of the move from `x` into `y` at node `n` (`move_at` on their pieces).
    pub fn d_move_at(&self, n: u32, x: DEntry, y: DEntry) -> (f64, f64) {
        self.move_at(n, self.d_pentry(x), self.d_pentry(y))
    }

    /// The piece end side `x` arrives by at its node (`port_side`); None at a cut.
    pub fn d_arrive_side(&self, x: DEntry) -> Option<u8> {
        if self.d_inner_to(x) {
            return None;
        }
        let p = self.d_pentry(x);
        self.port_side(path_edge(p), 1 - path_dir(p))
    }

    /// Whether entry `x` runs a to b along its track's way (`WAY_AB`) or b to a.
    pub fn d_way_ok(&self, x: DEntry) -> bool {
        self.track(self.d_track(x.edge())).way & if x.dir() == 0 { WAY_AB } else { WAY_BA } != 0
    }
}

impl Run {
    /// The path it was built from: one path entry per entry (`d_path_entry`), so they line up with `nodes`.
    pub fn piece_path(&self, net: &Network) -> Vec<PathEntry> {
        self.segs.iter().map(|&x| net.d_path_entry(x)).collect()
    }
}

/// The piece chainage (from its a end) `off` m along an entry running `dir` over window `w` (`Network::d_window`) from
/// where it starts.
pub fn piece_s_in(w: (f64, f64, bool), dir: u32, off: f64) -> f64 {
    if dir == 0 { w.0 + off } else { w.1 - off }
}

/// Piece chainage `s` as an offset along an entry running `dir` over window `w` of a piece `len` m long, where the window
/// holds it (from its start, up to but not including its end unless it reaches the piece's end).
pub fn along_in(w: (f64, f64, bool), dir: u32, len: f64, s: f64) -> Option<f64> {
    let (a, b, whole) = w;
    let inside = whole || (s >= a && (s < b || (b >= len && s <= b)));
    inside.then(|| if dir == 0 { s - a } else { b - s })
}

#[cfg(test)]
#[path = "derived_tests.rs"]
mod tests;

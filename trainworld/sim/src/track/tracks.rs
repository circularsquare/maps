//! T-4031 (track rework stage a, notes/T-4030.md): a piece's tracks as records of their own, held on the piece
//! (`EdgeData::tracks`, `Network::edge_recs`) and read by the compile (`compile.rs`) instead of being laid out from a
//! track count. Each track has a key that names it within its piece (kept by splits, joins and undo; a load gives
//! each its slot), its way, its partner and a join at each end. Slots run from the left looking from a to b, as
//! TWT7 writes them (01-model "slot").
//!
//! A piece holds 1 to 16 tracks, each with a way of its own or the default (single track's from `ways.rs`, a
//! bundle's A B A B by the running side, `compile::default_way`). Line paths name a track by its key (`net::entry`,
//! T-4033). Partners follow 01-model's bracket rule (`repair`). Left and right joins are single track's (T-3137); a
//! track end of any piece may be loose (`Join::Loose`) or linked by hand (`Join::Link`, T-4067). Each track end has an id of its own
//! (`TrackRec::end`, T-4826) and a node holds its connections as pairs of those ids (`conns.rs`), so a junction
//! says which track meets which.

use super::compile::{default_way, WAY_AB, WAY_BA};

/// The most tracks a piece holds: a line path entry names its track by a key of 4 bits (`net::entry`). The game sets
/// no limit of its own (T-4085, her 11-23 call); Add a track reaching this one says only that it cannot fit.
pub const MAX_TRACKS: usize = 16;

/// What a track end meets at its node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Join {
    /// Every track end across the node whose way fits (today's rule for an unjoined end; old saves rely on it).
    #[default]
    Auto,
    /// Single track only (T-3137): the track of the double across to the left, looking out from the node along this
    /// piece. Feeds the way rule (`ways.rs`) and the drawing (`drawn.rs`); moves stay `Auto`'s until stage c.
    Left,
    /// The same, the track to the right.
    Right,
    /// Connects to nothing across its node: no move through the node starts or ends on it there (her 11-21 call for
    /// an added track, loose at both ends until connected manually). The node's turn moves (a station's, a bare
    /// end's to its partner) are kept: they stand for turnbacks no track is drawn for yet (stage 8), and the route
    /// search tests a turn at its first stop by side alone. That search also leaves a stop by any end without asking
    /// for a move from the arriving track, so an edit making an end loose at a station must check its lines itself
    /// (notes/T-4031.md).
    Loose,
    /// T-4067: connected by hand (the track tool's connect: a single drawn from a loose end, `draw.rs` `link_pick`): its
    /// moves are only to the ends its node's pairs name (`Network::node_conns`), and its way comes from them
    /// (`ways.rs`). Its turns stay, as a loose end's. An end with no pair connects to nothing (a deleted connection).
    Link,
}

impl Join {
    /// The file's code (TWT7): 0 auto, 1 left, 2 right, 3 loose. A link writes 0 here and its number apart (`save.rs`).
    pub fn code(self) -> u8 {
        match self {
            Join::Auto | Join::Link => 0,
            Join::Left => 1,
            Join::Right => 2,
            Join::Loose => 3,
        }
    }

    pub fn of_code(c: u8) -> Option<Join> {
        Some(match c {
            0 => Join::Auto,
            1 => Join::Left,
            2 => Join::Right,
            3 => Join::Loose,
            _ => return None,
        })
    }

    /// Left or right of the double across (single track's join), else none.
    pub fn side(self) -> Option<Side> {
        match self {
            Join::Left => Some(Side::Left),
            Join::Right => Some(Side::Right),
            _ => None,
        }
    }

    /// T-4067: linked by hand.
    pub fn is_link(self) -> bool {
        self == Join::Link
    }

    /// T-4067: an end that takes none of `Auto`'s moves across its node: loose, or linked by hand.
    pub fn apart(self) -> bool {
        matches!(self, Join::Loose | Join::Link)
    }

    pub fn of_side(s: Side) -> Join {
        match s {
            Side::Left => Join::Left,
            Side::Right => Join::Right,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// One track of a piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackRec {
    /// Names the track within its piece, unique there.
    pub key: u8,
    /// The player's way on single track (T-3094): 0 not set (the way its run takes by itself, `Network::edge_way`), 1 a
    /// to b, 2 b to a, 3 both. On a bundle every track 0 (by the running side, `default_way`) or every track its own
    /// (`repair`; T-4038 sets one track's way, `set_slot_way`).
    pub way: u8,
    /// The key of the track a return run takes (01-model "Partner"): on a double the other track. None on single
    /// track, where the compile pairs a two-way track with itself from its way, which may still be inferred.
    pub partner: Option<u8>,
    /// At end a and end b.
    pub join: [Join; 2],
    /// T-4826: the id of the track end at end a and end b (0 none), unique in the network and never reused
    /// (`Network::next_end`). A node's pairs name ends by it (`Network::node_conns`); an end with none meets the ends
    /// across by `Auto`'s rule. Kept by a copy of the record, cleared where a split makes a plain node, swapped
    /// where a piece is seen from its other end.
    pub end: [u32; 2],
    /// T-4085: still in the blueprint on a constructed piece (Add a track there): priced into the blueprint, built on
    /// Construct, and no line runs on it until then (`Network::entry_built`). Never set on a blueprint piece, whose
    /// tracks are all blueprint.
    pub planned: bool,
    /// T-4520: a constructed track that runs both ways until its piece's planned tracks are built, `way` being the way it
    /// takes then: two-way single track given a second (Add a track), so the lines on it keep running until Construct.
    /// Read through `Tracks::holds`, which counts it only while a planned track is beside it.
    pub held: bool,
    /// T-3973: who may run on it (01-model "Purpose per track"): 0 any line, k the set `Network::only_sets[k - 1]`, only
    /// the lines in it. Ids are never reused, so an id an undo holds stays right.
    pub only: u16,
    /// T-4775: its way is the player's (Reverse direction, Run one way, an old save's pin), so on a piece of 3+ tracks it
    /// never takes its way from what it connects to (`bundle_ways.rs`); unset, it does, and `way` is only the way it was
    /// laid. Read on 3+ tracks alone (a double keeps the running side's ways unless set, `way`).
    pub set: bool,
    /// T-4727, T-4865 (01-model "offset"): its base offset, cm left of the piece's centre line looking a to b, where it is not its
    /// slot's default (`compile::layout`): a single drawn off one track of a wider piece (`TrackApi::route_shift`), or a piece drawn
    /// with custom track spacing (`TrackApi::set_track_spacing`).
    pub off: Option<i16>,
}

/// Units per metre for stored `TrackEase` geometry (0.1 mm resolution, ±214 km range in `i32`).
pub const EASE_SCALE: f64 = 10_000.0;

/// T-5401: stored end-taper / ease for one track (`key`) of a piece, shifted verbatim across `Op::Split`
/// so splitting or editing any tapered or eased piece never moves existing rails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackEase {
    pub key: u8,
    /// Amplitude (0.1 mm, left looking a->b) at each end relative to base `own`: `[da, db]`.
    pub d: [i32; 2],
    /// Origin chainage (0.1 mm from piece's `a` end) where each end's ramp starts: initially `[0, len]`,
    /// shifted by `-len1` on the second half of a split.
    pub pos: [i32; 2],
    /// Ramp length (0.1 mm) for each end.
    pub len: [i32; 2],
}

impl TrackEase {
    #[inline]
    pub fn from_m(key: u8, d: [f64; 2], pos: [f64; 2], len: [f64; 2]) -> Self {
        let q = |v: f64| (v * EASE_SCALE).round() as i32;
        Self { key, d: [q(d[0]), q(d[1])], pos: [q(pos[0]), q(pos[1])], len: [q(len[0]), q(len[1])] }
    }
    #[inline]
    pub fn d_m(&self) -> [f64; 2] {
        [self.d[0] as f64 / EASE_SCALE, self.d[1] as f64 / EASE_SCALE]
    }
    #[inline]
    pub fn pos_m(&self) -> [f64; 2] {
        [self.pos[0] as f64 / EASE_SCALE, self.pos[1] as f64 / EASE_SCALE]
    }
    #[inline]
    pub fn len_m(&self) -> [f64; 2] {
        [self.len[0] as f64 / EASE_SCALE, self.len[1] as f64 / EASE_SCALE]
    }
    #[inline]
    pub fn is_zero(&self) -> bool {
        (self.d[0] == 0 || self.len[0] <= 0) && (self.d[1] == 0 || self.len[1] <= 0)
    }
    /// Split this ease at `len1` m along a piece of total length `total_len` m into `(first_half, second_half)`.
    pub fn split_at(&self, len1: f64, total_len: f64) -> (Option<Self>, Option<Self>) {
        let d = self.d_m();
        let p = self.pos_m();
        let l = self.len_m();
        // First half covers [0, len1]
        let f_has0 = d[0].abs() > 1e-6 && l[0] > 0.0 && p[0] + l[0] > 1e-6;
        let f_has1 = d[1].abs() > 1e-6 && l[1] > 0.0 && p[1] - l[1] < len1 - 1e-6;
        let first = (f_has0 || f_has1).then(|| {
            Self::from_m(
                self.key,
                [if f_has0 { d[0] } else { 0.0 }, if f_has1 { d[1] } else { 0.0 }],
                [if f_has0 { p[0] } else { 0.0 }, if f_has1 { p[1] } else { len1 }],
                [if f_has0 { l[0] } else { 0.0 }, if f_has1 { l[1] } else { 0.0 }],
            )
        });
        // Second half covers [len1, total_len] -> local [0, total_len - len1]
        let s_has0 = d[0].abs() > 1e-6 && l[0] > 0.0 && p[0] + l[0] > len1 + 1e-6;
        let s_has1 = d[1].abs() > 1e-6 && l[1] > 0.0 && p[1] - l[1] < total_len - 1e-6;
        let second = (s_has0 || s_has1).then(|| {
            Self::from_m(
                self.key,
                [if s_has0 { d[0] } else { 0.0 }, if s_has1 { d[1] } else { 0.0 }],
                [if s_has0 { p[0] - len1 } else { 0.0 }, if s_has1 { p[1] - len1 } else { (total_len - len1).max(0.0) }],
                [if s_has0 { l[0] } else { 0.0 }, if s_has1 { l[1] } else { 0.0 }],
            )
        });
        (first, second)
    }
    /// Flip this ease when its host piece of length `piece_len` m is reversed (`a <-> b`).
    pub fn flipped(&self, piece_len: f64) -> Self {
        let d = self.d_m();
        let p = self.pos_m();
        let l = self.len_m();
        Self::from_m(self.key, [-d[1], -d[0]], [piece_len - p[1], piece_len - p[0]], [l[1], l[0]])
    }
    /// Rescale chainage fields (`pos`, `len`) by `ratio` (e.g. during coordinate frame conversion)
    /// while leaving lateral amplitudes (`d`) untouched.
    pub fn scaled_chainage(&self, ratio: f64) -> Self {
        let q = |v: i32| (v as f64 * ratio).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
        Self {
            key: self.key,
            d: self.d,
            pos: [q(self.pos[0]), q(self.pos[1])],
            len: [q(self.len[0]).max(0), q(self.len[1]).max(0)],
        }
    }
}

/// A piece's tracks in slot order, plus any stored end-tapers/eases (`TrackEase`, T-5401).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tracks(Vec<TrackRec>, Vec<TrackEase>);

impl Default for Tracks {
    fn default() -> Self {
        Tracks::new(2)
    }
}

impl Tracks {
    /// `n` tracks (1 to 16) with the defaults: keys in slot order, every way unset and every join `Auto`, partners
    /// as `default_way` lays the ways (doubles side by side, 4 tracks 0-3 and 1-2 for `left, left, right, right`, and
    /// for odd `n >= 3` the middle track its own partner).
    pub fn new(n: u8) -> Tracks {
        let partner = |k: u8| match n {
            1 => None,
            4 => Some(3 - k),
            _ if n % 2 == 1 => {
                let mid = n / 2;
                if k == mid {
                    Some(mid)
                } else {
                    let idx = if k > mid { k - 1 } else { k };
                    let pidx = idx ^ 1;
                    Some(if pidx >= mid { pidx + 1 } else { pidx })
                }
            }
            _ => Some(k ^ 1),
        };
        Tracks((0..n).map(|k| TrackRec { key: k, way: 0, partner: partner(k), join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: false, off: None }).collect(), vec![])
    }

    /// Each slot's way (`WAY_*`) on a piece of two or more tracks: its record's, else `default_way`'s. Single track's
    /// way needs the network (`Network::slot_ways`).
    pub fn ways(&self, right_hand: bool) -> Vec<u8> {
        let n = self.0.len();
        self.0.iter().enumerate().map(|(s, t)| if t.way != 0 { t.way } else { default_way(n, s, right_hand) }).collect()
    }

    /// Ways and partners as the model holds them, run whenever tracks are laid or ways change (`set_edge`). A bundle's
    /// ways are all left to the running side where they are its defaults, else all its own. Partners by 01-model's
    /// rule (05-sim section 6): a two-way track is
    /// its own; pairs still running opposite ways are kept; a pair left running the same way loses its partners;
    /// then the unpaired one-way tracks pair in slot order, each with the nearest unpaired track before it running
    /// the other way (a bracket match: A B A B pairs 0-1 and 2-3, A A B B 1-2 and 0-3, A B B A 0-1 and 2-3, A B A
    /// leaves slot 2 unpaired). Single track holds none (the compile pairs it from its way).
    pub fn repair(&mut self, right_hand: bool) {
        let n = self.0.len();
        // (a way the player set matters on 3+ tracks alone, `TrackRec::set`: a piece that falls to two keeps none)
        if n < 3 {
            for t in &mut self.0 {
                t.set = false;
            }
        }
        if n < 2 {
            if let Some(t) = self.0.first_mut() {
                t.partner = None;
            }
            return;
        }
        let ways = self.ways(right_hand);
        // a bundle's ways are either all the running side's (0, turned by the running-side flip) or all its own
        let by_side = (0..n).all(|s| ways[s] == default_way(n, s, right_hand));
        for (t, &w) in self.0.iter_mut().zip(&ways) {
            t.way = if by_side { 0 } else { w };
        }
        let pair = self.pairs(&ways);
        for s in 0..n {
            self.0[s].partner = pair[s].map(|o| self.0[o].key);
        }
    }

    /// Each slot's partner's slot were the tracks running `ways`, by 01-model's rule (`repair`): a two-way track its own,
    /// a stored pair kept while it runs opposite ways, then the rest by the bracket match. The compile pairs a piece
    /// whose ways come from what it connects to by it too (T-4775).
    pub fn pairs(&self, ways: &[u8]) -> Vec<Option<usize>> {
        let n = self.0.len();
        let both = WAY_AB | WAY_BA;
        let slot = |k: u8| self.0.iter().position(|t| t.key == k);
        let mut pair: Vec<Option<usize>> = vec![None; n];
        for s in 0..n {
            if ways[s] == both {
                pair[s] = Some(s);
            } else if let Some(o) = self.0[s].partner.and_then(slot) {
                if o != s && ways[o] != both && ways[o] != ways[s] && self.0[o].partner == Some(self.0[s].key) {
                    pair[s] = Some(o);
                }
            }
        }
        Self::finish_pairs(ways, &mut pair);
        pair
    }

    /// T-5186: bracket-match pairing from `ways` alone without keeping prior default partners.
    pub fn bracket_pairs(ways: &[u8]) -> Vec<Option<usize>> {
        let both = WAY_AB | WAY_BA;
        let mut pair: Vec<Option<usize>> = ways.iter().enumerate().map(|(s, &w)| (w == both).then_some(s)).collect();
        Self::finish_pairs(ways, &mut pair);
        pair
    }

    fn finish_pairs(ways: &[u8], pair: &mut [Option<usize>]) {
        let both = WAY_AB | WAY_BA;
        for s in 0..ways.len() {
            if pair[s].is_none() {
                if let Some(o) = (0..s).rev().find(|&o| pair[o].is_none() && ways[o] != both && ways[o] != ways[s]) {
                    pair[s] = Some(o);
                    pair[o] = Some(s);
                }
            }
        }
    }

    /// Whether some way has more than one track on this piece (more than one track runs a to b, or b to a). Never on
    /// a piece of one or two tracks with default ways.
    pub fn shares_a_way(&self, right_hand: bool) -> bool {
        if self.0.len() < 2 {
            return false;
        }
        let ways = self.ways(right_hand);
        [WAY_AB, WAY_BA].iter().any(|&w| ways.iter().filter(|&&x| x & w != 0).count() > 1)
    }

    /// Whether a piece of two or more tracks runs ways of its own (any record way set; `repair` leaves them all 0
    /// where they are the running side's). Such a piece is drawn track by track, its lines and trains each on the
    /// track its path names (T-4038), since keeping to a side would put them on the wrong track.
    pub fn own_ways(&self) -> bool {
        self.0.len() >= 2 && self.0.iter().any(|t| t.way != 0)
    }

    /// Track `slot`'s way set to `way` (`TrackRec::way`; 0 its default) on a piece of two or more tracks, the other
    /// tracks keeping theirs: every record takes its way as laid, then `repair` (run by `set_edge`) gives them all
    /// back to the running side where they are its defaults. T-4775: a way given is the player's (`TrackRec::set`); 0 gives
    /// the track back to what it connects to.
    pub fn set_slot_way(&mut self, slot: usize, way: u8, right_hand: bool) {
        let n = self.0.len();
        if n < 2 {
            return;
        }
        let ways = self.ways(right_hand);
        for (t, &w) in self.0.iter_mut().zip(&ways) {
            t.way = w;
        }
        if let Some(t) = self.0.get_mut(slot) {
            t.way = if way == 0 { default_way(n, slot, right_hand) } else { way };
            t.set = way != 0 && n >= 3;
            // T-4520: a way the player sets runs from now
            t.held = false;
        }
        // T-5186: flipping a 4-track piece into alternating A B A B drops nested 0-3/1-2 default partners so
        // `repair` pairs the adjacent doubles 0-1 and 2-3.
        if n == 4 {
            let w = self.ways(right_hand);
            let both = WAY_AB | WAY_BA;
            if w.iter().all(|&x| x != both) && w[0] != w[1] && w[1] != w[2] && w[2] != w[3] {
                for t in &mut self.0 {
                    t.partner = None;
                }
            }
        }
    }

    /// T-5140: adjust track `slot`'s way automatically for a flexible exact-stop click without marking it
    /// player-pinned (`TrackRec::set` unchanged, unless `pin` is true to keep `bundle_ways` from overriding it).
    pub fn set_slot_way_auto(&mut self, slot: usize, way: u8, right_hand: bool, pin: bool) {
        let n = self.0.len();
        if n < 2 {
            return;
        }
        let ways = self.ways(right_hand);
        for (t, &w) in self.0.iter_mut().zip(&ways) {
            t.way = w;
        }
        if let Some(t) = self.0.get_mut(slot) {
            t.way = if way == 0 { default_way(n, slot, right_hand) } else { way };
            if pin && n >= 3 {
                t.set = true;
            }
            t.held = false;
        }
    }

    /// T-4770: each track's own way turned round (a to b and b to a swap, two-way stays), as the running side's
    /// defaults turn when it switches.
    pub fn mirror_ways(&mut self) {
        for t in &mut self.0 {
            t.way = match t.way {
                1 => 2,
                2 => 1,
                w => w,
            };
        }
    }

    /// Single track running `way` (`TrackRec::way`) with joins `join`.
    pub fn single(way: u8, join: [Join; 2]) -> Tracks {
        Tracks(vec![TrackRec { key: 0, way, partner: None, join, end: [0; 2], planned: false, held: false, only: 0, set: false, off: None }], vec![])
    }

    /// T-4085: whether any track is still in the blueprint (`TrackRec::planned`).
    pub fn any_planned(&self) -> bool {
        self.0.iter().any(|t| t.planned)
    }

    /// T-4085: the same tracks with none still in the blueprint (Construct built them), so none held either.
    pub fn all_built(&self) -> Tracks {
        Tracks(self.0.iter().map(|t| TrackRec { planned: false, held: false, ..*t }).collect(), self.1.clone())
    }

    /// T-4520: whether the track in `slot` runs both ways until Construct (`TrackRec::held`).
    pub fn holds(&self, slot: usize) -> bool {
        self.0.get(slot).is_some_and(|t| t.held && !t.planned) && self.any_planned()
    }

    /// T-4520: whether any track runs both ways until Construct (`holds`).
    pub fn any_held(&self) -> bool {
        (0..self.0.len()).any(|s| self.holds(s))
    }

    /// T-4520: the same tracks with each held one running its own way now, as Construct leaves them.
    pub fn released(&self) -> Tracks {
        Tracks(self.0.iter().map(|t| TrackRec { held: false, ..*t }).collect(), self.1.clone())
    }

    pub fn from_recs(recs: Vec<TrackRec>) -> Tracks {
        Tracks(recs, vec![])
    }

    /// T-5401: stored end-tapers/eases on this piece.
    pub fn eases(&self) -> &[TrackEase] {
        &self.1
    }

    /// T-5401: stored end-taper/ease for track `key`, if any.
    pub fn ease_of(&self, key: u8) -> Option<&TrackEase> {
        self.1.iter().find(|e| e.key == key)
    }

    /// T-5401: replace stored end-tapers/eases on this piece (drops zero entries).
    pub fn set_eases(&mut self, mut eases: Vec<TrackEase>) {
        eases.retain(|e| !e.is_zero());
        self.1 = eases;
    }

    /// T-5401: clear stored end-tapers/eases on this piece.
    pub fn clear_eases(&mut self) {
        self.1.clear();
    }

    pub fn n(&self) -> u8 {
        self.0.len() as u8
    }

    pub fn recs(&self) -> &[TrackRec] {
        &self.0
    }

    pub fn recs_mut(&mut self) -> &mut [TrackRec] {
        &mut self.0
    }

    /// Slot `slot`'s base offset from the piece's centre line, m left looking a to b: its record's own (`TrackRec::off`)
    /// where set, else `TRACK_PITCH_M` apart about the centre line (`compile::layout`).
    pub fn slot_off_m(&self, slot: usize) -> f64 {
        let n = self.0.len();
        self.0
            .get(slot)
            .and_then(|r| r.off)
            .map_or(((n.saturating_sub(1) as f64) / 2.0 - slot as f64) * super::params::TRACK_PITCH_M, |c| c as f64 / 100.0)
    }

    /// The spacing the piece's tracks were laid at, m (T-4865): the narrowest gap between neighbouring tracks, so a
    /// bundle with a wider platform-cleared gap still reads as its pitch; `TRACK_PITCH_M` for single track.
    pub fn pitch_m(&self) -> f64 {
        let narrowest = (1..self.0.len()).map(|s| (self.slot_off_m(s - 1) - self.slot_off_m(s)).abs()).fold(f64::INFINITY, f64::min);
        if narrowest.is_finite() { narrowest.max(super::params::TRACK_PITCH_M) } else { super::params::TRACK_PITCH_M }
    }

    /// How far the piece's outermost track lies from its centre line, m.
    pub fn outer_off_m(&self) -> f64 {
        (0..self.0.len()).map(|s| self.slot_off_m(s).abs()).fold(0.0, f64::max)
    }

    /// T-5229: each slot's `TrackRec::off` once `left` more tracks are laid outside slot 0 and `right` more outside the
    /// last slot, in the new slot order. Adding track never shifts a placed one: each track here keeps its exact offset,
    /// and each new one lies a pitch (this piece's spacing, else `TRACK_PITCH_M`) beyond the one inside it. None where
    /// that is the new slot's default.
    pub fn offs_widened(&self, left: usize, right: usize) -> Vec<Option<i16>> {
        let n = self.0.len();
        let old: Vec<f64> = (0..n).map(|s| self.slot_off_m(s)).collect();
        let pitch = self.pitch_m();
        let (first, last) = (old.first().copied().unwrap_or(0.0), old.last().copied().unwrap_or(0.0));
        let m = n + left + right;
        (1..=left)
            .rev()
            .map(|k| first + k as f64 * pitch)
            .chain(old.iter().copied())
            .chain((1..=right).map(|k| last - k as f64 * pitch))
            .enumerate()
            .map(|(s, off)| {
                let def = (((m - 1) as f64 / 2.0 - s as f64) * super::params::TRACK_PITCH_M * 100.0).round() as i16;
                let cm = (off * 100.0).round() as i16;
                (cm != def).then_some(cm)
            })
            .collect()
    }

    /// T-5220, T-5229: these two or more tracks widened to `m`, the new ones laid outside them, half each side (an odd
    /// one past the last slot). Each track here keeps its way and its place (`offs_widened`), so no line on it loses
    /// its way; each new one takes its slot's default way. `repair` then gives them all back to the running side where
    /// those are its defaults, so a double widened to four is the plain bundle.
    pub fn widened(&self, m: u8, right_hand: bool) -> Tracks {
        let (n, m) = (self.0.len(), m as usize);
        if n < 2 || m <= n {
            return self.clone();
        }
        let left = (m - n) / 2;
        let offs = self.offs_widened(left, m - n - left);
        let mut keys = (0..MAX_TRACKS as u8).filter(|&k| self.slot_of(k).is_none());
        let mut fresh = |slot: usize| TrackRec { key: keys.next().unwrap_or(0), way: default_way(m, slot, right_hand), partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: false, off: None };
        let mut recs: Vec<TrackRec> = (0..left).map(&mut fresh).collect();
        recs.extend(self.0.iter().zip(self.ways(right_hand)).map(|(t, way)| TrackRec { way, ..*t }));
        recs.extend((left + n..m).map(&mut fresh));
        for (r, off) in recs.iter_mut().zip(offs) {
            r.off = off;
        }
        let mut t = Tracks(recs, self.1.clone());
        t.repair(right_hand);
        t
    }

    /// The slot of the track keyed `key`.
    pub fn slot_of(&self, key: u8) -> Option<u8> {
        self.0.iter().position(|t| t.key == key).map(|s| s as u8)
    }

    /// The key in these tracks of the track keyed `key` in `from`, a piece joined to them end to end (`flip`: running
    /// against them): slot i carries on as slot i (T-4033), counted from the other side where it runs against.
    pub fn joined_key(&self, from: &Tracks, key: u8, flip: bool) -> u8 {
        let slot = from.slot_of(key).unwrap_or(0);
        let slot = if flip { self.n() - 1 - slot } else { slot };
        self.0.get(slot as usize).map_or(0, |t| t.key)
    }

    /// Single track's way (`TrackRec::way`), 0 on any other count.
    pub fn single_way(&self) -> u8 {
        match &self.0[..] {
            [t] => t.way,
            _ => 0,
        }
    }

    /// Single track's join at end `end` (0 a, 1 b), `Auto` on any other count.
    pub fn single_join(&self, end: usize) -> Join {
        match &self.0[..] {
            [t] => t.join[end],
            _ => Join::Auto,
        }
    }

    /// Sets single track's way; nothing on any other count.
    pub fn set_way(&mut self, way: u8) {
        if let [t] = &mut self.0[..] {
            t.way = way;
        }
    }

    /// Sets single track's join at `end`; nothing on any other count.
    pub fn set_join(&mut self, end: usize, j: Join) {
        if let [t] = &mut self.0[..] {
            t.join[end] = j;
        }
    }

    /// Whether any track end at `end` connects to nothing.
    pub fn loose_at(&self, end: usize) -> bool {
        self.0.iter().any(|t| t.join[end] == Join::Loose)
    }

    /// Whether any track end at `end` takes none of `Auto`'s moves (`Join::apart`: loose, or linked by hand).
    pub fn apart_at(&self, end: usize) -> bool {
        self.0.iter().any(|t| t.join[end].apart())
    }

    /// T-4826: the largest end id any of these tracks holds.
    pub fn max_end(&self) -> u32 {
        self.0.iter().flat_map(|t| t.end).max().unwrap_or(0)
    }

    /// The same tracks with every join and end id at `end` cleared: a piece split in two, whose halves meet at a new
    /// plain node there, where slot i carries on as slot i.
    pub fn cleared_at(&self, end: usize) -> Tracks {
        let mut t = self.clone();
        for r in &mut t.0 {
            r.join[end] = Join::Auto;
            r.end[end] = 0;
        }
        t
    }

    /// The same tracks seen from the other end (a piece walked b to a, as `unjoin_near` joins one): slots reversed,
    /// ways turned, joins' ends swapped (a join is seen looking out from its node, so its side stays), base offsets to the
    /// other side, keys and partners kept.
    pub fn reversed(&self) -> Tracks {
        Tracks(
            self.0
                .iter()
                .rev()
                .map(|t| TrackRec { way: if matches!(t.way, 1 | 2) { 3 - t.way } else { t.way }, join: [t.join[1], t.join[0]], end: [t.end[1], t.end[0]], off: t.off.map(|o| -o), ..*t })
                .collect(),
            vec![],
        )
    }

    /// The track keyed `key` left alone as single track running `way` (T-3956's delete one track): its key, joins and
    /// slot offset kept (`TrackRec::off`, T-5006), no partner.
    pub fn keep_one(&self, key: u8, way: u8) -> Option<Tracks> {
        let slot = self.0.iter().position(|t| t.key == key)?;
        let t = &self.0[slot];
        let cm = (self.slot_off_m(slot) * 100.0).round() as i16;
        let off = (cm != 0).then_some(cm);
        let eases = self.1.iter().copied().filter(|e| e.key == key).collect();
        Some(Tracks(vec![TrackRec { way, partner: None, held: false, set: false, off, ..*t }], eases))
    }

    /// T-4797, T-5230: these tracks with the ones in slots `gone` taken out, two or more left: each keeps its record,
    /// key, joins, base offset (`TrackRec::off`, so surviving tracks never shift), and the way it runs now (the running
    /// side's defaults change with the count, so every way is its own until `repair` gives them back where they are the
    /// defaults), and the partners are paired again.
    pub fn without(&self, gone: &[u8], right_hand: bool) -> Tracks {
        let ways = self.ways(right_hand);
        let kept: Vec<(usize, &TrackRec, u8)> = self.0.iter().zip(ways).enumerate().filter(|(s, _)| !gone.contains(&(*s as u8))).map(|(s, (r, w))| (s, r, w)).collect();
        let m = kept.len();
        let half = (m.saturating_sub(1) as f64) / 2.0;
        let eases: Vec<TrackEase> = self.1.iter().copied().filter(|e| kept.iter().any(|(_, r, _)| r.key == e.key)).collect();
        let mut t = Tracks(
            kept.into_iter()
                .enumerate()
                .map(|(new_s, (old_s, r, way))| {
                    let cm = (self.slot_off_m(old_s) * 100.0).round() as i16;
                    let def = ((half - new_s as f64) * super::params::TRACK_PITCH_M * 100.0).round() as i16;
                    let off = (cm != def).then_some(cm);
                    TrackRec { way, off, ..*r }
                })
                .collect(),
            eases,
        );
        t.repair(right_hand);
        t
    }

    /// A piece's tracks the model can hold: 1 to 16, keys under 16 and unique, ways 0 to 3; single track with no
    /// stored partner; on more tracks each partner its own track or one naming it back, and joins only `Auto`,
    /// `Loose` or `Link` (left and right are single track's).
    pub fn valid(&self) -> bool {
        let n = self.0.len();
        if n == 0 || n > MAX_TRACKS || self.0.iter().any(|t| t.key as usize >= MAX_TRACKS || t.way > 3) {
            return false;
        }
        if (0..n).any(|i| (0..i).any(|j| self.0[i].key == self.0[j].key)) {
            return false;
        }
        if n == 1 {
            return self.0[0].partner.is_none();
        }
        self.0.iter().all(|t| {
            t.join.iter().all(|j| matches!(j, Join::Auto | Join::Loose | Join::Link))
                && t.partner.map_or(true, |k| k == t.key || self.0.iter().any(|o| o.key == k && o.partner == Some(t.key)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversed_turns_ways_and_swaps_join_ends() {
        let s = Tracks::single(1, [Join::Left, Join::Loose]);
        let r = s.reversed();
        assert_eq!(r.recs()[0].way, 2);
        assert_eq!(r.recs()[0].join, [Join::Loose, Join::Left]);
        assert_eq!(r.reversed(), s);
        let mut d = Tracks::new(2);
        d.recs_mut()[1].join[0] = Join::Loose;
        let r = d.reversed();
        assert_eq!(r.recs().iter().map(|t| t.key).collect::<Vec<_>>(), [1, 0]);
        assert_eq!(r.recs()[0].join, [Join::Auto, Join::Loose]);
        assert!(r.valid());
    }

    #[test]
    fn what_the_model_holds() {
        assert!((1..=16).all(|n| Tracks::new(n).valid()) && !Tracks::new(17).valid());
        let mut d = Tracks::new(2);
        d.recs_mut()[0].join[1] = Join::Left;
        assert!(!d.valid(), "left and right are single track's joins");
        let mut d = Tracks::new(2);
        d.recs_mut()[0].way = 1;
        assert!(d.valid(), "a double's track may have a way of its own (T-4033)");
        let mut d = Tracks::new(4);
        d.recs_mut()[1].partner = Some(3);
        assert!(!d.valid(), "a partner names its track back");
        assert!(!Tracks::from_recs(vec![]).valid());
        assert_eq!(Tracks::new(2).keep_one(1, 2).unwrap().recs()[0], TrackRec { key: 1, way: 2, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, only: 0, set: false, off: Some(-200) });
        assert_eq!(Tracks::new(2).keep_one(0, 1).unwrap().recs()[0].off, Some(200));
        assert_eq!(Tracks::new(3).keep_one(1, 3).unwrap().recs()[0].off, None);
        assert_eq!(Tracks::new(3).keep_one(0, 1).unwrap().recs()[0].off, Some(400));
        let mut custom = Tracks::new(2);
        custom.recs_mut()[0].off = Some(300);
        custom.recs_mut()[1].off = Some(0);
        assert_eq!(custom.keep_one(0, 1).unwrap().recs()[0].off, Some(300));
        assert_eq!(custom.keep_one(1, 2).unwrap().recs()[0].off, None);
    }

    /// T-4033 (01-model "Partner"): the bracket rule pairs A B A B 0-1 and 2-3, A A B B 1-2 and 0-3, A B B A 0-1 and
    /// 2-3; A B A leaves its last unpaired; a two-way track is its own; a pair left running the same way is broken.
    #[test]
    fn t4033_partners_by_the_bracket_rule() {
        let laid = |ways: &[u8]| {
            let mut t = Tracks::new(ways.len() as u8);
            for (r, &w) in t.recs_mut().iter_mut().zip(ways) {
                (r.way, r.partner) = (w, None);
            }
            t.repair(true);
            assert!(t.valid());
            t.recs().iter().map(|r| r.partner).collect::<Vec<_>>()
        };
        let (a, b) = (WAY_AB, WAY_BA);
        assert_eq!(laid(&[a, b, a, b]), [Some(1), Some(0), Some(3), Some(2)]);
        assert_eq!(laid(&[a, a, b, b]), [Some(3), Some(2), Some(1), Some(0)]);
        assert_eq!(laid(&[a, b, b, a]), [Some(1), Some(0), Some(3), Some(2)]);
        assert_eq!(laid(&[a, b, a]), [Some(1), Some(0), None]);
        assert_eq!(laid(&[3, a, b]), [Some(0), Some(2), Some(1)]);
        assert_eq!(laid(&[a, a]), [None, None], "one track of a double flipped: no pair");
        // the defaults, by the running side, keep today's pairs (T-5140: 3-track puts two-way in the middle)
        for rh in [true, false] {
            for n in [2, 3, 5, 7] {
                let mut t = Tracks::new(n);
                t.repair(rh);
                assert_eq!(t, Tracks::new(n), "n={n} rh={rh}");
            }
        }
        assert_eq!(Tracks::new(3).ways(true), vec![WAY_BA, WAY_AB | WAY_BA, WAY_AB]);
        assert_eq!(Tracks::new(3).ways(false), vec![WAY_AB, WAY_AB | WAY_BA, WAY_BA]);
        // a pair kept while it still runs opposite ways, though the bracket rule alone would pair otherwise
        let mut t = Tracks::new(4);
        for (r, w) in t.recs_mut().iter_mut().zip([a, b, a, b]) {
            r.way = w;
        }
        for (r, p) in t.recs_mut().iter_mut().zip([3, 2, 1, 0]) {
            r.partner = Some(p);
        }
        t.repair(true);
        assert_eq!(t.recs().iter().map(|r| r.partner).collect::<Vec<_>>(), [Some(3), Some(2), Some(1), Some(0)]);
    }
}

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
    /// R55 (T-6080, T-6108, T-6119): set on 2+ tracks when the player chose its direction (placing arrow, Reverse
    /// direction, or Run one way). Unset 2+ tracks run their way as laid (copied from what they continue at laying,
    /// else the running side's default). A single holds none; its mark is `way != 0`.
    pub set: bool,
    /// D5 (T-6119): WAY bits an exact stop opened on an automatic 2+ track, cleared once no line uses them; 0 on
    /// single and set tracks.
    pub opened: u8,
    /// T-4727, T-4865, T-6452 (01-model "offset"): its base offset, cm left of the piece's centre line looking a to b,
    /// where it is not its slot's default (`compile::layout`): a stroke's start offset (blended to its end by a
    /// whole-stroke `Shape::Smooth` `TrackEase`), or a piece drawn with custom track spacing (`TrackApi::set_track_spacing`).
    pub off: Option<i16>,
}

pub use super::lateral::{TrackEase, EASE_SCALE};

// A path window has four bits per endpoint, with zero reserved for the part's own end.
pub const MAX_BLUEPRINT_NODES: usize = 15;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlueprintNode {
    /// Same fixed point as TrackEase so a split has one boundary.
    pub s: i64,
    pub node: u32,
    pub ends: Vec<(u8, [u32; 2])>,
}

impl TrackRec {
    pub(crate) fn port_join(&self, host: Option<&BlueprintNode>, w: usize) -> Join {
        if host.is_some() { Join::Auto } else { self.join[w] }
    }
}

impl BlueprintNode {
    pub(crate) fn fresh_ends(next: &mut u32) -> [u32; 2] {
        let pair = [*next, *next + 1];
        *next += 2;
        pair
    }

    pub(crate) fn end_id(&self, key: u8, w: usize) -> u32 {
        self.ends.iter().find(|r| r.0 == key).unwrap().1[1 - w]
    }

    pub(super) fn chainage(&self) -> f64 {
        self.s as f64 / EASE_SCALE
    }

    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.ends.iter().flat_map(|&(_, ids)| ids)
    }
}

/// A piece's tracks in slot order, plus their stored lateral records (`TrackEase`, T-5401, T-5418b: several per track).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tracks(Vec<TrackRec>, Vec<TrackEase>, bool, Vec<BlueprintNode>);

impl Default for Tracks {
    fn default() -> Self {
        Tracks::new(2)
    }
}

impl Tracks {
    pub fn blueprint_nodes(&self) -> &[BlueprintNode] {
        &self.3
    }

    pub fn set_blueprint_nodes(&mut self, mut nodes: Vec<BlueprintNode>) {
        assert!(nodes.len() <= MAX_BLUEPRINT_NODES);
        nodes.sort_by_key(|b| b.s);
        self.3 = nodes;
    }

    fn nodes_for(&self, keep: impl Fn(u8) -> bool) -> Vec<BlueprintNode> {
        let mut nodes = self.3.clone();
        for b in &mut nodes {
            b.ends.retain(|&(key, _)| keep(key));
        }
        nodes
    }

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
        Tracks((0..n).map(|k| TrackRec { key: k, way: 0, partner: partner(k), join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: false, opened: 0, off: None }).collect(), vec![], false, vec![])
    }

    /// Each slot's way (`WAY_*`) on a piece of two or more tracks: its record's, else `default_way`'s. Single track's
    /// way needs the network (`Network::slot_ways`).
    pub fn ways(&self, right_hand: bool) -> Vec<u8> {
        let n = self.0.len();
        self.0.iter().enumerate().map(|(s, t)| if t.way != 0 { t.way } else { default_way(n, s, right_hand) }).collect()
    }

    /// Each slot's running way (`WAY_*`) on a piece of two or more tracks: laid way with any exact-stop opening
    /// (`TrackRec::opened`) OR'd in, or both ways while held until Construct (`holds`).
    pub fn run_ways(&self, right_hand: bool) -> Vec<u8> {
        let n = self.0.len();
        self.0
            .iter()
            .enumerate()
            .map(|(s, t)| if self.holds(s) { WAY_AB | WAY_BA } else { (if t.way != 0 { t.way } else { default_way(n, s, right_hand) }) | t.opened })
            .collect()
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
        if n < 2 {
            if let Some(t) = self.0.first_mut() {
                t.partner = None;
                // single track holds no set flag (its mark is `way != 0`), so widening or looping it never leaks one
                t.set = false;
                t.opened = 0;
            }
            return;
        }
        let ways = self.ways(right_hand);
        // a bundle's ways are either all the running side's (0, turned by the running-side flip) or all its own
        let by_side = (0..n).all(|s| ways[s] == default_way(n, s, right_hand));
        for (t, &w) in self.0.iter_mut().zip(&ways) {
            t.way = if by_side { 0 } else { w };
            t.opened = if t.set { 0 } else { t.opened & !w & (WAY_AB | WAY_BA) };
        }
        let pair = self.pairs(&ways);
        for s in 0..n {
            self.0[s].partner = pair[s].map(|o| self.0[o].key);
        }
    }

    /// Each slot's partner's slot were the tracks running `ways`, by 01-model's rule (`repair`): a two-way track its own,
    /// a stored pair kept while it runs opposite ways, then the rest by the bracket match.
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
        let ways = self.run_ways(right_hand);
        [WAY_AB, WAY_BA].iter().any(|&w| ways.iter().filter(|&&x| x & w != 0).count() > 1)
    }

    /// Whether a piece of two or more tracks runs ways of its own (any record way set or opened; `repair` leaves them
    /// all 0 where they are the running side's). Such a piece is drawn track by track, its lines and trains each on the
    /// track its path names (T-4038), since keeping to a side would put them on the wrong track.
    pub fn own_ways(&self) -> bool {
        self.0.len() >= 2 && self.0.iter().any(|t| t.way != 0 || t.opened != 0)
    }

    /// Track `slot`'s way set to `way` (`TrackRec::way`; 0 its default) on a piece of two or more tracks, the other
    /// tracks keeping theirs: every record takes its way as laid, then `repair` (run by `set_edge`) gives them all
    /// back to the running side where they are its defaults. R55 (T-6108): a way given is the player's (`TrackRec::set`);
    /// 0 resets the track to the running side's default and clears `set`.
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
            t.set = way != 0;
            t.opened = 0;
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

    /// T-4770: each track's own way turned round (a to b and b to a swap, two-way stays), as the running side's
    /// defaults turn when it switches.
    pub fn mirror_ways(&mut self) {
        let flip = |w: u8| match w {
            1 => 2,
            2 => 1,
            w => w,
        };
        for t in &mut self.0 {
            t.way = flip(t.way);
            t.opened = flip(t.opened);
        }
    }

    /// Single track running `way` (`TrackRec::way`) with joins `join`.
    pub fn single(way: u8, join: [Join; 2]) -> Tracks {
        Tracks(vec![TrackRec { key: 0, way, partner: None, join, end: [0; 2], planned: false, held: false, set: false, opened: 0, off: None }], vec![], false, vec![])
    }

    /// A crossover stays single even when its host narrows and the two look alike.
    pub(crate) fn is_crossover(&self) -> bool {
        self.2
    }

    pub(crate) fn mark_crossover(&mut self) {
        self.2 = self.0.len() == 1;
    }

    /// T-4085: whether any track is still in the blueprint (`TrackRec::planned`).
    pub fn any_planned(&self) -> bool {
        self.0.iter().any(|t| t.planned)
    }

    /// T-4085: the same tracks with none still in the blueprint (Construct built them), so none held either.
    pub fn all_built(&self) -> Tracks {
        Tracks(self.0.iter().map(|t| TrackRec { planned: false, held: false, ..*t }).collect(), self.1.clone(), self.2, self.3.clone())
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
        Tracks(self.0.iter().map(|t| TrackRec { held: false, ..*t }).collect(), self.1.clone(), self.2, self.3.clone())
    }

    pub fn from_recs(recs: Vec<TrackRec>) -> Tracks {
        Tracks(recs, vec![], false, vec![])
    }

    /// T-5401: stored end-tapers/eases on this piece.
    pub fn eases(&self) -> &[TrackEase] {
        &self.1
    }

    /// T-5401: whether track `key` has any stored record (its profile: `lateral::ease_sum`).
    pub fn has_ease(&self, key: u8) -> bool {
        self.1.iter().any(|e| e.key == key)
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
    /// Stretch every stored lateral record from `old` m onto a reshaped piece `new` m long so both end values hold.
    pub fn rescale_eases(&mut self, old: f64, new: f64) {
        if !self.1.is_empty() && old > 1e-9 {
            let scaled = self.1.iter().filter_map(|te| te.scaled_chainage(new / old, new)).collect();
            self.set_eases(scaled);
        }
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

    /// Upper bound on any laid track's absolute offset, including stored ramps but excluding station pushes.
    pub(crate) fn reach_m(&self) -> f64 {
        let mut extra = [0.0; MAX_TRACKS];
        for ease in self.eases() {
            let [a, b] = ease.d_m();
            extra[ease.key as usize] += a.abs() + b.abs();
        }
        self.recs().iter().enumerate().map(|(s, r)| self.slot_off_m(s).abs() + extra[r.key as usize]).fold(0.0, f64::max)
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

    /// R3: these tracks with records `recs` laid beside them: `recs` holds every record here, by key and in slot order,
    /// plus new ones only before the first or after the last. Every track here keeps its place and its stored records
    /// (`offs_widened`; the ends of a track whose records were dropped are eased again in the count's shape, so it would
    /// move along its length); each new one lies a pitch beyond the one inside it. Every record's `off` is set here.
    pub fn laid_beside(&self, mut recs: Vec<TrackRec>) -> Tracks {
        let left = self.0.first().and_then(|f| recs.iter().position(|r| r.key == f.key)).unwrap_or(0);
        let offs = self.offs_widened(left, recs.len() - self.0.len() - left);
        for (r, off) in recs.iter_mut().zip(offs) {
            r.off = off;
        }
        let crossover = self.2 && recs.len() == 1;
        Tracks(recs, self.1.clone(), crossover, self.3.clone())
    }

    /// Resolve directions before slot defaults change. A single can get its way from its neighbours,
    /// while a bundle keeps its laid ways independently of temporary openings.
    pub(super) fn widening_recs(&self, net: &super::net::Network, e: u32) -> Vec<TrackRec> {
        let mut recs = self.0.clone();
        if let [single] = recs.as_mut_slice() {
            single.way = net.slot_way(e, 0);
            single.join = single.join.map(|j| if j.side().is_some() { Join::Auto } else { j });
        } else {
            for (r, way) in recs.iter_mut().zip(self.ways(net.right_hand)) {
                r.way = way;
            }
        }
        recs
    }

    pub fn widened(&self, left: usize, right: usize, net: &super::net::Network, e: u32) -> Tracks {
        let right_hand = net.right_hand;
        let (n, m) = (self.0.len(), self.0.len() + left + right);
        let mut keys = (0..MAX_TRACKS as u8).filter(|&k| self.slot_of(k).is_none());
        let mut fresh = |slot: usize| TrackRec { key: keys.next().unwrap_or(0), way: default_way(m, slot, right_hand), partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: false, opened: 0, off: None };
        let mut recs: Vec<TrackRec> = (0..left).map(&mut fresh).collect();
        recs.extend(self.widening_recs(net, e));
        recs.extend((left + n..m).map(&mut fresh));
        let mut t = self.laid_beside(recs);
        t.repair(right_hand);
        t
    }

    /// The slots nearest the centre line, leftmost and rightmost (the same slot where one is nearest): where a piece
    /// going single keeps its track (R3).
    pub fn middle(&self) -> [usize; 2] {
        let d: Vec<i32> = (0..self.0.len()).map(|s| (self.slot_off_m(s).abs() * 100.0).round() as i32).collect();
        let near = d.iter().copied().min().unwrap_or(0);
        let mut at = (0..d.len()).filter(|&s| d[s] == near);
        let l = at.next().unwrap_or(0);
        [l, at.last().unwrap_or(l)]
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
        self.0.iter().flat_map(|t| t.end).chain(self.3.iter().flat_map(BlueprintNode::ids)).max().unwrap_or(0)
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
    /// other side, keys and partners kept. It carries no stored records (flipping them needs the piece's length,
    /// `TrackEase::flipped`): callers only compare records or take them as a template.
    pub fn reversed(&self) -> Tracks {
        Tracks(
            self.0
                .iter()
                .rev()
                .map(|t| TrackRec {
                    way: if matches!(t.way, 1 | 2) { 3 - t.way } else { t.way },
                    opened: if matches!(t.opened, 1 | 2) { 3 - t.opened } else { t.opened },
                    join: [t.join[1], t.join[0]],
                    end: [t.end[1], t.end[0]],
                    off: t.off.map(|o| -o),
                    ..*t
                })
                .collect(),
            vec![],
            self.2,
            vec![],
        )
    }

    /// The track keyed `key` left alone as single track running `way` (T-3956's delete one track): its key, joins and
    /// slot offset kept (`TrackRec::off`, T-5006), no partner, and its stored records, each in its own shape (T-5418b), so
    /// it stays where it was drawn.
    pub fn keep_one(&self, key: u8, way: u8) -> Option<Tracks> {
        let slot = self.0.iter().position(|t| t.key == key)?;
        let t = &self.0[slot];
        let cm = (self.slot_off_m(slot) * 100.0).round() as i16;
        let off = (cm != 0).then_some(cm);
        let eases = self.1.iter().copied().filter(|e| e.key == key).collect();
        Some(Tracks(vec![TrackRec { way, partner: None, held: false, set: false, opened: 0, off, ..*t }], eases, self.2, self.nodes_for(|k| k == key)))
    }

    /// R3: the track in `slot` left alone as single track (a piece rebuilt single), where it lies (`keep_one`), its way
    /// unset, and its end ids cleared so the rebuild pairs its joints again (`keep_rebuild_conns` skips an end with ids).
    pub fn single_at(&self, slot: usize) -> Tracks {
        let mut t = self.keep_one(self.0[slot.min(self.0.len() - 1)].key, 0).expect("the slot's own key");
        t.0[0].end = [0; 2];
        t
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
            kept.iter().copied()
                .enumerate()
                .map(|(new_s, (old_s, r, way))| {
                    let cm = (self.slot_off_m(old_s) * 100.0).round() as i16;
                    let def = ((half - new_s as f64) * super::params::TRACK_PITCH_M * 100.0).round() as i16;
                    let off = (cm != def).then_some(cm);
                    TrackRec { way, off, ..*r }
                })
                .collect(),
            eases,
            self.2 && m == 1,
            self.nodes_for(|k| kept.iter().any(|(_, r, _)| r.key == k)),
        );
        t.repair(right_hand);
        t
    }

    /// A piece's tracks the model can hold: 1 to 16, keys under 16 and unique, ways 0 to 3; single track with no
    /// stored partner; on more tracks each partner its own track or one naming it back, and joins only `Auto`,
    /// `Loose` or `Link` (left and right are single track's).
    pub fn valid(&self) -> bool {
        let n = self.0.len();
        if n == 0 || n > MAX_TRACKS || self.0.iter().any(|t| t.key as usize >= MAX_TRACKS || t.way > 3 || t.opened > 3) {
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
        assert_eq!(Tracks::new(2).keep_one(1, 2).unwrap().recs()[0], TrackRec { key: 1, way: 2, partner: None, join: [Join::Auto; 2], end: [0; 2], planned: false, held: false, set: false, opened: 0, off: Some(-200) });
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

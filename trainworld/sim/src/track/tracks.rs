//! T-4031 (track rework stage a, notes/T-4030.md): a piece's tracks as records of their own, held on the piece
//! (`EdgeData::tracks`, `Network::edge_recs`) and read by the compile (`compile.rs`) instead of being laid out from a
//! track count. Each track has a key that names it within its piece (kept by splits, joins and undo; a load gives
//! each its slot), its way, its partner and a join at each end. Slots run from the left looking from a to b, as
//! TWT7 writes them (01-model "slot").
//!
//! A piece holds one or two tracks, and a double's tracks run one each way by the running side with each the
//! other's partner, until line paths name tracks (stage c, T-4033): a path entry `edge << 1 | dir` can name only one
//! track each way. So the ways and the left/right joins here are today's single-track ones, and what is new is a
//! track end that connects to nothing (`Join::Loose`) on any track.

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
}

impl Join {
    /// The file's code (TWT7): 0 auto, 1 left, 2 right, 3 loose.
    pub fn code(self) -> u8 {
        match self {
            Join::Auto => 0,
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
    /// to b, 2 b to a, 3 both. Always 0 on a double, whose tracks run by the running side.
    pub way: u8,
    /// The key of the track a return run takes (01-model "Partner"): on a double the other track. None on single
    /// track, where the compile pairs a two-way track with itself from its way, which may still be inferred.
    pub partner: Option<u8>,
    /// At end a and end b.
    pub join: [Join; 2],
}

/// A piece's tracks in slot order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tracks(Vec<TrackRec>);

impl Default for Tracks {
    fn default() -> Self {
        Tracks::new(2)
    }
}

impl Tracks {
    /// `n` tracks (1 or 2) with today's defaults: keys in slot order, a double's tracks each other's partner, every
    /// way unset and every join `Auto`.
    pub fn new(n: u8) -> Tracks {
        let partner = |k: u8| (n == 2).then_some(1 - k);
        Tracks((0..n).map(|k| TrackRec { key: k, way: 0, partner: partner(k), join: [Join::Auto; 2] }).collect())
    }

    /// Single track running `way` (`TrackRec::way`) with joins `join`.
    pub fn single(way: u8, join: [Join; 2]) -> Tracks {
        Tracks(vec![TrackRec { key: 0, way, partner: None, join }])
    }

    pub fn from_recs(recs: Vec<TrackRec>) -> Tracks {
        Tracks(recs)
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

    /// The same tracks with every join at `end` back to `Auto`: a piece split in two, whose halves meet at a new
    /// plain node there, where slot i carries on as slot i.
    pub fn cleared_at(&self, end: usize) -> Tracks {
        let mut t = self.clone();
        for r in &mut t.0 {
            r.join[end] = Join::Auto;
        }
        t
    }

    /// The same tracks seen from the other end (a piece walked b to a, as `unjoin_near` joins one): slots reversed,
    /// ways turned, joins' ends swapped (a join is seen looking out from its node, so its side stays), keys and partners
    /// kept.
    pub fn reversed(&self) -> Tracks {
        Tracks(
            self.0
                .iter()
                .rev()
                .map(|t| TrackRec { way: if matches!(t.way, 1 | 2) { 3 - t.way } else { t.way }, join: [t.join[1], t.join[0]], ..*t })
                .collect(),
        )
    }

    /// The track keyed `key` left alone as single track running `way` (T-3956's delete one track): its key and its
    /// joins kept, no partner.
    pub fn keep_one(&self, key: u8, way: u8) -> Option<Tracks> {
        let t = self.0.iter().find(|t| t.key == key)?;
        Some(Tracks(vec![TrackRec { way, partner: None, ..*t }]))
    }

    /// A piece's tracks the model can hold now: one or two, keys unique; a single with a way of 0 to 3, no partner;
    /// a double with no way set, each track the other's partner, joins only `Auto` or `Loose`.
    pub fn valid(&self) -> bool {
        match &self.0[..] {
            [t] => t.way <= 3 && t.partner.is_none(),
            [x, y] => {
                x.key != y.key
                    && [x, y].iter().all(|t| t.way == 0 && t.join.iter().all(|j| matches!(j, Join::Auto | Join::Loose)))
                    && x.partner == Some(y.key)
                    && y.partner == Some(x.key)
            }
            _ => false,
        }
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
    fn what_the_model_holds_now() {
        assert!(Tracks::new(1).valid() && Tracks::new(2).valid());
        let mut d = Tracks::new(2);
        d.recs_mut()[0].join[1] = Join::Left;
        assert!(!d.valid(), "a double's track joined left or right waits for stage c");
        let mut d = Tracks::new(2);
        d.recs_mut()[0].way = 1;
        assert!(!d.valid(), "a double's ways follow the running side");
        assert!(!Tracks::from_recs(vec![]).valid());
        assert_eq!(Tracks::new(2).keep_one(1, 2).unwrap().recs()[0], TrackRec { key: 1, way: 2, partner: None, join: [Join::Auto; 2] });
    }
}

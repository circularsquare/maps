//! R6 (notes/T-7617.md): where a piece's line ends beside its node, and where rails lie across a node.
//!
//! A piece's line is the drawn track, so it may end to the side of its node (`EndShift`), where the rail it meets runs.
//! Each piece has its own line and direction, so rails of two pieces are compared only as places on the node they
//! share (`NodePlace`), never by their offsets.

use super::*;
use crate::track::lateral::{ease_sum, LineOff, EASE_SCALE};

/// How far to the side of its node a piece's line ends, 0.1 mm, left positive looking a to b. A distance, not a point,
/// so it still names the same rail once the node is dragged or turned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EndShift(i32);

impl EndShift {
    pub const NONE: EndShift = EndShift(0);
    fn m(self) -> f64 {
        self.0 as f64 / EASE_SCALE
    }
}

/// Where something lies across a node, m left of it looking along the node's heading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NodePlace(f64);

impl NodePlace {
    /// Metres left of the node along its heading, to sort or match rails of that one node.
    pub fn node_left_m(self) -> f64 {
        self.0
    }
    pub fn gap(self, other: Self) -> f64 {
        self.0 - other.0
    }
}

/// `m` seen looking along a piece from a to b where `ab`, else the other way: from one to the other, either way round.
fn turn(m: f64, ab: bool) -> f64 {
    if ab { m } else { -m }
}

/// The move from a piece's line that takes a rail `by` m to the left, seen as `EdgeData::end_place_seen`.
pub(crate) fn move_seen(by: f64, ab: bool) -> LineOff {
    LineOff::left(turn(by, ab))
}

impl EdgeData {
    /// Metres left of the node at end `w` that the track in slot `slot` lies there, looking a to b where `ab`, else b to
    /// a: of a piece about to be laid, `len` m long, before any station pushes it.
    pub(crate) fn end_place_seen(&self, slot: usize, w: usize, len: f64, ab: bool) -> f64 {
        let s = if w == 0 { 0.0 } else { len };
        let off = self.tracks.slot_off_m(slot) + ease_sum(self.tracks.eases(), self.tracks.recs()[slot].key, s);
        turn(self.shift[w].m() + off.own_line_m(), ab)
    }
}

impl Network {
    /// A track's offset at node `n`'s port `j` as seen along the node's heading is `sign * off`.
    fn port_sign(&self, n: u32, j: usize) -> f64 {
        let p = self.ports_at(n);
        if (p.end[j] & 1 == 0) == (p.side[j] == 1) { 1.0 } else { -1.0 }
    }

    fn port_shift(&self, n: u32, j: usize) -> f64 {
        self.line_aside(n, self.ports_at(n).end[j])
    }

    /// Where a rail `off` from the line of the piece at port `j` lies across node `n`.
    pub(crate) fn place_of(&self, n: u32, j: usize, off: LineOff) -> NodePlace {
        NodePlace(self.port_sign(n, j) * (self.port_shift(n, j) + off.own_line_m()))
    }

    /// The offset from the line of the piece at port `j` of a rail lying at `place`.
    pub(crate) fn off_for(&self, n: u32, j: usize, place: NodePlace) -> LineOff {
        LineOff::left(self.port_sign(n, j) * place.0 - self.port_shift(n, j))
    }

    /// How far left of node `n` the line of piece end `c` ends, m looking a to b: 0 where the piece runs on through it.
    fn line_aside(&self, n: u32, c: u32) -> f64 {
        if self.end_node(c >> 1, c & 1) == n { self.edge_shift[(c >> 1) as usize][(c & 1) as usize].m() } else { 0.0 }
    }

    /// Metres to the left of `end` (a node and a piece end there; None for a point on the piece's own line) of a rail
    /// `off` from that piece's line, looking a to b along it where `ab`, else b to a.
    pub(crate) fn place_seen(&self, end: Option<(u32, u32)>, off: LineOff, ab: bool) -> f64 {
        turn(end.map_or(0.0, |(n, c)| self.line_aside(n, c)) + off.own_line_m(), ab)
    }

    /// `place_seen` looking on past piece end `c` at node `n`. It needs no sides, so it holds before the node's are
    /// derived.
    pub(crate) fn place_past(&self, n: u32, c: u32, off: LineOff) -> f64 {
        self.place_seen(Some((n, c)), off, c & 1 == 1)
    }

    /// The offset from the line of piece end `to` at node `n` of a rail `off` from the line of piece end `from`, which runs
    /// on into it there.
    pub(crate) fn off_across(&self, n: u32, from: u32, off: LineOff, to: u32) -> LineOff {
        let on = self.place_past(n, from, off);
        LineOff::left(turn(on, to & 1 == 0) - self.line_aside(n, to))
    }

    /// The points of a piece's line: its a end, its clicked corners, its b end. `moved` puts nodes somewhere else.
    pub(crate) fn line_points(&self, ends: [u32; 2], corners: &[Pi], moved: impl Fn(u32) -> Option<(f64, f64, Lv)>) -> Vec<Pi> {
        let node = |n: u32| -> Pi {
            let i = n as usize;
            let (x, y, level) = moved(n).unwrap_or((self.node_x[i], self.node_y[i], self.node_level[i]));
            Pi::new(x, y, 0.0, level)
        };
        let mut v = Vec::with_capacity(corners.len() + 2);
        v.push(node(ends[0]));
        v.extend_from_slice(corners);
        v.push(node(ends[1]));
        v
    }
}

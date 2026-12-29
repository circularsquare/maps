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
    fn left(m: f64) -> Self {
        EndShift((m * EASE_SCALE).round() as i32)
    }
    /// As a save holds it, 0.1 mm.
    pub(crate) fn to_saved(self) -> i64 {
        self.0 as i64
    }
    pub(crate) fn from_saved(v: i64) -> Option<Self> {
        i32::try_from(v).ok().map(EndShift)
    }
    /// The shifts of a piece turned around: its ends swap, and left becomes right.
    pub(crate) fn turned([a, b]: [EndShift; 2]) -> [EndShift; 2] {
        [EndShift(-b.0), EndShift(-a.0)]
    }
    /// Of the same end with its line laid `by` m further left.
    pub(crate) fn moved(self, by: f64) -> Self {
        Self::left(self.m() + by)
    }
}

/// Where a drawn stroke's line ends: beside `node`, on the middle of the rails it takes. The node itself stays private,
/// so nothing fits a stroke from it.
#[derive(Clone, Debug)]
pub(crate) struct RailEnd {
    pub x: f64,
    pub y: f64,
    pub level: Lv,
    /// The headings a stroke may leave on; none on open ground.
    pub dirs: Vec<f64>,
    node: (f64, f64),
    /// Metres left of the node looking out along the stroke.
    aside: f64,
}

impl RailEnd {
    /// An end `aside` m left of node (x, y), looking out along the one of `dirs` nearer to `toward`. With no `dirs` (open
    /// ground) it is the node: the stroke's own tracks lie around it.
    pub fn of_rails((x, y): (f64, f64), level: Lv, dirs: &[f64], aside: f64, toward: (f64, f64), scaled: bool) -> Self {
        let mut end = RailEnd { x, y, level, dirs: dirs.to_vec(), node: (x, y), aside: 0.0 };
        if let Some(dir) = end.nearer_dir(toward).filter(|_| aside != 0.0) {
            let k = aside * if scaled { frame::merc_k(y) } else { 1.0 };
            (end.x, end.y, end.aside) = (x - dir.sin() * k, y + dir.cos() * k, aside);
            // The other heading would put the same distance on the far side of the node.
            end.dirs = vec![dir];
        }
        end
    }

    /// End `w` of a piece's line, its node at `at`, leaving there on heading `dir`.
    pub fn of_end(at: (f64, f64), level: Lv, dir: f64, shift: EndShift, w: u32, scaled: bool) -> Self {
        Self::of_rails(at, level, &[dir], turn(shift.m(), w == 0), at, scaled)
    }

    /// Whether it lies off its node.
    pub fn is_aside(&self) -> bool {
        self.aside != 0.0
    }

    /// Of the headings a stroke may leave on, the one nearer to `toward`.
    pub fn nearer_dir(&self, toward: (f64, f64)) -> Option<f64> {
        let want = (toward.1 - self.y).atan2(toward.0 - self.x);
        self.dirs.iter().copied().min_by(|a, b| geom::wrap(a - want).abs().total_cmp(&geom::wrap(b - want).abs()))
    }

    /// The shifts to store on the ends of a stroke from `a` to `b`, and its points through `corners` as `line_points`
    /// will build them from those.
    pub fn line(a: &Self, b: &Self, corners: &[Pi], scaled: bool) -> ([EndShift; 2], Vec<Pi>) {
        let shift = [EndShift::left(a.aside), EndShift::left(-b.aside)];
        let at = |e: &Self| Pi::new(e.node.0, e.node.1, 0.0, e.level);
        let mut v = Vec::with_capacity(corners.len() + 2);
        v.push(at(a));
        v.extend_from_slice(corners);
        v.push(at(b));
        let mut moved = geom::corners(&v);
        shift_ends(&mut moved, shift, scaled);
        for (p, c) in v.iter_mut().zip(moved) {
            (p.x, p.y) = (c.x, c.y);
        }
        (shift, v)
    }
}

/// Whether the crossing `kind` of lines `a` and `b`, which share the node at `a`'s end `w`, at chainage `s` of `a` is that
/// junction's own, whose moves count it already: on one level, and the lines only part there (`parts_across`).
pub(crate) fn junctions_own(kind: CrossKind, a: &[geom::Piece], w: usize, s: f64, b: &[geom::Piece]) -> bool {
    matches!(kind, CrossKind::Flat(_)) && parts_across(a, w, s, b)
}

/// Whether lines `a` and `b`, crossing at chainage `s` of `a`, only part there from the node at `a`'s end `w`, whatever
/// their heights. Their ends lie apart, so a branch off the far rail crosses the other line as it leaves, never farther
/// from it on the way than where it left. The node can't tell this alone: a branch that swings away and comes back over
/// the line crosses it for real.
pub(crate) fn parts_across(a: &[geom::Piece], w: usize, s: f64, b: &[geom::Piece]) -> bool {
    let from = if w == 0 { 0.0 } else { a.last().map_or(0.0, |p| p.s0 + p.len) };
    let apart = |t: f64| {
        let (x, y, _) = geom::pos_at(a, from + (s - from) * t);
        geom::project(b, x, y).1
    };
    let left = apart(0.0);
    left > 1e-3 && (1..8).all(|i| apart(i as f64 / 8.0) <= 1.02 * left)
}

/// The unit vector of a leg that starts `d` to the left of the point `v` is measured from and ends at `v`.
fn leg_dir(v: (f64, f64), d: f64) -> Option<(f64, f64)> {
    let l2 = v.0 * v.0 + v.1 * v.1;
    let t2 = l2 - d * d;
    if t2 <= 1e-12 {
        return None;
    }
    let t = t2.sqrt();
    Some(((v.0 * t + v.1 * d) / l2, (v.1 * t - v.0 * d) / l2))
}

/// A joint partway along a straight from a point of one piece to a point of the next (`Network::straight_joint`), plane
/// units.
pub(crate) struct StraightJoint {
    /// How far along the straight it lies, 0 to 1.
    t: f64,
    /// How far left the second piece's line runs of the first's.
    step: f64,
    /// How far left of the node the first piece's line ends.
    aside: f64,
}

impl StraightJoint {
    /// The heading of the straight from `near` on the first piece's line to `far` on the second's, and its length.
    fn leg(near: (f64, f64), far: (f64, f64), step: f64) -> Option<((f64, f64), f64)> {
        let v = (far.0 - near.0, far.1 - near.1);
        let u = leg_dir(v, step)?;
        Some((u, v.0 * u.0 + v.1 * u.1))
    }

    /// Where the node goes for the joint to lie as far along the straight from `near` to `far`.
    pub fn node_at(&self, near: (f64, f64), far: (f64, f64)) -> Option<(f64, f64)> {
        let (u, l) = Self::leg(near, far, self.step)?;
        Some((near.0 + u.0 * self.t * l + u.1 * self.aside, near.1 + u.1 * self.t * l - u.0 * self.aside))
    }
}

/// Move the first and last of `v` (at their nodes) aside by `shift`, each to the straight through the corner next to it
/// that passes the node there. A leg too short for that gets no length, which the fit refuses.
fn shift_ends(v: &mut [Corner], shift: [EndShift; 2], scaled: bool) {
    if shift == [EndShift::NONE; 2] {
        return;
    }
    let last = v.len() - 1;
    let k = |p: &Corner| if scaled { frame::merc_k(p.y) } else { 1.0 };
    let near = |x: f64, by: f64| if scaled { frame::near_x(x, by) } else { x };
    let d = [shift[0].m() * k(&v[0]), shift[1].m() * k(&v[last])];
    let (a, b) = (v[0], v[last]);
    let aside = |p: &mut Corner, u: (f64, f64), d: f64| {
        p.x -= u.1 * d;
        p.y += u.0 * d;
    };
    if last == 1 {
        match leg_dir((near(b.x, a.x) - a.x, b.y - a.y), d[0] - d[1]) {
            Some(u) => {
                aside(&mut v[0], u, d[0]);
                aside(&mut v[1], u, d[1]);
            }
            None => (v[1].x, v[1].y) = (a.x, a.y),
        }
        return;
    }
    if d[0] != 0.0 {
        let c = v[1];
        match leg_dir((near(c.x, a.x) - a.x, c.y - a.y), d[0]) {
            Some(u) => aside(&mut v[0], u, d[0]),
            None => (v[0].x, v[0].y) = (c.x, c.y),
        }
    }
    if d[1] != 0.0 {
        let c = v[last - 1];
        // The leg runs from the corner to the node, so seen from the node the corner lies back along it.
        match leg_dir((near(c.x, b.x) - b.x, c.y - b.y), -d[1]) {
            Some(u) => aside(&mut v[last], (-u.0, -u.1), d[1]),
            None => (v[last].x, v[last].y) = (c.x, c.y),
        }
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

    /// How far left of the line of piece end `c` the line of piece end `o`, which it runs on into at node `n`, starts, m
    /// looking on past the node; 0 where they meet. The rails run on across it, so a walk along them carries it.
    pub(crate) fn line_step(&self, n: u32, c: u32, o: u32) -> f64 {
        let step = -self.place_past(n, o, LineOff::ZERO) - self.place_past(n, c, LineOff::ZERO);
        if step.abs() < 1e-3 { 0.0 } else { step }
    }

    /// How far left of the first piece's line each of `chain`'s runs, m looking along it: pieces that run on into each
    /// other, each with whether the chain runs a to b along it.
    pub(crate) fn line_asides(&self, chain: impl Iterator<Item = (u32, bool)>) -> Vec<f64> {
        let (mut aside, mut before) = (0.0, None);
        chain
            .map(|(e, fwd)| {
                if let Some((p, on)) = before.replace((e, fwd)).filter(|b: &(u32, bool)| b.0 != e) {
                    aside += self.line_step(self.end_node(p, u32::from(on)), p << 1 | u32::from(on), e << 1 | u32::from(!fwd));
                }
                aside
            })
            .collect()
    }

    /// The joint at node `n` where piece end `c` runs on into `o`, on the straight from `near` on `c`'s piece to `far` on
    /// `o`'s; None where it lies off that.
    pub(crate) fn straight_joint(&self, n: u32, c: u32, o: u32, near: (f64, f64), far: (f64, f64)) -> Option<StraightJoint> {
        let k = self.k_at(self.node_y[n as usize]);
        let step = self.line_step(n, c, o) * k;
        let (u, l) = StraightJoint::leg(near, far, step).filter(|l| l.1 >= 1.0)?;
        let (x, y) = self.line_end(c >> 1, (c & 1) as usize);
        let (x, y) = (x - near.0, y - near.1);
        let t = (x * u.0 + y * u.1) / l;
        (t > 0.0 && t < 1.0 && (x * u.1 - y * u.0).abs() < 0.05)
            .then(|| StraightJoint { t, step, aside: self.place_past(n, c, LineOff::ZERO) * k })
    }

    /// Whether each rail of the piece at end `o` lies where the one in its slot of `t`, tracks of the piece at end `c`,
    /// does across node `n`, before any station moves them.
    pub(crate) fn rails_run_on(&self, n: u32, c: u32, t: &Tracks, o: u32) -> bool {
        let (ot, k) = (&self.edge_recs[(o >> 1) as usize], t.n() as usize);
        // (pieces meeting at the same end face each other)
        let slot = |s: usize| if c & 1 == o & 1 { k - 1 - s } else { s };
        ot.n() as usize == k && (0..k).all(|s| self.off_across(n, o, ot.slot_off_m(slot(s)), c).gap(t.slot_off_m(s)).abs() < 0.006)
    }

    /// The shift at piece end `c` of a line laid along the piece from node `n`, or to it, looking a to b along the piece
    /// where `ab`: none where `n` is a cut partway along the piece.
    pub(crate) fn shift_along(&self, n: u32, c: u32, ab: bool) -> EndShift {
        EndShift::left(turn(self.line_aside(n, c), ab))
    }

    /// Where the line of piece `e` ends at its end `w`.
    pub(crate) fn line_end(&self, e: u32, w: usize) -> (f64, f64) {
        let v = self.edge_vertices(e);
        let p = v[if w == 0 { 0 } else { v.len() - 1 }];
        (p.x, p.y)
    }

    /// The points of a piece's line: its a end, its clicked corners, its b end. `moved` puts nodes somewhere else.
    pub(crate) fn line_points(&self, ends: [u32; 2], shift: [EndShift; 2], corners: &[Corner], moved: impl Fn(u32) -> Option<(f64, f64)>) -> Vec<Corner> {
        let node = |n: u32| -> Corner {
            let i = n as usize;
            let (x, y) = moved(n).unwrap_or((self.node_x[i], self.node_y[i]));
            Corner::new(x, y, 0.0)
        };
        let mut v = Vec::with_capacity(corners.len() + 2);
        v.push(node(ends[0]));
        v.extend_from_slice(corners);
        v.push(node(ends[1]));
        shift_ends(&mut v, shift, self.frame.scaled());
        v
    }
}

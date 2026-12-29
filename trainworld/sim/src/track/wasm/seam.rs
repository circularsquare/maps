//! T-4248: positions coming in from the page, and the seam (`Network::seam`) making room for them.

use super::*;
use crate::track::frame::{self, seam_open, WORLD_W};
use crate::track::net::seam::{SEAM_GAP, SEAM_REACH};

/// The x of each of `rows` of `wide` numbers, at `at`.
pub(super) fn xs_of(rows: &[f64], wide: usize, at: usize) -> Vec<f64> {
    rows.chunks_exact(wide).map(|r| r[at]).collect()
}

/// `xs` of a ring, back to its first.
pub(super) fn ring(mut xs: Vec<f64>) -> Vec<f64> {
    xs.extend(xs.first().copied());
    xs
}

#[wasm_bindgen]
impl TrackApi {
    /// `frame::put_first_seam`, for a developer: before a game is made or loaded.
    pub fn put_first_seam(lon: f64) {
        frame::put_first_seam(lon);
    }

    /// The longitude the network is cut at (`Network::seam`), -180 to 180: every x given out lies in the world's width east
    /// of it, but a ferry's points and a port's berth, which run on.
    pub fn seam_lon(&self) -> f64 {
        let at = self.w.net.seam;
        if at == frame::SEAM_180 { -180.0 } else { (at / frame::EARTH_R).to_degrees() }
    }
}

impl TrackApi {
    /// `Network::take`.
    pub(super) fn home(&self, x: f64) -> f64 {
        self.w.net.take(x)
    }

    /// Rows of `wide` numbers with the x of each, at `at`, homed.
    pub(super) fn home_rows(&self, rows: &[f64], wide: usize, at: usize) -> Vec<f64> {
        rows.iter().enumerate().map(|(i, &v)| if i % wide == at { self.home(v) } else { v }).collect()
    }

    /// The xs of a route from one of its two `ends` through its corners' `xs` to the other; an end at a node is where that is.
    pub(super) fn route_xs(&self, ends: &[f64], xs: &[f64]) -> Vec<f64> {
        let net = &self.w.net;
        let end = |r: &[f64]| if r[0] == 1.0 && net.node_ok(r[1] as u32) { net.node_x[r[1] as usize] } else { r[2] };
        let mut ends = ends.chunks_exact(5).map(end);
        ends.next().into_iter().chain(xs.iter().copied()).chain(ends).collect()
    }

    /// The xs of piece `e` with its corners at `xs`.
    pub(super) fn piece_xs(&self, e: u32, xs: &[f64]) -> Vec<f64> {
        let net = &self.w.net;
        if !net.edge_ok(e) {
            return xs.to_vec();
        }
        let end = |ends: &[u32]| net.node_x[ends[e as usize] as usize];
        [end(&net.edge_a)].into_iter().chain(xs.iter().copied()).chain([end(&net.edge_b)]).collect()
    }

    /// A line in longitude and latitude on the plane, in one run from its homed start.
    pub(super) fn plane_line(&self, lonlat: &[f64]) -> Vec<(f64, f64)> {
        let f = self.w.net.frame();
        let mut line: Vec<(f64, f64)> = lonlat.chunks_exact(2).map(|p| f.from_lonlat(p[0], p[1])).collect();
        if let (true, Some(first)) = (f.scaled(), line.first_mut()) {
            first.0 = self.w.net.home(first.0);
            for i in 1..line.len() {
                line[i].0 = frame::near_x(line[i].0, line[i - 1].0);
            }
        }
        line
    }

    /// Every call from the page that puts something at a place starts here, giving the xs of what it puts there in
    /// order (any copy of each) and itself with them homed. It is answered by that, once the seam is out of the way, and
    /// again if what it makes of them crosses the seam still (a loop, a flyover, the pieces at a moved node). None inside
    /// such an answer, where the call goes on as written, and in the game while the seam stays at 180.
    pub(super) fn entered<R>(&mut self, xs: &[f64], homed: impl Fn(&mut Self) -> R) -> Option<R> {
        if !seam_open() || self.entering || !self.w.net.frame().scaled() {
            return None;
        }
        self.entering = true;
        self.make_room(xs);
        let mut r = homed(self);
        // (each time round clears one more stretch the thing reaches into)
        for _ in 0..3 {
            let Some(past) = self.refused_past_seam() else { break };
            if !self.make_room(&past) {
                break;
            }
            r = homed(self);
        }
        self.entering = false;
        Some(r)
    }

    /// Where the last refusal's track ran over the seam: from just inside it to how far past it.
    fn refused_past_seam(&self) -> Option<[f64; 2]> {
        let from = self.w.net.seam;
        self.issues.iter().find_map(|i| match *i {
            Issue::OutsideWorld { x, y } if frame::merc_inside(y) && x.is_finite() => {
                if x < from { Some([from + 1.0, x]) } else if x >= from + WORLD_W { Some([from + WORLD_W - 1.0, x]) } else { None }
            }
            _ => None,
        })
    }

    /// Move the seam out of the way of something reaching over `xs`, in order: when that crosses it, or has something of
    /// the network within `SEAM_REACH` of it on the seam's other side, which the tools would measure to. Whether it moved;
    /// it stays where the network leaves no gap.
    fn make_room(&mut self, xs: &[f64]) -> bool {
        let Some(span) = frame::span(xs.iter().copied().filter(|x| x.is_finite())) else { return false };
        self.make_room_for(vec![span])
    }

    fn make_room_for(&mut self, spans: Vec<[f64; 2]>) -> bool {
        let net = &self.w.net;
        // how far `b` lies past the seam's place, going east from it, and whether it goes on over it
        let west = |b: &[f64; 2]| net.home(b[0]) - net.seam;
        let over = |b: &[f64; 2]| west(b) + (b[1] - b[0]) >= WORLD_W;
        let crosses = spans.iter().any(over);
        let near = |b: &[f64; 2]| west(b) < SEAM_REACH || west(b) + (b[1] - b[0]) > WORLD_W - SEAM_REACH;
        if !crosses && !spans.iter().any(near) {
            return false;
        }
        let mut all = net.spans();
        if !crosses {
            // the nearest of the network and of `spans` on each side of the seam, metres from it
            let edges = |v: &[[f64; 2]]| v.iter().fold([f64::INFINITY; 2], |m, b| [m[0].min(west(b)), m[1].min(WORLD_W - west(b) - (b[1] - b[0]))]);
            let (there, new) = (edges(&all), edges(&spans));
            if (there[0] + new[1]).min(there[1] + new[0]) > SEAM_REACH {
                return false;
            }
        }
        all.extend(spans);
        let Some((seam, wide)) = Network::widest_gap(&all) else { return false };
        // (the seam may lie in the widest gap already, which is narrow only when the world is nearly full)
        if wide < SEAM_GAP || seam == net.seam {
            return false;
        }
        self.move_seam(seam);
        true
    }

    /// Room for what `op` puts back or lays, before it does.
    pub(super) fn make_room_for_op(&mut self, op: &Op) {
        if seam_open() && !self.entering && self.w.net.frame().scaled() {
            let spans = self.w.net.op_spans(op);
            self.make_room_for(spans);
        }
    }

    /// Cut the network's plane at `seam` instead (`frame::seam_open`): the same network and the same trains, its points
    /// in the range from there.
    pub(crate) fn move_seam(&mut self, seam: f64) {
        self.pay_owed();
        self.w.move_seam(seam);
        // what the page set for its next call
        for p in self.route_street.iter_mut() {
            p.0 = self.w.net.home(p.0);
        }
        if let Some(p) = &mut self.station_one {
            p[0] = self.w.net.home(p[0]);
        }
        #[cfg(test)]
        if let Some(p) = &mut self.test_join {
            (p[0], p[2]) = (self.w.net.home(p[0]), self.w.net.home(p[2]));
        }
        // the preview lines of a crossover on offer, and the edits it holds, are where the network was
        self.crossover_offer.take_if(|o| matches!(o, super::crossovers::OfferState::Ready(_)));
        self.touched.everything();
        self.kept.everything();
    }
}

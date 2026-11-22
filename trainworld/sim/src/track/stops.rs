//! Stop points (T-3959, track rework stage 4a1; notes/T-3444-design/01-model.md "Stop point"): where a train stops on
//! one track at one station, derived from the station's platforms (`net::Platform`), never placed. A platform lies at
//! its station's node, the stop point's derived stop node: at a node with ports, centred on it; at an anchor (T-4035,
//! a station off the track) on its piece's tracks, the compile cutting them there. A train arriving there stops at
//! the platform beside the track it runs on: where the platforms name their tracks (`PlatformAt`), the one on its
//! track; else on double track at a through node the platform on its side of the node's axis, on single track or at a
//! track end or junction any platform the station has. Capacity's platform tracks, the turn places and which stops a
//! run passes on another track (T-3332) all read it. Derived on each ask from the platform records rather than kept:
//! they change with an edit before the network is derived again.

use super::capacity::active_node_tracks;
use super::compile::TrackId;
use super::derived::DEntry;
use super::net::{path_dir, path_edge, Network};

/// `Network::stop_nodes`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StopNodes {
    pub nodes: Vec<u32>,
    pub at: Vec<usize>,
    pub arr: Vec<u32>,
}

/// A stop point: the platform a train stops at, and the key of its track at the stop node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopPoint {
    /// The platform's id (`Network::station_platforms`).
    pub platform: u32,
    /// Its track at the node as capacity keys platform tracks: 0 where the node has one constructed track (a single
    /// track's one platform track, both ways); else where the platforms name their tracks the track's slot
    /// (`axis_slot`), else the side of the node trains arrive from.
    pub key: u8,
}

impl Network {
    /// The stop point a train arriving at node `n` from its side `side_in` on track `t` stops at; None where no
    /// platform there serves its track (the other track of a one-track station, T-3332; a track with no platform at
    /// a station whose platforms name their tracks) or the node has no station.
    pub fn stop_point(&self, n: u32, side_in: u8, t: TrackId) -> Option<StopPoint> {
        if self.platform_len(n) == 0 {
            return None;
        }
        let one = active_node_tracks(self, n) == 1;
        if self.by_track(n) {
            let platform = self.platform_on(n, t)?;
            let key = if one { 0 } else { self.axis_slot(n, t)? };
            return Some(StopPoint { platform, key });
        }
        let [along, against] = self.station_platforms(n);
        let beside = self.node_tracks(n) >= 2 && self.node_ports[n as usize].n == 2;
        let platform = if !beside {
            if along.is_some() { 2 * n } else { 2 * n + 1 }
        } else if (side_in == 0) == self.axis_along_heading(n) {
            along.map(|_| 2 * n)?
        } else {
            against.map(|_| 2 * n + 1)?
        };
        let key = if one { 0 } else { side_in };
        Some(StopPoint { platform, key })
    }

    /// T-4035: a piece path's nodes (`path_nodes`) with the anchors its pieces are cut at put in, in running order:
    /// the nodes, each piece node's place among them (`at`, `path.len() + 1`), and per node after the first the piece
    /// entry arriving there (`arr`, for `match_run`'s path). So a line stops at an anchor its path runs through.
    pub fn stop_nodes(&self, path: &[u32]) -> StopNodes {
        let mut sn = StopNodes::default();
        let Some(&p0) = path.first() else { return sn };
        sn.nodes.push(self.path_nodes(p0).0);
        sn.at.push(0);
        for &p in path {
            let mut inner: Vec<u32> = self.anchors_on(path_edge(p)).collect();
            if path_dir(p) == 1 {
                inner.reverse();
            }
            for n in inner {
                sn.nodes.push(n);
                sn.arr.push(p);
            }
            sn.nodes.push(self.path_nodes(p).1);
            sn.arr.push(p);
            sn.at.push(sn.nodes.len() - 1);
        }
        sn
    }

    /// A stop of `stops` is an anchor (T-4035): stops are then matched on `stop_nodes`.
    pub fn stops_at_anchors(&self, stops: &[u32]) -> bool {
        !self.dedges_empty() && stops.iter().any(|&s| self.anchor_of(s).is_some())
    }

    /// T-4035: `run_passes` on a run's derived entries (`segs`, `stop_idx` into its nodes, anchors among them): per
    /// stop whether its trains pass it on a track with no platform there.
    pub fn d_run_passes(&self, segs: &[DEntry], nodes: &[u32], stop_idx: &[u32], circle: bool) -> Vec<bool> {
        stop_idx.iter().map(|&k| {
            let k = k as usize;
            let n = nodes[k];
            if self.one_side(n).is_none() && !self.by_track(n) {
                return false;
            }
            let (side, x) = if k > 0 {
                (self.d_arrive_side(segs[k - 1]), segs[k - 1])
            } else if circle {
                (segs.last().and_then(|&x| self.d_arrive_side(x)), *segs.last().unwrap())
            } else {
                let p = self.d_pentry(segs[0]);
                (self.port_side(path_edge(p), path_dir(p)), segs[0])
            };
            // (at a cut no side: an anchor's platforms name their tracks)
            let side = if self.d_inner_to(x) || (k == 0 && self.anchor_of(n).is_some()) { Some(0) } else { side };
            side.and_then(|s| self.stop_point(n, s, self.d_track(x.edge()))).is_none()
        }).collect()
    }

    /// The tracks node `n`'s platforms serve, constructed: 0 with no station, 1 at a one-track station, one per
    /// platform where they name their tracks, else the node's constructed tracks (a station on single track has one,
    /// its passing loop drawn, not yet track).
    pub fn platform_tracks(&self, n: u32) -> u8 {
        if self.platform_len(n) == 0 {
            0
        } else if self.by_track(n) {
            self.station_tracks(n).min(active_node_tracks(self, n))
        } else if self.one_track(n) {
            1
        } else {
            active_node_tracks(self, n)
        }
    }
}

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
use super::net::{Network, PathEntry, PlatformId};

/// `Network::stop_nodes_for`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StopNodes {
    pub nodes: Vec<u32>,
    pub at: Vec<usize>,
    /// Per node after the first, the path entry arriving there: `arr[j]` also leaves node `j`.
    pub arr: Vec<PathEntry>,
    pub off: Vec<f64>,
    /// The stops it was made for: a reversal at the end of a shunt's track is a shunt only at none of them (`shunt_at`).
    pub stops: Vec<u32>,
}

impl StopNodes {
    /// The path from node `j` on starts at this entry.
    pub fn path_from(&self, j: usize) -> usize {
        j
    }
    /// The path up to node `j` ends before this entry.
    pub fn path_to(&self, j: usize) -> usize {
        j
    }
}

/// A stop point: the platform a train stops at, and the key of its track at the stop node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopPoint {
    /// The platform's id (`Network::node_platforms`).
    pub platform: PlatformId,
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
        self.stop_point_as(n, side_in, t, false)
    }

    /// `stop_point`, with `built_only` skipping platforms still in the blueprint (`face_blueprint`, T-5066) so running
    /// trains pass them without stopping until Construct.
    pub fn stop_point_as(&self, n: u32, side_in: u8, t: TrackId, built_only: bool) -> Option<StopPoint> {
        if self.platform_len(n) == 0 {
            return None;
        }
        let one = active_node_tracks(self, n) == 1;
        if self.by_track(n) {
            let platform = self.platform_on_as(n, t, built_only)?;
            let key = if one { 0 } else { self.axis_slot(n, t)? };
            return Some(StopPoint { platform, key });
        }
        let [along, against] = self.axis_platform_ids(n);
        let beside = self.node_tracks(n) >= 2 && self.node_ports[n as usize].n == 2;
        let platform = if !beside {
            along.or(against)?
        } else if (side_in == 0) == self.axis_along_heading(n) {
            along?
        } else {
            against?
        };
        let key = if one { 0 } else { side_in };
        Some(StopPoint { platform, key })
    }

    /// A path's nodes (`path_nodes`, so every station it passes, an anchor too, T-4037), as `match_run` and the stop
    /// tools read them: the nodes, each node's place (`at`, the same), per node after the first the path entry
    /// arriving there (`arr`), and each node's distance along the path from the first, m (`off`).
    pub fn stop_nodes_for(&self, path: &[PathEntry], stops: &[u32]) -> StopNodes {
        let mut sn = StopNodes { stops: stops.to_vec(), ..Default::default() };
        let Some(&p0) = path.first() else { return sn };
        sn.nodes.push(self.path_nodes(p0).0);
        sn.at.push(0);
        sn.off.push(0.0);
        for &p in path {
            sn.nodes.push(self.path_nodes(p).1);
            sn.arr.push(p);
            sn.off.push(sn.off[sn.off.len() - 1] + self.entry_len(p));
            sn.at.push(sn.nodes.len() - 1);
        }
        sn
    }

    /// `stop_reversals` of `path` as places in its stop nodes `sn` (`stop_nodes_for`).
    pub fn stop_turns(&self, sn: &StopNodes, path: &[PathEntry]) -> Vec<usize> {
        self.stop_reversals(&sn.stops, path).into_iter().map(|k| sn.at[k]).collect()
    }

    /// `path_reversals` of `path` as places in its stop nodes `sn`.
    pub fn path_turns(&self, sn: &StopNodes, path: &[PathEntry]) -> Vec<usize> {
        self.path_reversals(path).into_iter().map(|k| sn.at[k]).collect()
    }

    /// The tracks node `n`'s platforms serve, constructed: 0 with no station, 1 at a one-track station, one per
    /// platform where they name their tracks, else the node's constructed tracks (a station on single track has one,
    /// its passing loop drawn, not yet track).
    pub fn platform_tracks(&self, n: u32) -> u8 {
        if self.platform_len(n) == 0 {
            0
        } else if self.by_track(n) {
            self.platform_tracks_now(n).min(active_node_tracks(self, n))
        } else if self.one_track(n) {
            1
        } else {
            active_node_tracks(self, n)
        }
    }
}

//! Stop points (T-3959, track rework stage 4a1; notes/T-3444-design/01-model.md "Stop point"): where a train stops on
//! one track at one station, derived from the station's platforms (`net::Platform`), never placed. In this stage every
//! platform lies on its station's node, so that node is the stop point's derived stop node, and a train arriving there
//! stops at the platform beside the track it runs on: on double track at a through node the platform on its side of
//! the node's axis, on single track or at a track end or junction any platform the station has. Capacity's platform
//! tracks, the turn places and which stops a run passes on the other track (T-3332) all read it. Derived on each ask
//! from the two platform records rather than kept: they change with an edit before the network is derived again.

use super::capacity::active_node_tracks;
use super::net::Network;

/// A stop point: the platform a train stops at, and the key of its track at the stop node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopPoint {
    /// The platform's id (`Network::station_platforms`).
    pub platform: u32,
    /// Its track at the node as capacity keys platform tracks: 0 where the node has one constructed track (a single
    /// track's one platform track, both ways), else the side of the node trains arrive from.
    pub key: u8,
}

impl Network {
    /// The stop point a train arriving at node `n` from its side `side_in` stops at; None where no platform there
    /// serves its track (the other track of a one-track station, T-3332) or the node has no station.
    pub fn stop_point(&self, n: u32, side_in: u8) -> Option<StopPoint> {
        if self.platform_len(n) == 0 {
            return None;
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
        let key = if active_node_tracks(self, n) == 1 { 0 } else { side_in };
        Some(StopPoint { platform, key })
    }

    /// The tracks node `n`'s platforms serve, constructed: 0 with no station, 1 at a one-track station, else the
    /// node's constructed tracks (a station on single track has one, its passing loop drawn, not yet track).
    pub fn platform_tracks(&self, n: u32) -> u8 {
        if self.platform_len(n) == 0 {
            0
        } else if self.one_track(n) {
            1
        } else {
            active_node_tracks(self, n)
        }
    }
}

use super::net::Network;

/// A single joining either end can chain two wrong-way stubs without taking either crossover.
pub(super) fn turn_step_clear(net: &Network, e: u32, w: u32, slot: usize, (o, which, s): (u32, usize, usize)) -> bool {
    let ours = [(e << 1 | w, slot), (o << 1 | which as u32, s)];
    let ports = &net.node_ports[net.end_node(e, w) as usize];
    !ports.ends().iter().any(|&c| net.edge_tracks[(c >> 1) as usize] == 1 && net.linked_ends(c, 0).iter().any(|x| ours.contains(x)))
}

#[cfg(feature = "track-api")]
pub(super) mod placement {
    use super::{turn_step_clear, Network};
    use crate::track::net::{path_edge, path_key, PathEntry};

    /// Step a pair of tracks `slots` of piece `e` across end `w` via `Network::track_on_past_crossover`, succeeding when
    /// both tracks continue onto the same piece and end.
    pub(in crate::track) fn pair_on(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
        let (oe0, ow0, s0) = net.track_on_past_crossover(e, w as usize, slots[0])?;
        let (oe1, ow1, s1) = net.track_on_past_crossover(e, w as usize, slots[1])?;
        (oe0 == oe1 && ow0 == ow1).then_some((oe0, ow0 as u32, [s0, s1]))
    }

    #[derive(Clone, Copy)]
    pub(in crate::track) enum Walk<'a> { Throat, PastMerge, PastJunction(&'a [PathEntry]) }

    fn connected_pair(
        net: &Network, e: u32, w: u32, slots: [usize; 2], keep: impl Fn(u32, usize) -> bool,
    ) -> Option<(u32, u32, [usize; 2])> {
        let [a, b] = slots.map(|s| {
            let mut targets = net.tracks_into(e, w as usize, s);
            targets.retain(|&target| keep(target.0, target.2) && turn_step_clear(net, e, w, s, target));
            targets
        });
        let (&[(ea, wa, sa)], &[(eb, wb, sb)]) = (a.as_slice(), b.as_slice()) else { return None };
        (ea == eb && wa == wb && sa != sb).then_some((ea, wa as u32, [sa, sb]))
    }

    fn pair_past_merge(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
        if let Some(pair) = pair_on(net, e, w, slots) {
            return Some(pair);
        }
        let (o, _) = net.plain_joint_other(net.end_node(e, w), e)?;
        if net.edge_tracks[o as usize] >= net.edge_tracks[e as usize] {
            return None;
        }
        connected_pair(net, e, w, slots, |_, _| true)
    }

    fn pair_past_junction(net: &Network, e: u32, w: u32, slots: [usize; 2], line: &[PathEntry]) -> Option<(u32, u32, [usize; 2])> {
        pair_past_merge(net, e, w, slots).or_else(|| {
            let n = net.end_node(e, w);
            let junction = net.node_ports[n as usize].n >= 3;
            let fan = net.plain_joint_other(n, e).is_some_and(|(o, _)| net.edge_tracks[o as usize] > net.edge_tracks[e as usize]);
            if !junction && !fan {
                return None;
            }
            // A fan can offer two tracks on the same piece for each platform track.
            connected_pair(net, e, w, slots, |o, slot| {
                let key = net.edge_recs[o as usize].recs()[slot].key;
                line.iter().any(|&p| (path_edge(p), path_key(p)) == (o, key))
            })
        })
    }

    impl Walk<'_> {
        pub(in crate::track) fn step(self, net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
            match self {
                Walk::Throat => pair_on(net, e, w, slots),
                Walk::PastMerge => pair_past_merge(net, e, w, slots),
                Walk::PastJunction(line) => pair_past_junction(net, e, w, slots, line),
            }
        }
    }
}

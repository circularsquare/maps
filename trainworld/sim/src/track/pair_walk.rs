use super::net::Network;

/// A hand link bounds the walk even when it cannot start a turn. Storing an Auto pair
/// must only block the walk where it could chain two wrong-way stubs.
pub(super) fn turn_step_clear(net: &Network, e: u32, w: u32, slot: usize, (o, which, s): (u32, usize, usize)) -> bool {
    let ours = [(e << 1 | w, slot), (o << 1 | which as u32, s)];
    let ports = &net.node_ports[net.end_node(e, w) as usize];
    !ports.ends().iter().any(|&c| {
        let single = c >> 1;
        let mut slots = net.line_slots(single, false);
        single != e && slots.len() == 1 && slots.any(|i| {
            let w = c & 1;
            let links = if net.edge_recs[single as usize].recs()[i].join[w as usize].is_link() {
                net.linked_ends(c, i)
            } else {
                net.stub_links(single, w, i, single == o && net.stub_crossover(single, i))
            };
            links.iter().any(|x| ours.contains(x))
        })
    })
}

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
    pub(in crate::track) enum Walk<'a> { Throat, PastMerge, PastJunction(Option<&'a [PathEntry]>) }

    fn connected_pair(
        net: &Network, e: u32, w: u32, slots: [usize; 2], keep: impl Fn(u32, usize, &[(u32, usize, usize)]) -> bool,
    ) -> Option<(u32, u32, [usize; 2])> {
        let [mut a, mut b] = slots.map(|s| {
            let mut targets = net.tracks_into(e, w as usize, s);
            targets.retain(|&target| turn_step_clear(net, e, w, s, target));
            targets
        });
        a.retain(|&(o, _, s)| keep(o, s, &b));
        b.retain(|&(o, _, s)| keep(o, s, &a));
        let (&[(ea, wa, sa)], &[(eb, wb, sb)]) = (a.as_slice(), b.as_slice()) else { return None };
        (ea == eb && wa == wb && sa != sb).then_some((ea, wa as u32, [sa, sb]))
    }

    /// Two 1-track pieces that `slots` of `e` split onto across end `w`, when each slot has one onward target.
    pub(in crate::track) fn split_pair(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<[(u32, u32, usize); 2]> {
        let [a, b] = slots.map(|s| net.tracks_into(e, w as usize, s));
        let (&[(ea, wa, sa)], &[(eb, wb, sb)]) = (a.as_slice(), b.as_slice()) else { return None };
        (ea != eb && net.edge_tracks[ea as usize] == 1 && net.edge_tracks[eb as usize] == 1)
            .then_some([(ea, wa as u32, sa), (eb, wb as u32, sb)])
    }

    fn pair_past_merge(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
        if let Some(pair) = pair_on(net, e, w, slots) {
            return Some(pair);
        }
        let (o, _) = net.plain_joint_other(net.end_node(e, w), e)?;
        if net.edge_tracks[o as usize] >= net.edge_tracks[e as usize] {
            return None;
        }
        connected_pair(net, e, w, slots, |_, _, _| true)
    }

    /// Step a pair across a plain joint where the track count changes; at a fan, onto the neighbouring pair.
    pub(in crate::track) fn pair_through_joint(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
        pair_past_merge(net, e, w, slots).or_else(|| {
            let (o, _) = net.plain_joint_other(net.end_node(e, w), e)?;
            if net.edge_tracks[o as usize] <= net.edge_tracks[e as usize] {
                return None;
            }
            connected_pair(net, e, w, slots, |oe, s, other| other.iter().any(|t| t.0 == oe && t.2.abs_diff(s) == 1))
        })
    }

    fn pair_past_junction(net: &Network, e: u32, w: u32, slots: [usize; 2], line: Option<&[PathEntry]>) -> Option<(u32, u32, [usize; 2])> {
        pair_past_merge(net, e, w, slots).or_else(|| {
            let n = net.end_node(e, w);
            let junction = net.port_count(n) >= 3;
            let fan = net.plain_joint_other(n, e).is_some_and(|(o, _)| net.edge_tracks[o as usize] > net.edge_tracks[e as usize]);
            if !junction && !fan {
                return None;
            }
            // A fan can offer two tracks on the same piece for each platform track.
            connected_pair(net, e, w, slots, |o, slot, other| {
                let Some(line) = line else { return other.iter().any(|t| t.0 == o && t.2 != slot) };
                let key = net.edge_recs[o as usize].recs()[slot].key;
                line.iter().any(|&p| (path_edge(p), path_key(p)) == (o, key))
            })
        })
    }

    /// Every `(edge, end, slots)` step any `Walk` variant (`Throat`, `PastMerge`, `PastJunction`) could take from
    /// `(e, w, slots)`: `pair_on` when it exists, else every same-piece, same-end, different-slot `turn_step_clear`
    /// pair of `tracks_into` targets at a merge, fan, or junction.
    pub(in crate::track) fn any_steps(net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Vec<(u32, u32, [usize; 2])> {
        if let Some(pair) = pair_on(net, e, w, slots) {
            return vec![pair];
        }
        let n = net.end_node(e, w);
        let merge_or_fan = net.plain_joint_other(n, e).is_some_and(|(o, _)| net.edge_tracks[o as usize] != net.edge_tracks[e as usize]);
        if net.port_count(n) < 3 && !merge_or_fan {
            return vec![];
        }
        let [a, b] = slots.map(|s| {
            let mut targets = net.tracks_into(e, w as usize, s);
            targets.retain(|&target| turn_step_clear(net, e, w, s, target));
            targets
        });
        let mut out = vec![];
        for &(ea, wa, sa) in &a {
            for &(eb, wb, sb) in &b {
                if ea == eb && wa == wb && sa != sb {
                    let step = (ea, wa as u32, [sa, sb]);
                    if !out.contains(&step) {
                        out.push(step);
                    }
                }
            }
        }
        out
    }

    impl Walk<'_> {
        pub(in crate::track) fn step(self, net: &Network, e: u32, w: u32, slots: [usize; 2]) -> Option<(u32, u32, [usize; 2])> {
            let out = match self {
                Walk::Throat => pair_on(net, e, w, slots),
                Walk::PastMerge => pair_past_merge(net, e, w, slots),
                Walk::PastJunction(line) => pair_past_junction(net, e, w, slots, line),
            };
            #[cfg(test)]
            if let Some(step) = out {
                let all = any_steps(net, e, w, slots);
                assert!(all.contains(&step), "Walk::step returned {step:?} not in any_steps {all:?}");
            }
            out
        }
    }
}

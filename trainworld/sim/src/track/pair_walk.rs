use super::net::Network;

/// A hand link bounds the walk even when it cannot start a turn. Storing an Auto pair
/// must only block the walk where it could chain two wrong-way stubs.
pub(super) fn turn_step_clear(net: &Network, e: u32, w: u32, slot: usize, target: (u32, usize, usize)) -> bool {
    turn_step_clear_with(net, e, w, slot, target, false)
}

/// `skip_planned`: single track not built yet stops no turn on a built piece.
pub(super) fn turn_step_clear_with(
    net: &Network, e: u32, w: u32, slot: usize, (o, which, s): (u32, usize, usize), skip_planned: bool,
) -> bool {
    let skip = |single: u32| skip_planned && single != o && !net.edge_built[single as usize] && net.edge_built[e as usize];
    single_links(net, net.end_node(e, w), [(e << 1 | w, slot), (o << 1 | which as u32, s)], skip).is_none()
}

/// The first single track ending at node `n`, bar what `skip` names, that links to either of `ours`: the ends there, as
/// (`edge << 1 | end`, slot), of the track a walk comes in on and of the one it goes on along.
pub(super) fn single_links(net: &Network, n: u32, ours: [(u32, usize); 2], skip: impl Fn(u32) -> bool) -> Option<u32> {
    let [e, o] = ours.map(|(c, _)| c >> 1);
    net.node_ports[n as usize].ends().iter().map(|&c| (c, c >> 1)).find(|&(c, single)| {
        let mut slots = net.line_slots(single, false);
        single != e && !skip(single) && slots.len() == 1 && slots.any(|i| {
            let w = c & 1;
            let links = if net.edge_recs[single as usize].recs()[i].join[w as usize].is_link() {
                net.linked_ends(c, i)
            } else {
                net.stub_links(single, w, i, single == o && net.stub_crossover(single, i))
            };
            links.iter().any(|x| ours.contains(x))
        })
    }).map(|x| x.1)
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

    fn on_trip(net: &Network, trip: &[PathEntry], e: u32, slot: usize) -> bool {
        let key = net.edge_recs[e as usize].recs()[slot].key;
        trip.iter().any(|&p| (path_edge(p), path_key(p)) == (e, key))
    }

    /// Two different 1-track pieces that `slots` of `e` split onto across end `w`, as (piece, its end there). Where a slot
    /// has several onward targets it is the one a line's round trip `trip` uses, or none; with no trip to ask, every two.
    pub(in crate::track) fn split_pairs(net: &Network, e: u32, w: u32, slots: [usize; 2], trip: Option<&[PathEntry]>) -> Vec<[(u32, u32); 2]> {
        let [a, b] = slots.map(|s| {
            let mut targets = net.tracks_into(e, w as usize, s);
            if let Some(trip) = trip.filter(|_| targets.len() > 1) {
                targets.retain(|&(o, _, slot)| on_trip(net, trip, o, slot));
            }
            targets
        });
        if trip.is_some() && (a.len(), b.len()) != (1, 1) {
            return vec![];
        }
        let single = |o: u32| net.edge_tracks[o as usize] == 1;
        a.iter().flat_map(|&x| b.iter().map(move |&y| (x, y)))
            .filter(|&(x, y)| x.0 != y.0 && single(x.0) && single(y.0))
            .map(|(x, y)| [x, y].map(|(o, w, _)| (o, w as u32)))
            .collect()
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
                on_trip(net, line, o, slot)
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

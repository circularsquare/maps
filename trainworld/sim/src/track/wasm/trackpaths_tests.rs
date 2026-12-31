use super::*;
use crate::track::tracks::TrackRec;
pub(super) use crate::track::wasm::test_util::{api_rich as api, at_node, ends, free, node_near};
use crate::track::wasm::test_util::scenes::{chain, Chain};

// A change of kind bounds Add a track at the two plain joints without changing the approaches.
pub(super) fn add_outer_tracks(a: &mut TrackApi, e: u32) {
    assert_eq!(a.set_edges_kind(&[e], 2, &[]), 0, "{}", a.issues());
    for side in [1, -1] {
        assert_eq!(a.add_track(&[e], side), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edges_kind(&[e], 1, &[]), 0, "{}", a.issues());
}

// Give both pieces their own picks in one edit so neither direction spreads over the other.
pub(super) fn lay(a: &mut TrackApi, pieces: &[(u32, &[u8])]) {
    let mut edges = vec![];
    let mut slots = vec![];
    let mut ways = vec![];
    for &(e, dirs) in pieces {
        for (slot, &way) in dirs.iter().enumerate() {
            edges.push(e);
            slots.push(slot as u8);
            ways.push(way);
        }
    }
    assert_eq!(a.set_tracks_way(&edges, &slots, &ways), 0, "{}", a.issues());
}

// The ABBA interior loose track and the unconverted 2-3-2 fan need Auto joins before stored pairs.
pub(super) fn lay_auto(a: &mut TrackApi, e: u32, ways: &[u8], loose: &[usize]) {
    let mut d = a.w.net.edge_data(e).unwrap();
    let recs = ways
        .iter()
        .enumerate()
        .map(|(s, &way)| TrackRec { key: s as u8, way, partner: None, join: [if loose.contains(&s) { Join::Loose } else { Join::Auto }; 2], end: [0; 2], planned: false, held: false, set: true, ordinary: false, off: None })
        .collect();
    d.tracks = Tracks::from_recs(recs);
    a.unchecked(|a| assert_eq!(a.run(Op::Batch(Op::lay(e, d).into())), 0, "{}", a.issues()));
}

/// T-4757: at a plain joint each track carries on only onto its own, whatever ways they run. A double meeting the
/// same double with both ways swapped has no move at M (each track meets one running the other way), and a double
/// meeting 4 tracks whose outer two are loose carries each track on onto the one in line with it only.
#[test]
fn t4757_a_plain_joint_carries_each_track_on_onto_its_own() {
    let Chain { mut a, nodes: [_, _, m, _, _], xm, my, .. } = chain(api(), None);
    let (ab, ba) = (crate::track::compile::WAY_AB, crate::track::compile::WAY_BA);
    let slot_of = |a: &TrackApi, t: crate::track::compile::TrackId| {
        let tr = a.w.net.track(t);
        (tr.piece, a.w.net.edge_recs[tr.piece as usize].slot_of(tr.key).unwrap())
    };
    let moves = |a: &TrackApi| {
        let nt = a.w.net.node_compiled(m);
        let mut v: Vec<_> = nt.moves.iter().map(|&(i, j)| (slot_of(a, nt.ends[i as usize].track), slot_of(a, nt.ends[j as usize].track))).collect();
        v.sort();
        v
    };
    lay(&mut a, &[(xm, &[ba, ab]), (my, &[ab, ba])]);
    assert_eq!(moves(&a), vec![], "swapped ways: no track change across M");
    add_outer_tracks(&mut a, my);
    lay(&mut a, &[(my, &[ba, ab, ab, ba])]);
    assert_eq!(moves(&a), vec![((xm, 1), (my, 2))], "eastbound slot 1 onto slot 2 beside it, not across to slot 1");
}

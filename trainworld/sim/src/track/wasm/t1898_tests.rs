use crate::track::wasm::test_util::{api_bare as api, free};

/// The selection's track type: double blueprint track changes, single track and constructed
/// track are counted as skipped; one undo puts it back.
#[test]
fn set_edges_kind_changes_double_blueprint_only() {
    let mut a = api();
    a.set_cash(1e6);
    let mut ids = vec![];
    for (y, tracks) in [(0.0, 2u8), (500.0, 1), (1000.0, 2)] {
        let ends: Vec<f64> = free(0.0, y).iter().chain(free(2000.0, y).iter()).copied().collect();
        assert_eq!(a.add_route(&ends, &[], tracks, false), 0);
        ids.push((0..a.w.net.edge_count() as u32).filter(|&e| a.w.net.edge_ok(e)).max().unwrap());
    }
    assert_eq!(a.construct(&[ids[2]], &[]), 0, "{}", a.issues());
    assert_eq!(a.set_edges_kind(&ids, 2), 0, "{}", a.issues());
    // T-3352: single blueprint track changes too; only the constructed piece is skipped
    assert_eq!(a.last_skipped(), 1);
    assert!(a.w.net.edge_kind[ids[0] as usize].is_hsr() && a.w.net.edge_kind[ids[1] as usize].is_hsr() && !a.w.net.edge_kind[ids[2] as usize].is_hsr());
    // already high speed: nothing to do, nothing skipped among the double blueprint
    assert_eq!(a.set_edges_kind(&ids[..1], 2), 1);
    assert_eq!(a.last_skipped(), 0);
    a.undo();
    assert!(!a.w.net.edge_kind[ids[0] as usize].is_hsr());
    assert_eq!(a.set_edges_kind(&ids[..1], 2), 0);
    assert_eq!(a.set_edges_kind(&ids[..1], 1), 0);
    assert!(!a.w.net.edge_kind[ids[0] as usize].is_hsr());
}

I read the code only and ran nothing. The test file changed while I was reading, so there are now three shapes of the new fixture: the one in the log, the one in the patch and the one in the tree.

**(1) The last failure is the test's shape, not the change.**
- The panic is at `tram_tests.rs:2914:70`, in `single(...).unwrap()`. That is raw track laying, before any line exists, so `picks_built` never ran. The neighbour test (call at line 2683) had already passed.
- `Crossing { e1: 2, e2: 3, overlap: true }` means m1→j2 and j2→m2 lie on top of each other along y=0. Both had the control point (1400, 0), so each had a straight run-up before its curve. `cross.rs:50-70` reports that and `validate.rs:158-172` refuses it.
- The patch's shape (m1/m2 at y=±25, one control point each) should fail too, with `NodeHeading`. Its legs leave j1 at atan(25/350) = 0.071 rad, and `HEADING_TOL` is 0.003 (`params.rs:52`, `validate.rs:504-516`). This is rerun 1's fault again.
- The tree now has a third shape, laid with `add_route` (`tram_tests.rs:2902-2969`). That tool adds its own tangent lead-ins (`stroke.rs:657`, `887`), so it should avoid both faults. I found no result for it and didn't trace its stations.
- **The rule behind all of this:** a raw leg must leave a joint along the track, with its curve starting exactly at the node. An automatic curve does that when the end leg is the shorter limit: it uses all of an end leg and half of an inner one (`geom.rs:400-402`).

**(2) Smallest fixture.** This is the neighbour's track plus one southbound leg inside its loop (`mate`, 200 from `mid`) and one more stop, `n[6]`. Change the call at line 2684 to the new name.

```rust
/// A middle stop on one-way track whose way out stands at a joined station, all built, stays on built track through
/// `set_stops` (stops only) and a later edit (runs known). `[A, C]` on two built parts says no.
fn t7352_one_way_stop_with_a_stand_in_stays_on_built_track() {
    use crate::track::tests::{edge_with, node, single, station, world};
    let mut w = world();
    let n: Vec<u32> = [-2000.0, -400.0, 1000.0, 2000.0, 3400.0, 5000.0, 6600.0].iter().map(|&x| node(&mut w, x, 0.0, 0)).collect();
    let [s, mid, e] = [500.0, 1000.0, 1500.0].map(|y| node(&mut w, 1500.0, y, 0));
    let mate = node(&mut w, 1300.0, 1000.0, 0);
    for p in n.windows(2) {
        single(&mut w, p[0], p[1], &[], 0).unwrap();
    }
    let leg = [single(&mut w, s, mid, &[], 0).unwrap(), single(&mut w, mid, e, &[], 0).unwrap()];
    let slow = [
        single(&mut w, n[3], s, &[(1500.0, 0.0)], 0).unwrap(),
        single(&mut w, e, n[1], &[(1500.0, 1900.0), (200.0, 1900.0), (200.0, 0.0)], 0).unwrap(),
    ];
    let out = [
        single(&mut w, n[1], mate, &[(400.0, 0.0), (400.0, 1700.0), (1300.0, 1700.0)], 0).unwrap(),
        single(&mut w, mate, n[3], &[(1300.0, 0.0)], 0).unwrap(),
    ];
    for st in [n[0], mid, mate, n[5], n[6]] {
        station(&mut w, st, 200);
    }
    let mut a = crate::track::wasm::test_util::api_no_auto();
    a.w = w;
    for x in leg.into_iter().chain(out) {
        assert_eq!(a.set_edge_oneway(x, 1), 0, "{}", a.issues());
    }
    assert_eq!(a.set_edges_limit(&slow, 40), 0, "{}", a.issues());
    assert_eq!(a.join_station(mate, mid), 0, "{}", a.issues());
    let l = a.new_line_id();
    assert_eq!(a.set_line_with_trains(l, &[n[0], n[5]], 4, 2, 1, 30.0, 180.0, 0, 0, "L".into()), 0, "{}", a.issues());
    let one = || crate::track::tracks::Tracks::new(1);
    edge_with(&mut a.w, n[2], s, &[(1500.0, 0.0)], 0, one(), false).unwrap();
    edge_with(&mut a.w, e, n[4], &[(1500.0, 1900.0), (2800.0, 1900.0), (2800.0, 0.0)], 0, one(), false).unwrap();
    t7337_assert_runs_on_built_track(&mut a, l);

    let stands_in = |a: &TrackApi| a.w.net.line_runs(l)[0].iter().any(|x| x.serves == mid && x.node == mate);
    assert_eq!(a.set_stops(l, &[n[0], mid, n[5]]), 0, "{}", a.issues());
    assert!(stands_in(&a), "the way out stands at the mate");
    t7337_assert_runs_on_built_track(&mut a, l);

    assert_eq!(a.toggle_stop(l, n[6]), 0, "{}", a.issues());
    assert!(stands_in(&a), "kept by a later edit");
    t7337_assert_runs_on_built_track(&mut a, l);

    // [A, C]: A' (joined to A) and C are on another built part
    let [a2, c] = [-2000.0, 1000.0].map(|x| node(&mut a.w, x, -200.0, 0));
    single(&mut a.w, a2, c, &[], 0).unwrap();
    for st in [a2, c] {
        station(&mut a.w, st, 200);
    }
    assert_eq!(a.join_station(a2, n[0]), 0, "{}", a.issues());
    let mut d = a.w.net.line_data(l).unwrap();
    d.stops = vec![n[0], c];
    d.circuit.set_runs(&a.w.net, [vec![], vec![]]);
    assert!(!a.w.net.edit_from(l).see(&a.w.net, &d).view.built_only, "[A, C]: no one built part");
}
```

Checked by hand against the rules that refused the earlier shapes:
- **Headings:** the new legs leave n1 and reach n3 along y=0, and run due south through `mate`. All are exact, so 0 rad off.
- **Overlap:** the new curves have radii 800 (at n1), 450 and 700 (at n3). Each end curve uses its whole end leg, so no straight lies on the main track. The radius cap is 1,796 ground m (`params.rs:24`), so it doesn't apply.
- **Against the neighbour's slow track:** at n1 the radii are 800 and 600, at n3 700 and 500. Each pair touches only at the node. Elsewhere they stay apart (x=400 and 200, y=1700 and 1900).
- **Crossings:** there is one new one. Blueprint n2→s crosses mate→n3 near (1445, 273), at an angle and on the same level. That is a flat crossing, which is allowed, and it is clear of both platforms.
- **Joins:** `mate` to `mid` and A' to A are both 200 apart, and the limit is about 396 (`joins.rs:32-38`). The platform at `mate` (y about 868 to 1132) is on straight track (y 700 to 1250).

**(3) Both tests should pass with the change as it stands.**
- **`set_stops`:** the runs are empty, so each stop counts as itself (`paths.rs:366-367`). One built part holds n0, mid and n5, so the view is built track first.
- **The stand-in:** `autofill_in` tries mid on each run (`runs.rs:790-803`). The way out reaches it only over blueprint, which ranks behind any built trip (`cycle.rs:551`), so the way back keeps mid. The way out then takes the joined station that serves southbound, `mate` (`runs.rs:876-901`, `839-861`).
- **Later edit:** the runs are known, and `mate` and `mid` are in the same part, so the view stays built. The stored stand-in is preferred (`runs.rs:843-848`). I didn't follow `add_stop`'s slot pricing line by line; this is the least certain step.
- **[A, C]:** `places` is only `[node, serves]`, so A' doesn't count. C is on another part, so the answer is no.
- The two stay-on-built tests should also pass on master. They guard against the new rule wrongly saying no. Only the [A, C] line tells the new rule from one that counts joined stations.

**Simplicity:** `Stand::places`, read by both `matches_node` and `picks_built`, is one stored rule with no repair step. I see no simpler model to ask for.

Change (`picks_built`, `Stand::places`): PASS, by reading
Fixture in the patch: FAIL, its legs leave the joints 0.071 rad off the track
VERDICT: FAIL — the fixture's shape is wrong, not the change; replace it with the one above and rerun once

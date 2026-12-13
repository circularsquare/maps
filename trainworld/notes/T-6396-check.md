VERDICT: simplest
- One 3-case midpoint predicate in `route_end_targets` ([route.rs:1748-1753](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1748-L1753)), storing the shift once in `TrackRec::off` ([route.rs:1419-1435](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1419-L1435)) with no repair pass.
- T-6233's whole-piece blend for two disagreeing off-centre ends ([offset_tests.rs:558-608](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L558-L608)) and T-4727's bare-node rule (`r.dirs.is_empty()` -> `None` -> `Some(0.0)`, [route.rs:1761](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1761), [offset_tests.rs:151-169](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L151-L169)) both still hold.

2. edit time ok
- One `abs() <= 0.005` check per end on `end_target_offs` values already computed in [route.rs:1741-1748](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1741-L1748); no new loops, scans, or post-edit work.

3. derived state: none
- `TrackRec::off` is already stored once at lay time ([route.rs:1419-1435](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1419-L1435)); only which shift value is chosen changes.

4. visible: as asked
- Branches off one track of a double/quad onto plain track leave along the branched track and ease onto the plain end; ghost matches via `trial_drawn` + `route_shift` ([draw.rs:169-214](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L169-L214)); saved track does not move; no new player text.

4b. limits: ok
- Stop rule compares against master's first run (`t6396` fails on master's `off == None`, passes after); no fixed speed/memory numbers; replaces T-4727's superseded centre-line rule for centre-line track ends ([DECISIONS.md:104](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L104)) while keeping its bare-node and disagreeing-off-centre cases.

5. gaps: one edge case in `end_target_offs`
- **Readers verified by `git grep`:** `route_end_targets` has only one caller ([route.rs:1218](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1218)); `end_target_offs` is called only by `route_end_targets` ([route.rs:1741](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1741), [:1743](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1743)); `route_shift`, `route_op`/`route_op_as`, and `end_eases` callers all match the plan's table. No post-edit pricing step is added. Done command, budget, and fixtures (including `t5400_clicked_track_anchor_invariant` case 1c at [offset_tests.rs:1537-1550](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1537-L1550)) are sound; R6 draft is 26 words (plan says 24), within [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L8)'s 30-word limit.
- **Fix needed:** in `end_target_offs` ([route.rs:1833-1842](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1833-L1842)), when a wider route (e.g. a double off a quad's outer pair at +4 m) meets a narrower centre-line piece (e.g. a plain single, `mid == 0.0`), the `if mid.abs() > 1e-4` guard at [:1837](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1837) makes it return `None`. Under the plan's `None -> Some(0.0)` rule, that plain single would be treated like a bare node and force `shift = 0.0`. Drop the `if mid.abs() > 1e-4` check at [route.rs:1837](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1837) so a narrower centre-line piece returns its centre-line targets (midpoint 0 -> unconstrained) while bare nodes (`:1761`) and out-of-order multi-piece picks (`:1785`) still return `None` -> `Some(0.0)`.

CHECK: PASS WITH FIXES

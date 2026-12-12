VERDICT: simplest
1. Replacing the `straightest` pick in `leads_at`'s single branch with `reached.into_iter().filter(|v| count(v.0) >= 2).collect()` is a 3-line deletion/simplification in [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L381-L384) and cannot double a lead anywhere:
   - `reached` deduplicates `(q, u)` at [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L132-L133), so a single (`count(j) == 1`) emits at most one lead per reached track end `(q, u)` on a wider piece (`count(q) >= 2`).
   - The wider-piece `else` branch ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L385-L389)) filters by `count(q) >= 2`, so it never emits a lead onto a single.
   - `lead_ends` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L202-L214)) only matches `l.piece == rail.e`, so only the wider piece's end moves onto the single, never both ends.

2. edit time ok
   - Drops the `(0..p.n)` scan and `straightest` heading cosines in [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L382-L384); strictly less work per single end, no new scans or skipped caches.

3. derived state: none
   - `leads_at` remains a pure read-time query over stored compiled moves and drawn offsets ([ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L369-L405)).

4. visible: as asked
   - Only adds the missing lead where a single reaches a non-straightest wider piece across a node (fixing the 2.77 m I5 jump at Asahikawa node 2183).

4b. limits: ok
   - No fixed speed/memory stop rule and no removed penalty, rule, or test limit.

5. gaps: two minor done-command / test-file details; all callers verified
   - **Callers verified:** all 4 production callers — [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L158) (`rail_polylines_in`), [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L408) (`line_polylines_in`), [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L625) (`stop_stands_in`), and [snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L125) (`track_rows`, whose lead tail [stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L385-L393) does not read) — accept multiple leads per single across distinct wider pieces without doubling or breaking. Existing test callers ([conns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/conns_tests.rs#L471), [polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L467), [trackflip_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackflip_tests.rs#L172), [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L1018)) do not break.
   - **Done command fix:** `t5531_real_saves_hold_invariants` ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L389-L392)) is `#[ignore]`, so the done command must pass `-- --ignored --nocapture` (otherwise 0 tests run).
   - **Test file name:** there is no `ends_tests.rs`; place the new unit test in [polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L467) (where `leads_at` / `lead_ends` are tested) and add it to `--files` if needed.

CHECK: PASS WITH FIXES

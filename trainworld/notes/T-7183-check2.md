VERDICT: simplest
Every row end is anchored at its own window `[lo, hi]` with one fade `SHARED_MID_FADE_M.min(hi - lo)`, eliminating `other_w`, the "untargeted first" ordering, piece-end anchors, and per-end fade spans (`drawn.rs` [drawn.rs:71-76](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L71-L76), [drawn.rs:331-402](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L331-L402)). Only `drawn.rs` and `polylines.rs` change in production, and `stroke_groups` ([polylines.rs:874](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L874)) remains the single owner of pairing.

2. edit time ok
Per-line target lookup is one pass over `routed` using `drawn_by` (O(1)) and two `point_at_frame` calls per targeted end; `shared_mid_ctx` runs once per sampled row ([polylines.rs:48](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L48)), and non-line `Rail::sample` (`PT_STRIDE`, [polylines.rs:38-48](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L38-L48)) skips it completely.

3. derived state: none
`SharedMid` ([drawn.rs:71](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L71)) is transient per sampled row, and `shared_mid` (col 6 of `LINE_PT_STRIDE`, [polylines.rs:55](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L55)) is the existing output column.

4. visible: as asked
Removes the class A/A' sideways jogs at single-to-pair joins; shortening a piece-end fade to `min(30 m, hi - lo)` on sub-30 m rows avoids leaking the fade across interior cuts into the next row.

4b. limits: ok
The L1 stop rule ([T-7183-plan.md:98-100](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7183-plan.md#L98-L100)) compares the probe on the five saves plus Tashkent against master in the same run (no fixed speed/memory threshold), removes no penalty/rule/test limit, and adds/rewrites 0 track rule rows.

5. gaps: none
- Readers verified by grep: `shared_mid_ctx` ([polylines.rs:48](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L48)), `shared_mid_with` ([polylines.rs:55](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L55)), `has_end_fade` ([drawn.rs:119,123,361](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/drawn.rs#L119-L123)), `line_chainages` ([polylines.rs:44,64,65,624,627](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L622-L630)), `sample_into` ([polylines.rs:39,1122,1135](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1122-L1135)), `sample_mid` ([polylines.rs:1133](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1133)). All match the plan's L1 changes and readers table; `mid_chainages` ([polylines.rs:63](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L63), called from [draw.rs:870](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L870), `mend_tests.rs:835`, `polylines_tests.rs:530`) keeps its signature and calls `line_chainages` untargeted.
- Done command, fixtures, and standalone `#[test]` cases match `CLAUDE.md` and the code review; existing middle tests ([polylines_tests.rs:1200-1299](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L1200-L1299)) have >30 m rows ending at piece ends and pass unchanged. (Implementation tip: check piece-end match with `SAME_S` tolerance, `lo <= SAME_S` / `hi >= len - SAME_S`, rather than exact float `==`, in case `cut_rows` on a crossover frame rounds an endpoint via `to_single`.)
- No new off-by-default mode/option and no edit pricing step.

6. goals: none further away
T-7183 has no goal tag in its head line ([TASKS.md:740](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L740)). For L2 ("A line's drawn path has no gaps at joins, on any save", [GOALS.md:28](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L28)): goal L2 still untrue after L1 (class B 18 places + Tashkent 5 held by T-7188; class C 6 places held by T-7189). No goal in `GOALS.md` is made further away.

CHECK: PASS

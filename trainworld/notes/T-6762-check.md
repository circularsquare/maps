VERDICT: simplest
Moving `covered_shift_ends` before the spread solve with explicit laid-frame deltas (`LaidEnds::moves`) and starting ramps at `end_room`'s `cover` fixes both limits at the single root cause, drops `way_out`'s `over > 0.0` exception ([way.rs:401](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/way.rs#L401)), avoids reintroducing `EndFrame::Laid`, and adds no save fields.

2. edit time ok
Replaces T-6647's post-solve `covered_shift_ends` walk ([ops.rs:342-353](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L342-L353)) with the same per-edited-station local walk before the solve; `end_room` stays cached per piece in `end_eases` ([ends.rs:301-302](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L301-L302)), `meeting_pairs` touches only moved pieces, and previews undo via the same inverse batch.

3. derived state: none
Moves are computed from stored `TrackRec`/`TrackEase` records and the platform walk, then written once into `TrackEase`; no extra state is stored or synced after edits.

4. visible: as asked
Matches `TASKS.md:761-763`: lengthening onto drawn-off track no longer falsely refuses a parallel track with room and lays no ramp under the platform; no new player text or unasked UI.

4b. limits: ok
No fixed speed/memory stop rule (`edit_table_tests` compares against master in the same run), and no penalty, rule, or test limit is removed.

5. gaps: three fixes needed before build
- **Whole-stroke blend far-end ramp under the platform (breaks Test 1 `t5230` step 8):** In `t5230` step 7 ([offset_tests.rs:914-926](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L914-L926)), `conn` is drawn from spread `na` (400, 0) to unspread `nb` (1000, 0), so [route.rs:1383-1387](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1383-L1387) stores `cm = +300` on `TrackRec::off` plus a whole-stroke blend `TrackEase` with `d = [0.0, -3.0]`, `pos = [0.0, 600.0]`, `len = [600.0, 600.0]`. Cancelling `w = 0` in [ends.rs:364-372](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L364-L372) only zeroes `r.d[0]` (already `0`), leaving `d[1] = -3.0` untouched; at `s = 30 m` (under the 280 m platform), that ramp evaluates to `-3.0 * (1 - smooth_unit(570/600)) = -21.75 mm`, violating R89 and failing `lengthen_onto_connector`'s `1e-3` m check ([offset_tests.rs:967-973](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L967-L973)). Note also that if that far-end blend ramp is shortened from `600` to `570 m` to stop at `cover[0] = 30 m`, its mid-connector value at `s = 300 m` shifts by ~120 mm, which would fail `lengthen_onto_connector`'s proposed `s >= 300 m` 1 mm snapshot check on a blended two-ended connector. Specify how `end_eases` handles an existing far-end ramp reaching into `[0, cover[0]]` (and `[len - cover[1], len]`), and adjust the `s >= 300 m` check if a whole-stroke blend legitimately re-curves past the platform.
- **End-to-end covered piece with no next hop:** If a short piece is covered end-to-end (`cover[0] >= len`) and ends at `half` (or a fork/loose end with no next hop in `walk.hops`), moving only its entered end gives `d = [m, 0]`, which with a whole-length record (`pos = [0, len], rlen = [len, len]`) ramps across the piece under the platform instead of holding flat `m` (which needs `d = [m, m]`).
- **Pre-solve rollback & `meetings`:** In [ops.rs:320-388](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L320-L388), if `spread_issues` is non-empty and the pre-solve batch's inverse is applied, don't leave that rolled-back batch's pieces in `meetings` for `stale_ends` at [ops.rs:387](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L387).
- **Readers, done command, pricing, settings:** All readers in the plan's table match master (minor omission: `meeting_pairs` also called at [ops.rs:1127](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L1127), signature unchanged). Done commands and fixture are right; no new mode/option starts off; no post-edit pricing step is added (`apply_spread_updates` stays inside `apply_checked` at [reroute.rs:160](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L160) and `Op::Edge` eases don't alter build cost).

6. goal T4 still untrue: T-6762 removes a false station-lengthening refusal (which actually serves T9, not T4's track-drawing refusals); T4 is still held by T-6492, T-6497 (and general track-draw refusal checks).
goals: none further away

CHECK: PASS WITH FIXES

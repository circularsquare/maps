VERDICT: simplest
- `TrackApi` already stores pre-stamped results in `stamps_peeked` keyed by `(kept.gen, noted)` ([wasm.rs:61](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L61), [snapshot.rs:40-42](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L40-L42)). Replacing it with one incremental `Ahead` store shared by `stamp_ahead`, `peek_changed_lines`, and `take_changed_lines`—and slicing it in `buildStateSteps` before `rows: read` ([clockMain.ts:650](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L650))—deletes `stamps_peeked` and the `packed`/`rows` optionality without weakening what a stamp proves or adding per-line change counters.

2. edit time ok
- `stamp_ahead` moves the noted lines' existing `line_stamp` work out of `rows: read` without adding stamps or scans: `kept_now()` returns immediately when clean ([kept.rs:574-576](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L574-L576)), `svc.peek_changed()` clones/dedups only the edit-sized noted list ([service.rs:714-722](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L714-L722)), and track limits stay reused per `gen` ([kept.rs:963-973](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L963-L973)). `line_stamp` already builds `line_polylines_of(&[l])` unconditionally ([touched.rs:111](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L111)), so keeping rows in `Ahead` on `peek_changed_lines` adds no extra build and avoids a duplicate build when a take follows a peek. Skipped on `rowsOnly`, `buildState`, previews, and trials.

3. derived state: none
- `TrackApi::ahead: Option<Ahead>` directly replaces `stamps_peeked` ([wasm.rs:61](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L61)) with the same `(kept.gen, noted)` validity check before every use; edits never repair it, they invalidate it.

4. visible: as asked
- No UI, text, map, line, or figure changes; only later-click wait behind `rows: read` shrinks on big saves.

4b. limits: ok
- Step 0 ([T-6760-plan.md:48-51](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6760-plan.md#L48-L51)) and the stop rule ([T-6760-plan.md:143-148](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6760-plan.md#L143-L148)) compare tree vs master back to back in one builder session with no fixed ms/MB thresholds, and no penalty, rule, or test limit is removed.

5. gaps: two small code fixes needed (all readers in the plan's table verified by `git grep`; done commands, `double_line()` fixture, and checks are complete; no new off-by-default setting or edit-pricing step)
- **Fix 1 (`sRest` timing in [clockMain.ts:747](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L747)):** `buildStateSteps` accumulates all `resume()` yield waits in `rowsBetween` (`:641-646`) for `stateSteps` (`:931-932`), and line 747 computes `cs.timing.sRest = tq4 - tq3 - rowsBetween` assuming no yield occurred before `tq3` (`:684`). Once `"rows: stamps"` yields before `tq0` (`:651`) and adds its waits to `rowsBetween`, line 747 will subtract those pre-`tq3` waits from `sRest` (making it wrong/negative). Snapshot `const betweenAtLines = rowsBetween;` at `tq3` and use `tq4 - tq3 - (rowsBetween - betweenAtLines)` (and set `tq0` after `"rows: stamps"` finishes so `sEdges` excludes stamp slices).
- **Fix 2 (`set_line_stamps(false)` in [touched.rs:239-244](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L239-L244)):** `set_line_stamps(false)` clears `self.stamps` without bumping `kept.gen` or changing `noted`. If stamps are turned off and back on while `self.ahead` is `Some(...)`, `ahead.out` would reflect the pre-clear `self.stamps` yet still match `(gen, noted)`. Clear `self.ahead = None` inside `if !on` alongside `self.stamps.clear()`.

6. Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)): T-6760's head line ([TASKS.md:212](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L212)) has no goal tag.
goals: none further away
- Track, Lines/trains, and Demand/world-data goals are untouched; Performance goals (P1-P3) are served by reducing later-click waits behind `rows: read` (single-click map wait adds at most a few ms of 4 ms timer clamps per 8 ms slice, well below a step-sized slowdown).

CHECK: PASS WITH FIXES

VERDICT: simplest
Moving `checkDrawn` into `sweepSome`'s per-slice loop ([clockInvariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L39-L88)) and scoping `i5Breaks` / `i5_breaks` stand checks to `(line, piece)` ([railPolylines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/railPolylines.ts#L244-L248), [polylines_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines_tests.rs#L174-L182)) removes `drawnDirty` and the whole-map special case instead of patching around it. Reusing `stateRows.changedSince(n, 2)` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L523)) avoids a ~45 s lap delay on edited lines without adding a second change tracker.

2. edit time ok
Nothing runs on player edits, trials, or previews (`INVARIANTS_ON` is dev/8800/`?invariants=1`). On 8800, `tick` waits for `quiet()` ([clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L129-L131)), each slice calls `line_polylines_of(ids)` / `stop_stand_points_of(ids)` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L874-L887)), and stand checking drops from O(stops × all line points) to O(stops × rows on own piece).

3. derived state: `drawnRead` in [clockInvariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts)
Replaces `drawnDirty` ([clockInvariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L23)); follows `lineRailsRead` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L523), [:553](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L553)) and self-heals by restarting the lap when `changedSince` returns `null` ([stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L205-L213)).

4. visible: as asked
Players never run `clockInvariants.ts`; on 8800 Anita stops hitting the 5-6 s click wait after a pause, with edited-line I5 pills in ~2 s and untouched-line breaks within one lap.

4b. limits: ok
The stop rule compares `"invariants sweep"` against the same run's `question blueprintQuote` ([T-6767-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6767-plan.md#L136-L138)), not a fixed speed number (the 1 s unnamed-`queued` check at [:132](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6767-plan.md#L132) checks task naming rather than a speed target). No penalty, rule, or test limit is removed (the `(line, piece)` stand check is strictly tighter).

5. gaps: done-command measurement and three `sweepSome` edge cases
- **Done command cannot read sweep durations or line ids from diagnostics:** `lappedAsync` ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L195-L227)) only appends to the 10 s in-memory `laps` buffer read by `waitedFor` when an edit waits behind a task ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L680)); it does not log diagnostics events, and [diag_report.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/diag_report.mjs#L1-L145) does not report `"invariants sweep"` tick durations, opening-lap tick ms, or line ids (and [T-6767.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6767.md#L42-L45) already noted `play.mjs`'s station click queued 0-1 ms on master). Fix: specify a temporary timing/line-id log in `sweepSome` (reverted before `gates.mjs`) to capture per-tick ms and line ids for the stop rule and [T-6767.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6767.md).
- **`sweepSome` edge cases in [clockInvariants.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockInvariants.ts#L62-L88):**
  1. On `newLap`, initialize `drawnRead = stateRows.readNumber` (when `kept` is non-null) so `changedSince(drawnRead, 2) === null` on a fresh load does not immediately restart the lap and clobber `opening = true`.
  2. Deduplicate `ids` per slice (unioning `invariant_lines()` + `kept.keys()`, and pushing changed lines to `queue`), otherwise `drawnJoinBreaks` / `linesDiffer` can emit duplicate breaks in one tick.
  3. Also check `quiet()` inside `sweepSome` (not only `tick`) so an edit arriving while `sweepSome` is queued on `cs.messages` isn't blocked.
- **Verified ok:** All readers of `i5Breaks`, `linesDiffer`, `drawnJoinBreaks`, `drawnDirty`, `keptLineRails`, `drawnLines`, `stateRows.changedSince`, `line_polylines_of`/`stop_stand_points_of`, and Rust `i5_breaks` match the plan's table (only omission is `quiet` in [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L982), unchanged). No new off-by-default mode/setting; no edit pricing touched.

6. goal P1 still untrue: whole-save edit/follow-up work remains on other paths (and T-6767 only fixes the dev/8800 I5 sweep); held by T-6558, T-6560, T-6565, T-6566, T-6567, T-6764, T-6766, T-6773, T-6774 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L174-L217))
goals: none further away

CHECK: PASS WITH FIXES

VERDICT: simplest
1. Keeping `s.lines`, `bandIn`, `planOf`, and `lineCounts` on `l.path` while moving only the train-placing readers (`runSamples`, `rowTails`, `alikeSamples`, `pathTable`, `buildSpeeds`, `lineTrainSpeeds`) onto `runPathOf(l)` (`ownPathOf(l.runRows)` for rail lines with rows, else `l.path`) and unifying both runs' row-matching in one helper is the simplest model that aligns with `sp.fwd` being plan-numbered ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L437), [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L470-L495)). The first check's `drawnRow` flaw is fixed.

2. edit time ok
   - `ownPathOf` is WeakMap-cached by `RunRows` (same as `backPathOf` in [runRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/runRows.ts#L37-L53)); `runEntries` runs only for lines rebuilt by `rowStrokes` in O(entries + rows); `buildLines` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1225)) compares run paths only when `!sameRow`; moving `postDiagram()` after `sendTrips()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1011-L1012)) adds no work.

3. derived state: none
   - `ownPathOf` is a WeakMap derivation from `RunRows`, and per-entry strokes/windows are computed during `buildLines` with no mutable state to sync across edits.

4. visible: as asked
   - Trains stay on their drawn track during the early owed-service network (both runs), Speed view stops jumping, and schematic updates no longer release a held state before trips. No unrequested UI or text changes.

4b. limits: ok
   - No fixed speed or memory stop rules; no penalties, rules, or test limits removed.

5. gaps: three small fixes needed before building (all first-check readers-table gaps are closed):
   - **Deleted `backAt` still read by `bandIn`:** `## Deletes` removes `backOffset`, `backOffsets`, and `backAt`, and `## Readers` lists `backAt` only at `:983-987` and `:1222/:1225`, missing [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1002) and [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1007) (`o = backAt.get(l.id) ?? -1`, `keyAt(lr, sp.back, o + j)`), which run *before* `rowStrokes`. Fix: factor the row-matching step (`(lr, run, path) -> (number[] | null)[]`, rules 1–2) out of `rowStrokes` so `bandIn` reads each matched row's `key` from it and `rowStrokes` feeds the same matches to `entryOf` (or keep `backOffset` for `bandIn`).
   - **Steady-state assert breaks on partly-built running rail lines:** Step 1 / Test asserts `ownPathOf(runRows) === l.path` for every running rail line once nothing is owed, but `line_run_rows` ([runrows.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/runrows.rs#L70-L73)) covers only `ls.runs[0]` (built track), whereas `l.path` includes blueprint track. In `t4153-net.mjs` (which builds/edits blueprint track), a partly-built running line will trip that assert. Fix: require equality only when all pieces of `l.path` are built, or assert that every entry of `ownPathOf(runRows)` matches `sp.fwd` via rule 1.
   - **Folded consecutive rows in `runEntries` rules 2 & 3:** `ownPathOf`/`backPathOf` fold consecutive `rr` rows on the same `(piece, dir)` into one entry, while [polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L508-L526) emits one turn `LineRow` per `run.segs` entry (`app_entry: -1`). Rule 2 should collect all consecutive unused turn rows of that run on that `(piece, dir)` into a `number[]` for `entryOf` (not a single row), and rule 3 should fold `[min(w0), max(w1)]` across the `rr` rows that folded into that entry.
   - Everything else verified: `backPathOf` callers, `postDiagram` callers, `networkMarks.ts:481`, `buildSpeeds`/`lineTrainSpeeds`, `t4153-net.mjs` done command, and fixture all check out. No new mode/option or edit-pricing change.

6. Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)):
   - goal L4 still untrue: the 250 ms `HOLD_MS` cap ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1029), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1091-L1093)) can still release a new network state before `{ kind: "trips" }` if `sendTrips` exceeds 250 ms on a big save; held by nobody (plan proposes a measure-first follow-up on the Asia stress save).
   - goals: none further away

CHECK: PASS WITH FIXES

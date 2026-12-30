### Simplicity check
Both cleanups are the simpler model: T-8359 collapses four identical setting messages/effects/handlers into one `BuildSettings` payload (and stops unrelated `display` changes from flushing waiting follow-ups), and T-8360 replaces seven coupled booleans in `handleEdit` plus `rowsFirst` with one pure `answerAt` function in the existing leaf module.

---

### (1) T-8359: four building settings in one message
- **Once per change:** `bindNewStations` ([stationBinding.ts:8](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stationBinding.ts#L8)), `levelReach` ([ui.ts:651](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L651)), and the new `autoCrossovers` / `quadByDirection` ([t8359.diff:9-10](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L9-L10)) are all `computed` primitives over `display.value`. Changing any of the four fires the single `effect` in `ClockClient` ([t8359.diff:164](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L164)) once; changing any other `display` field posts nothing (an improvement over master, which previously posted `autoCrossovers` and `quadByDirection` on every `display` change).
- **Load, new game, crash rebuild, undo:**
  - *Initial new game (plain):* the constructor `effect` queues one `buildSettings` in `this.waiting`; `start()` unshifts `init` ahead of it ([clockClient.ts:500](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L500)); `onBooted()` posts `init` then `buildSettings` ([clockClient.ts:608](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L608)), and the worker awaits `ready` ([clock.worker.ts:445](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L445)) before running `MESSAGE_HANDLERS.buildSettings`.
  - *Save load, `newGame`, and crash rebuild:* `restart()` sends `loaded` ([clockMain.ts:892](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L892)), and `ClockClient`'s `case "loaded"` posts `buildSettings` ([t8359.diff:176](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L176)). (Using `.value` inside `buildSettings()` from `onmessage` has no active signal subscriber, so it behaves the same as `.peek()`.)
  - *Undo/redo:* all four Rust setters write `TrackApi` fields outside `self.w` ([crossovers.rs:1026-1030](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1026-L1030), [draw.rs:89-91](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L89-L91), [stations.rs:1190-1192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1190-L1192), [world_data.rs:233-235](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/world_data.rs#L233-L235)), so undo/redo never reverts them, and re-sending unchanged values is a no-op (`set_auto_crossovers` checks `mem::replace != on`).
- **Any moment with an old/default value (pre-existing, unchanged by T-8359):** during a crash rebuild, `rebuildModel()` creates a fresh `TrackApi` via `replaceModel()` → `newModel()` ([clockPanic.ts:208-229](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L208-L229), [L306](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L306)) and replays `journal` edits ([clockPanic.ts:310-322](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L310-L322)) *before* `reopened()` calls `restart(..., "rebuilt")` ([clockPanic.ts:339](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L339)) and before `ClockClient` round-trips `buildSettings` back on `loaded`. A player with non-default building settings who hits a panic with journalled edits in flight replays those edits under Rust defaults (and any queued preview before `buildSettings` lands also sees defaults). This is identical to master before T-8359; not a regression.

---

### (2) T-8360: `answerAt` vs old conditions and follow-up order
- **Exact equivalence across all branches** ([clock.worker.ts:831-880](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L831-L880) vs [t8359.diff:40-88](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L40-L88) and [t8359.diff:212-224](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L212-L224)):
  - `early && !trips` → `"early"`: calls `answer(true)`, `answered = true`, `shares = charge > 0`, `early = true`, wait `EARLY_WAIT_MS`.
  - `service` → `"state"` (since `skipPatch` guarantees `patch === undefined` when `service` is true at [clock.worker.ts:798](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L798)); `setPeriods` still calls `sendRows()` before `later()` (`at === "rows" || op.op === "setPeriods"`).
  - `rows` (`!!msg.rows`) → `rowsCanGo ? "stopRows" : "state"`: calls `rowsSoon()` when `rowsCanGo`, and never falls through to `"patch"` when `!rowsCanGo` (matching `skipPatch` at [clock.worker.ts:798](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L798)).
  - `t.lineStops` → `"stateRows"`: sets `Waiting.shareRows = true` and does not send rows immediately.
  - `named || t.rowsFirst` → `rowsCanGo ? "rows" : "state"`: sends rows then `answer()` when `rowsCanGo` (matching `sendRows()` returning `rowsCanGo()` at [clockMain.ts:915-922](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L915-L922)), and returns `"state"` without falling through to `"patch"` when `!rowsCanGo` (matching `!panelRows` in the old `patched` condition). `later`'s `name` (`at === "rows" && named`) and `net` (`!service && !name`) match `renamed && named` and `!service && !(renamed && named)`.
  - `patched !== undefined && (click || t.patchFirst) && (charge <= 0 || patched > 0)` → `"patch"`: calls `answer()`, `answered = true`.
  - Otherwise → `"state"`.
- **Pause, held trips, quick edits, follow-up order:** `holdLimitMs`, `goesAheadRule`, `CLOCK_MSG_CLASS` (`buildSettings: "flush"` matching the four replaced kinds), `trips`, `rest`, `fail`, `Waiting.owes`, `Waiting.worldSent`, and `later(...)` arguments are all unchanged.

---

### (3) `t5495`'s new rows
- The 23 table rows ([t8359.diff:309-336](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L309-L336)) test concrete player/edit scenarios from `T-8360-plan.md` against `answerAt` (track tool early vs trips-changed, stop clicks with/without network, renames, panel stop edits, free/paid/empty-patch map clicks, `setTrainCount`, `setPeriods`, `undo`, `redo`).
- The per-op loop ([t8359.diff:337-349](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8359.diff#L337-L349)) checks the `noNet` invariant (`!nameOnly || (!service && !lineStops)`) and verifies `rowsFirst` and `patchFirst` ops against the rule, without pinning internal flags or regex-matching `handleEdit`.
- `BuildSettings` is an `export interface` as required by `T-8359-plan.md` "After the check", which `t5495`'s `members()` parser ([t5495-clock-msg-table.mjs:55-61](file:///C:/Users/anita/projects/maps/trainworld/checks/t5495-clock-msg-table.mjs#L55-L61)) handles cleanly.

---

### (4) Deleted things really unused
Verified by `git grep` across `trainworld/app/` and `trainworld/checks/`:
- `bindNew`, `levelReach`, `autoCrossovers`, `quadByDirection` `ToClock` kinds/handlers/table rows/posts: no remaining references.
- `display` import in `clockClient.ts`: only those deleted lines used it.
- `rowsFirst` function and `TRAITS` import in `clockWordLines.ts`: `clock.worker.ts` was `rowsFirst`'s only caller.

*(Note: as `T-8360.md` flags, `t4170-one-path.mjs` should still be run once on the real New York save before landing, since the worker didn't have that save.)*

VERDICT: PASS

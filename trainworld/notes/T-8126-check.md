VERDICT: simplest

1. Moving `stopPicks` out of `StateRows` (`Heavy`/`ClockLine`/`LineStats`) into a `lineStopPicks` panel query deletes the stale stored copy with no old-path fallback and no `sim/` changes, matching `lineMarks` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L604)).
   rule: when a line's panel is open, a middle stop's track chip and station choices update to include or drop nearby stations in its complex right after any edit; exceptions: none

2. edit time ok
   Removes `a.line_stop_picks(id)` from `readHeavy` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L709)), which ran per changed line whether a panel was open or not. Replaces it with at most one `lineStopPicks` query per `w.version` only while a rail line's panel is open (and `stop_ways` at [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L572) returns early without `complexes` when the line has no way-limited stop or pick).

3. derived state: none
   Deletes the one stale stored copy (`stopPicks` in `Heavy`, `ClockLine`, `LineStats`) and asks the existing sim authority `TrackApi::line_stop_picks` ([stopchip.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stopchip.rs#L11)) directly via `useClockQuery`, tagging the component's last answer with `{ line, stops }` so it cannot land on the wrong index after a stop edit.

4. visible: as asked
   Only fixes the stale track chip and choices list; no new text or unasked UI.

5. limits: ok
   No fixed speed or memory numbers in the stop rule ([T-8126-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8126-plan.md#L101-L104)); no penalty, rule, refusal, or test limit removed or loosened; no track rule rows touched.

6. gaps: three small fixes before/during build:
   - **`POLL_READS` vs `docs/architecture.md`**: Leaving `lineStopPicks` out of `POLL_READS` ([T-8126-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8126-plan.md#L53)) contradicts [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L575-L576) ("`POLL_READS`; anything new that asks on a timer or on every world joins it") and skips `dropUnwanted()` and `readsOut` coalescing in [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1501-L1505) on rapid edits or panel switches. Either add `lineStopPicks` to `POLL_READS` (matching `lineMarks` on the same `[l?.num, w?.version]` deps; `fresh` already bypasses `POLL_REST` on panel open) or note the intentional exception in `docs/architecture.md`.
   - **`stopPicksOf` on `Float64Array`**: `clockSnapshot.ts:35-42` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L35-L46)) takes `number[]` and calls `v.slice(k, k + n).map(String)`. `useClockQuery` passes `Float64Array` ([useClockQuery.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/useClockQuery.ts#L26)), where `Float64Array.prototype.map` returns `Float64Array`, not `string[]`; convert with `Array.from(v.subarray(k, k + n), String)` when moving `stopPicksOf` to [StopChip.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/StopChip.tsx).
   - **Docs heading in test comment**: Plan line 88 cites `docs/ui-inspectors.md "The track chip"`, which is a bullet ([ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L481)), not a `#` heading (`#### Stops` at [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L442); `track-rules.mjs:179` checks `^#+`). Cite `docs/ui-inspectors.md "Stops"` (with "The track chip" in prose).
   - Verified OK: all readers/deletes (`stopPicks`, `stopPicksOf`, `StopPicks`, `line_stop_picks`) match master 100%; all Done commands are allowlisted in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) / [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L305) and fit the App logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)); test scene copies `t3348_one_track_pair_on_double_stops_both_ways` ([perdir_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/perdir_tests.rs#L184)) with a 2-try stop rule.

## Goals
- T-8126 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L449).
- goals: none further away

CHECK: PASS WITH FIXES

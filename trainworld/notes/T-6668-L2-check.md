VERDICT: simplest
Deleting the entire update-retry path (`load_older`, `retry` list, `MendOut.retries`, `retry_legacy`, `legacyRetry.ts`, `isOlderRelease`) and gating `far_end_lines` on the existing `level <= save::OLD_CYCLES` constant ([saves.rs:181](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L181), [saves.rs:255-257](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L255-L257)) makes load depend only on save bytes and level without regressing 0.4.x saves or adding a new save level/mark.

2. edit time ok
Load does strictly less work (no `retry` list above `OLD_CYCLES`, no `mend.retries`, no post-load `retryLegacy` edits, and `far_end_lines` no longer scans saves above `OLD_CYCLES`); no per-edit, preview, or trial work is added ([saves.rs:190-192](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L190-L192), [saves.rs:221-226](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L221-L226), [saves.rs:255-257](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L255-L257)).

3. derived state: none
Removes derived state (`TrackApi.load_older` at [wasm.rs:285](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm.rs#L285), `MendOut.retries` at [mend.rs:19](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L19), `legacyRetryGame` at [legacyRetry.ts:6](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/legacyRetry.ts#L6)) and adds none.

4. visible: as asked
Matches Anita's 12-15/12-16 calls: 0.4 saves convert as before (without post-load `retryLegacy` edits), beta saves above level 73 load as saved without update retries, and `lineInspector.legacyTurnTip` ([en.json:1385](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1385)) already omits any mention of update retries.

4b. limits: ok
No fixed speed or memory numbers in stop rules; `held-saves.mjs` compares against pinned routes with level <= 73 held unchanged. The removed rule clause (D6's update retry) and test (`t6353_stopped_line_retried_once_per_update`, [mend_tests.rs:321](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L321)) are named with what they held up.

5. gaps: missed doc lines in [ui-panels.md:399-401](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L399-L401) still say the legacy-turn alert explains "a newer version may try again" and disappears "when an edit or a successful retry removes it"; update those alongside line 419. Minor: the readers table omits `set_load_older_update` at [mend_tests.rs:328](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L328) (inside the deleted `t6353` test), and D6's code column at [track-rules.md:173](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L173) still says "(alert and scheduling in T-6300)" where "scheduling" was `legacyRetry.ts`. All other readers (`load_older`, `retry_legacy`, `load_retries`, `run_free_off_history`, `free_off_history`, `FreeAll`, `retryLegacy`, `legacyRetry`, `isOlderRelease`, `far_end_lines`, `mend_old_cycles`), test edits, and done commands check out against master; no edit-pricing path or new off-by-default mode is added.

6. goal T8 still untrue: D6's v0.4 turning rule remains until landing 3, and T8's 30% rule reduction spans the track-rework line; held by T-6668 (landing 3) and the other T8 tasks.
goals: none further away

CHECK: PASS WITH FIXES

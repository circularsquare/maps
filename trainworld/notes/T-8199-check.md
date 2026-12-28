1.
VERDICT: simplest
Extending the sim's hour window by `LATE_MAX_S` (20 minutes) reuses the single existing trip-list and boarding-hour pipeline (`sim/src/track/wasm/trip_memo.rs:94`, `sim/src/track/wasm/service.rs:157`, `sim/src/track/wasm/boarding.rs:96`) instead of copying late rows out of the prior hour on the page and re-syncing them after edits.
rule: a late train stays on the map across the change of hour for as long as it can still be drawn (up to 20 minutes late); exceptions: none.

2. edit time ok
No whole-world scan inside a loop, no skipped cache, and no whole-save work on edits (`TripMemo`, `baysKept`, and `Boarding::hour_blocks` still recompute only changed lines). Step 1 builds changes 1–3 alone and runs `node trainworld/checks/edit-work.mjs <tree> --saves typical` then `--saves big` against master before the rest, with a concrete fallback (apply the 20-minute lookback only to lines the guard can hold, excluding `lineCars < 1` per `app/src/map/trainGuard.ts:261,321,642`, then recount and stop if still worse).

3. derived state: none
No new cache, table, or synced copy. `LATE_MAX_S = 1200` is one constant in Rust (`sim/src/track/params.rs`) and TS (`app/src/map/profiles.ts`), checked for agreement at startup in `app/src/workers/clockPanic.ts:212` alongside `SLOTS` and `PROFILE_VARS`.

4. visible: as asked
Late trains stay drawn, clickable, followable, and inspectable across the hour change; no new UI or player-facing text.

5. limits: ok
Step 1 compares `edit-work.mjs` against master in the same run (no fixed speed or memory threshold). No refusal, penalty, or `docs/track-rules.md` row is added, removed, or loosened.

6. gaps: one allowlist fix in Done.
- **Fix**: `npm run test:ts --prefix trainworld/app` ([T-8199-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8199-plan.md#L56)) is refused for both Gemini and Claude workers by `ts_test_form` / `_ts_test_refusal` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L211), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L678-L681)), which require a single `src/<path>.test.ts` argument. Replace it with `node trainworld/checks/ts-test.mjs` (allowed via `checks_scripts()` at [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305)) or explicit test file paths (`npm run test:ts --prefix trainworld/app src/workers/clockPanic.test.ts`, `src/map/trainFollow.test.ts`, `src/workers/clockBays.test.ts`).
- **Verified**: all other commands (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/edit-work.mjs`, `node trainworld/checks/gates.mjs --change fix`) are allowed and fit the `Edit speed` budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)); all `TrackApi` hour-list readers match ([TrainInspector.tsx](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/app/src/ui/inspector/TrainInspector.tsx#L115-L122), [overlay.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/app/src/map/overlay.ts#L356), [trainGuard.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/app/src/map/trainGuard.ts#L667-L716), [boarding/hour.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/sim/src/track/boarding/hour.rs#L139-L150), [edit_fuzz.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/sim/src/bin/edit_fuzz.rs#L522)); `Boarding::hour`/`hour_kept` ([boarding.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/sim/src/track/boarding.rs#L976-L991)) are only called by `boarding/tests.rs` against `svc.trips(epoch, epoch + 3600.0)`; `t7409_each_trip_names_its_next` ([handover_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/sim/src/track/service/handover_tests.rs#L112-L158)) is already under `docs/track-and-service.md` "Trains on a running line" (no new track test); `blueprint_tests.rs:625` and `boarding/tests.rs:1991` are the two tests comparing `trips`/`boarding_hour` against `[epoch, epoch + 3600)`; changelog area `track` is valid ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)); master's game-check result (2–4 min missing, [T-8188.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8188/trainworld/notes/T-8188.md#L98-L100)) and the 2-run stop rule are present.

## Goals

T-8199 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L127-L129).
goals: none further away

CHECK: PASS WITH FIXES

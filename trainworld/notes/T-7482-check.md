VERDICT: simplest
Moving each beta save once from `anitabuilder-beta` into `anitabuilder` with a `from-beta:<beta key>` receipt in the same transaction leaves one store and deletes `listOtherDbCloudIds`, `isBetaAccountGame`, `is04AccountGame`, the `otherIds` state/effects, and the live "Copy from beta" branches ([T-7482-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7482-plan.md#L18-L45), [T-7482-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7482-plan.md#L141-L148)). Keeping both databases readable forever would duplicate lock names and storage paths across every save operation.

2. edit time ok
Only storage, menu/saves UI, account sync, and `deploy.py` are touched; no track-edit, sim, or demand hot paths change. `moveBetaSaves()` runs once per page on the main thread and exits immediately when `anitabuilder-beta` does not exist ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L964-L975)).

3. derived state: none
`from-beta:<key>` is a one-way idempotency receipt (intentionally kept even after main-DB deletes), and the left-behind beta slot list is computed once per page load for reload-gated notices and hiding those account ids.

4. visible: as asked
Beta saves join the main list automatically and "Copy from beta" is removed per Anita's 12-22 words ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L576-L578)); the three new start-menu lines cover only locked/full/unreadable edge cases. Leaderboard ranking and 8800's one-time move are already queued as `Ask Anita:` items ([T-7482-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7482-plan.md#L13-L14)).

5. limits: ok
No fixed speed/memory stop rules and no track rule rows. The deleted `deleteVersions` and `fetchAccountGame` beta guards ([accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L155), [accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L176-L185)) are explained: they prevented live from double-tying or deleting beta-DB saves, which are now moved into main or hidden from `accountOnly` via `moveBetaSaves()`'s returned ids.

6. gaps:
- **Both beta DBs in `makeRoom` and `removeOnStart`**: [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L811) (`makeRoom`) and [accountGames.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L306) (`removeOnStart`) currently take a single `otherSaveDb()` / `OTHER_SAVE_DB`. Switching `BETA_SAVE_DB` to `"anitabuilder-beta-0.6"` would miss `"anitabuilder-beta"` during `withRoom` eviction and sign-out removal unless both DBs are explicitly covered there (and `StartMenu`/`SavesPanel` gate "Copy from" on `BETA_BUILD`; note [saveRun.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/saveRun.tsx#L137) also reads `OTHER_SAVE_DB` for beta cloning).
- **Missing master results for existing checks & budget**: the plan ran nothing ([T-7482-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7482-plan.md#L16)) and lists 8 existing checks ([T-7482-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7482-plan.md#L163-L167)) with no master results for `t1826-saves`, `t2850-main-menu`, `t3395-saves`, `t2614-cloud-fail`, or `t1832-keep`, and cites `T-7476` for `held-saves`, `t3734-two-tabs`, and `t3302-player-saves` failing on master — whereas [T-7476.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7476.md#L5-L15) says that nightly run was polluted by mid-run landings and its remaining failures are unsorted. Record master's result for the save checks the worker will run (and drop `held-saves` and `t3302-player-saves`, which test track/sim load rather than slot storage).
- **`deploy.py` allowlist & done command**: `deploy.py` is in `REFUSED_SCRIPTS` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L85)), so a worker cannot execute it directly; specify verifying the `deploy.py` changes via `py_compile`/`ruff check` or a `python -m unittest` test, and name the exact done command. (Note: all named `checks/*.mjs` scripts are allowlisted for Claude/Gemini; `t7482-beta-merge.mjs` matches `agy_more_allow` at [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L373), though not Codex's static `checks_scripts()` list.)
- **Minor details**: `trainworld/app/src/i18n/messages/` has **15** non-English translations (not 14, [T-7482-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7482-plan.md#L109)); in `settleSlot` ([cloud.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/cloud.ts#L459-L460)), clearing stale `WHY_NEWER` must run before the early `return false` when `!edited && g.rev === rec.rev` (and when `!g`).

## Goals
No `{goal:...}` tag on T-7482 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L576)).
goals: none further away

CHECK: PASS WITH FIXES

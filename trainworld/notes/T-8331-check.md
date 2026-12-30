VERDICT: simplest
1. Removing the separate conversion bar and feeding conversion's `leftOf` time into the single `Wait` (`job`) via `tickWait` in [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L290-L316) deletes the second bar (`Converting extends BarPlace`, `LoadProgress.count`, `demandClient.ts` `!convertedAt()` reset) instead of patching around it.
   rule: one load has one loading bar and one percent that only goes forward from picking the save until the clock starts, with old-save conversion as part of that wait; exceptions: none.

2. edit time ok
   Only loading-card progress and whole-game load handoff ([demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L54-L60), [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L290-L337), [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L430-L434), [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L675-L680)) are touched; no edit path or whole-world scan is affected.

3. derived state: none
   Drops `Converting`'s `BarPlace` (`best`/`anchor`) in [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L47-L62) and `LoadProgress.count` in [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L39); `tickWait(job)` already computes the bar fraction and time left fresh each tick ([loadBarCore.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loadBarCore.ts#L18-L28)).

4. visible: replacing the separate conversion bar and `{done}/{of} stations`/`lines` count with one forward-only bar and percent reverses Anita's 12-11 T-6244 design and waits for her yes (already flagged in [T-8331-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8331-plan.md#L4) and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L411)).

5. limits: ok
   No fixed speed or memory stop rules, no track rule rows or refusals touched, and no test limits removed.

6. gaps: i18n removal list, changelog area, and `--experimental-strip-types` caveat
   - **Readers & i18n files:** Code readers match the plan (clean up unused imports: `BarPlace` in [loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L16), `barPlace` in [demandProgress.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L11), `convertedAt` in [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L61)). However, deleting `loadBar.convertStations` and `loadBar.convertLines` must also remove them from [context.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/context.json#L1697-L1698) and all 14 `trainworld/app/src/i18n/sources/*.json` files (not only `messages/*.json`), or [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L122) and [i18n.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/i18n.mjs#L212) will fail.
   - **Master claims & budget:** Verified `stationsAhead` precedes `openNetwork` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L382-L392)), `demandClientMemory.ts` reads `lastWait` ([demandClientMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientMemory.ts#L774)), `load-bar-model.mjs` already tests rising `left` ([load-bar-model.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/load-bar-model.mjs#L73-L80)), `player-typical` is in [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L2-L7) with master's T-8323 result cited, and the proof fits the App logic / UI budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118-L119)).
   - **Commands & changelog:** `npm run check --prefix trainworld/app`, `node trainworld/checks/load-bar-model.mjs`, and `node trainworld/checks/i18n.mjs` are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495-L506); note I am unsure whether the host Node enables type-stripping by default (since [smoke.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/smoke.mjs#L564) passes `--experimental-strip-types` to both, which `codex_rules` in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L506) does not include before the script path). Also name the changelog `--area` (e.g., `bug` or `other` with `--fix` per [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L60)).

## Goals

No goal id is in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L411)'s head tag.
goals: none further away (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); conversion behavior and load performance are unchanged).

CHECK: PASS WITH FIXES

VERDICT: simplest

1. Teaching `isBackupOf` and `backupSlot` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1615-L1621)) to recognise `old-model-<slot>` reuses the existing backup listing, restore, deletion, beta-move, and damage-rescue paths with no migration, no new writes, and no second model kept beside the new one.
   - rule: A game converted from v0.4 lists its kept v0.4 original under "other versions" like a browser backup, and Open converts it again as a new version without changing the original or anything built since; exceptions:
     - shown even when no player edit happened since conversion (`editOf(b) === editOf(s)`): **keep** (without it, a player who opens a 0.4 save, sees stopped lines, and builds nothing cannot see the original to reconvert later).
     - another backup of the same slot with the original's exact save time is omitted: **keep** (without it, a 0.4 autosave or account replacement shows two rows for the same save time).
     - fallback version tag `"v0.4"` when `releaseOf(undefined, at)` returns none (a 0.4 tab left open after 0.5.1): **keep** (without it, the row has no release tag to distinguish it from a 0.5 backup).
     - browser-only (not uploaded) and deleted if the converted slot it came from is deleted: **keep** (matches every other browser backup; moving or uploading it would add a separate path).

2. edit time ok
   - None of the touched functions (`isBackupOf`, `backupSlot`, `besideSlot`, `listBackups`, `groupVersions`, `versionFacts`) run during track/line edits, previews, or trip calculation.

3. derived state: none
   - `SlotBackup.original` is read directly from the key prefix in `listBackups` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1490-L1498)); no cache, table, or copy is added.

4. visible: as asked
   - Matches Anita's 12-23 ask ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L120)): one standard row under "other versions" with the existing `"A backup in this browser"` hover ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1968)) and no new controls or strings (`"v0.4"` is only a release-tag fallback).

5. limits: ok
   - No fixed speed/memory stop rules, no removed penalties/rules/test limits, and no track rule changes.

6. gaps: missing master results for the two existing game checks the worker will run (`t1826-saves.mjs` and `t3395-saves.mjs`)
   - **Master check results**: [T-7593-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7593-plan.md#L3) notes nothing was run, so the Done list ([T-7593-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7593-plan.md#L75-L80)) lacks master's current pass/fail result for `t1826-saves.mjs` and `t3395-saves.mjs` (note also `t3395-saves.mjs` builds and starts `../shonei-server` on `127.0.0.1:8083`, [t3395-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3395-saves.mjs#L73-L96)).
   - **Readers & callers**: all readers checked and compatible — `isBackupOf` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L915), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1153), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1491)), `backupSlot` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L355), [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L467)), `listBackups` ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L284), [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L231), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1592), [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L200)), `groupVersions` ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L464), [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L232)), and `versionFacts` ([SavesPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L291-L339); `"v0.4"` passes through `releaseOf` and `compareRelease` in [release.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/release.ts#L13-L38) and [ReleaseTag.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ReleaseTag.tsx#L4-L8)).
   - **Master claims, allowlist, fixture, budget**: all cited files, symbols, doc headings ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L922-L1009), [ui-panels.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-panels.md#L1284-L1300)), and the existing Tokyo 0.4 fixture (`checks/fixtures/t3302-tokyo-day60.save`, [t1826-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1826-saves.mjs#L192)) exist; all Done commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L296-L306) / [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L496-L507) (verified by reading; this session cannot invoke Python); save checks + 1 screenshot fit the budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L185-L193).

## Goals
- T-7593 carries no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L119).
- goals: none further away

**Fix before launch:** record master's result for `node trainworld/checks/t1826-saves.mjs` and `node trainworld/checks/t3395-saves.mjs` in [T-7593-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7593-plan.md#L75-L80).

CHECK: PASS WITH FIXES

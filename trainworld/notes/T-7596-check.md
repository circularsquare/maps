VERDICT: simplest

1. Building copies once with their own `backups` and `counted` in [versions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/versions.ts#L71-L147) so `VersionsLine`, the closed line, both delete questions, and `deleteVersions` all read the same objects is the simplest model, keeps no old model beside it, and drops the clock-only hiding rule (`editOf(b) !== editOf(s)` at [versions.ts:106](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/versions.ts#L106)) that caused counts to disagree with deletes.
   rule: Each saved version lists its own backups indented beneath it with no trash button, deleting a version or game states how many backups go with it, and automatic backups older than 30 days are deleted; exceptions:
   - 0.4 originals (`old-model-...`) are never deleted by the 30-day rule — **keep** (explicitly requested in [TASKS.md:773](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L773); without it players lose their pre-conversion save).
   - Damaged, unreadable, unchecked, or newer-version slots keep their backups past 30 days — **keep** (requested in [TASKS.md:773](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L773); without it a damaged save could lose its last recovery copy).
   - 30-day deletion waits until a newer save of the same copy is at least 1 day old — **keep** (already flagged as `Ask Anita:` at [T-7596-plan.md:174](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L174); without it returning to a save after 30 days deletes pre-session backups on the first autosave).
   - Backup count is omitted ("its backups" / "all backups") until both browser and account lists are known — **keep** (avoids blocking delete or showing a wrong count while loading or offline).
   - Unreadable slots have no Open and no trash button — **keep** (existing T-6420 protection at [SavesPanel.tsx:329-332](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L329-L332) so recoverable backups under them are not deleted).

2. edit time ok
   None of the touched files run during track/line edits, previews, or trip calculation. `dropOldBackups()` runs in the clock worker at most once a day per page after an autosave writes its backup, never at start, and unpacks only slots that have an old backup to delete ([T-7596-plan.md:48-53](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L48-L53)).

3. derived state: none
   `Version.backups` and `Version.counted` are recomputed in `groupVersions` from the current slots, `useBackups`, and `accountList`; `useBackups` ([SavesPanel.tsx:279-288](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L279-L288)) is an existing read-through hook whose refresh trigger is simplified to slot publishes and `slotChannel`.

4. visible: as asked
   Indented backups with no trash button, the `Backup` label, backup counts in the closed line and delete questions, and 30-day automatic deletion all match [TASKS.md:770-773](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L770-L773). The one addition (1-day grace period for returning players) is already marked `Ask Anita:` at [T-7596-plan.md:174](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L174).

5. limits: ok
   No fixed speed or memory stop rules, and no track rules. Removing the clock-only backup hiding rule ([versions.ts:104-106](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/versions.ts#L104-L106)) is justified in the plan ([T-7596-plan.md:14](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L14): hidden backups were still deleted, making counts wrong).

6. gaps: three small items to fix in the plan before launch:
   - **Master check results missing:** [T-7596-plan.md:1](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L1) notes nothing was run, so the plan does not include master's result for `t3395-saves.mjs`, `t1826-saves.mjs`, or `t3734-load-gap.mjs` (it instead asks the worker to record master's result first at [T-7596-plan.md:139](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L139)).
   - **Missed assertion in `t988-cloud.mjs`:** [t988-cloud.mjs:287](file:///C:/Users/anita/projects/maps/trainworld/checks/t988-cloud.mjs#L287) asserts `/^Delete this version from your account\?$/` on `oldGame` (`gid`), which already has an account backup from rev 1 after C's rev 2 upload ([t988-cloud.mjs:251](file:///C:/Users/anita/projects/maps/trainworld/checks/t988-cloud.mjs#L251)); that question will now include its backup count and should be listed under expected result changes alongside line 359.
   - **`biggestStations` detail in Step 4:** `biggestStations` ([SavesPanel.tsx:361-364](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L361-L364)) is in Production files ([T-7596-plan.md:159](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7596-plan.md#L159)) but not mentioned in Step 4; since `group.others` will hold only copies, Step 4 should note that `biggestStations` must also inspect each copy's `.backups`.
   - Verified clean: all readers of `Version`, `GameGroup`, `isLastGood`, `groupVersions`, `groupHeads`, `listBackups`, `onAccount`, and `slotChannel` ([saveRun.tsx:114-127](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/saveRun.tsx#L114-L127), [SavesPanel.tsx:30-637](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/SavesPanel.tsx#L30-L637), [StartMenu.tsx:18-279](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L18-L279), [accountGames.ts:167-196](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/accountGames.ts#L167-L196)), all master claims (including `t988-cloud.mjs:373` expecting `of 64 MB`), all Done commands against [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L294-L382), and the save-checks budget exception ([CLAUDE.md:193](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L193)).

## Goals

T-7596 has no goal tag in [TASKS.md:770](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L770).
goals: none further away

CHECK: PASS WITH FIXES

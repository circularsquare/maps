1. 
VERDICT: simplest
   In [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L70-L75), `postDiagram` already computes `none` and `c` and already uses `c || none` for `cut: true` (:75). Sharing one `cut = !!(c || none)` for both `whole` (:73) and `cut` (:75) adds no second path, cache, or fallback.
   rule: Share network always draws and sends the whole network, whatever cities are ticked on the schematic (including none), without changing what the schematic shows; exceptions: none.

2. edit time ok
   `postCfg.diagramWhole` is `true` only while a share waits ([view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L959), cleared at [:948](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L948) and [:1271](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L1271); on T-8524, also cleared immediately in [view.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/diagram/view.ts#L1004) as soon as `whole` arrives with the schematic closed). Normal edits do zero extra work. On a big save, `diagramGraphs(diagramIn, ...)` runs only when a share or daily update asks, and with `["none"]` it skips building any cut graph (`graphs = []`), so it is lighter than sharing with chosen cities today.

3. derived state: none
   `cut` is a local boolean in [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L71-L75) already sent on the message; no new stored or cached state is added.

4. visible: as asked; controls: none new
   No new controls or game strings. Changelog area `community` with `--fix` matches [changelog-style.md](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L12). (One unintended visible flash when the schematic is open with `["none"]` is listed under gaps below.)

5. limits: ok
   No fixed speed/memory stop rule, no removed penalty/refusal/limit, and 0 track rule rows touched.

6. gaps: one minor UI/daily-update leak when the schematic is open with `["none"]`
   - **Open schematic + `["none"]` flashes "Calculating diagram":** When the schematic is open with no city ticked, `shown` is `null` and `plan` is `[]`. During a manual Share or a silent daily update ([community.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/community.ts#L349-L366)), layout worker `progress` messages hit `if (!shown) diagramProgress.value = e.data.share;` ([view.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/view.ts#L1016-L1019); T-8524 [view.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/diagram/view.ts#L1023-L1026)), showing the `"Calculating diagram"` status bar ([DiagramButton.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/DiagramButton.tsx#L145-L148)) on the empty schematic (cleared by `compose()` between regions, then re-shown on the next region). **Fix:** guard with `plan.length` (`if (!shown) { if (plan.length) diagramProgress.value = e.data.share; }`) in `diagram/view.ts`, list `diagram/view.ts` in Production files, and check in step 3 of the game run that the canvas stays empty and `diagramProgress` stays `null`.
   - **Daily update path verified:** On T-8524, [dailyShare.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/dailyShare.ts#L62-L91) calls `makeShare` -> `diagramForShare` ([community.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/game/community.ts#L301)), which currently times out after 5 minutes (also leaving `postCfg.diagramOn` / `diagramWhole` true because `whole || !cut` at [view.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/diagram/view.ts#L1004) is false) and retries every hour (`RETRY_MS`). With `whole` sent, both closed-schematic (`lite: true`, `diagram` turned off immediately at `:1004`) and open-schematic (`compose()` leaves `shown = null`) paths complete and resolve `shareReady` ([view.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8524/trainworld/app/src/diagram/view.ts#L726-L734)).
   - **Readers, master claims, allowlist, budget:** All cited files/lines, `postDiagram`/`diagramWhole` readers ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1182-L1196), [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L161), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L1173)), `cutLines` null-return cousins ([cut.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/cut.ts#L51-L64)), [second.js](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8524/second.js), [player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L90), and the App logic testing budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)) match.

## Goals

No `GOALS.md` goal id in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L214-L216)'s head tag.
goals: none further away

CHECK: PASS WITH FIXES

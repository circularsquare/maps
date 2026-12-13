VERDICT: simplest
`currentZones` ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L417-L462)) is already the single owner of zone-id migration on load for every other zone-keyed header field (`cities`, `opened`, `demandFine`, `demandBuilt`, `demandCosts`, `start`, `home`, `regions`, `stars`, `goals`, `notes`). Mapping `fares.cityScales` (and `schematic`) there keeps one owner while `cityFares` ([clockFares.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFares.ts#L64-L68)) stays a validator; no other `SaveHeader` field is zone-keyed ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L96-L198)).

2. edit time ok
`currentZones` runs once per save open ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L310)), never on edits, trials, or previews. It adds one linear pass over `h.fares.cityScales` and `h.schematic`.

3. derived state: none
Multiples stay stored once under their current zone id in `fares.cityScales` (and zones in `schematic`); after one load all keys are registered, so a second `currentZones` is a fixed point.

4. visible: also preserves a saved `schematic` filter naming a removed zone to its successor (same fault in `currentZones`, flagged as optional to drop); otherwise as asked.
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L585-L587) asks for `fares.cityScales` and the save-load-save check; `schematic` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L368), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1683)) is a one-line cousin fix in the same function.

4b. limits: ok
No stop rule uses a fixed speed or memory number, and no penalty, rule, or test limit is removed.

5. gaps: one minor test-wiring detail in [t3567-line-fare.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3567-line-fare.mjs#L70-L118): after removing "Gap" (id 0) and importing save 1, "Fare Test" renumbers from id 1 to id 0 and sits at `1.50x`, so the existing 10x / US$1,000 steps that follow must re-read `lineNum` by line name (now `0`) and check `1.00x` before setting `1.50x` (or omit the stale `1.00x` check after import).
- Readers verified by `git grep`: `currentZones` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L310), [removed-zone-ids.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/removed-zone-ids.mjs#L54-L67), [recent-builds-lod.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/recent-builds-lod.mjs#L63)), `cityScales` (all 13 files match the plan's list), and `schematic`/`NO_CITIES` ([clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L368), [sharedSave.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/sharedSave.ts#L67), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L367), [saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L1683)).
- Nothing deleted; no edit-pricing path touched; done commands and fixtures match master.

CHECK: PASS WITH FIXES

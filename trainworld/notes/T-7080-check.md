VERDICT: simplest
Storing `estimate?: true` on `DemandView` ([demand.ts:74-103](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts#L74-L103)), written only by `fillNewZones` when `!s.rough` ([demandClientPublish.ts:401-429](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L401-L429)) and read only by `ownFigures` (used by `unsettledZone` and `roughSoon`), avoids derived state and repair loops. Every non-carry writer builds a fresh view from `d.view`/`view` (which never carries `estimate`), while carries (`{ ...v, ... }`) preserve it automatically.

2. edit time ok
`ownFigures` is one `Map.get` lookup. `dispatch` ([demandClientSolve.ts:253-254](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L253-L254)) keeps plain `shown.has(id)` so edits during a zone-opened solve do not become barrier solves. The focus pool only runs for a viewed/selected estimate zone under existing limits (`FOCUS_MAX_ZONES`, 1 worker).

3. derived state: none
The mark lives on the `DemandView` object it describes and disappears when any real view replaces it.

4. visible: as asked
No new controls or strings. Panning to an estimate-only city starts the focus pool, showing the existing "Calculating trips in `<city>`" tag ([StatusTag.tsx:63](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StatusTag.tsx#L63)) and zone bar ([demandProgress.ts:150-159](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L150-L159)) until its focus figures land. The bare-copy case is deferred to an Ask Anita.

4b. limits: ok
The stop rule compares tree vs. master in the same run (no fixed speed or memory number). No penalty, rule, or test limit is removed. 0 track rule rows added or rewritten.

5. gaps: two omitted (safe) sites in the plan's readers table
- `sideOver` ([demandAside.ts:377-378](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandAside.ts#L377-L378)) is missing from "City view writers": line 377 carries existing city views (`{ ...v, ... }`, keeps `estimate`) and line 378 writes fresh side-job views (`{ ...view, ... }`, clears `estimate`). Safe, no code change needed.
- [zoneLoading.ts:176-178](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/zoneLoading.ts#L176-L178) is missing from `"has a view" as "something to draw"` (`!shown.has(id)` for `nearbyZones` grey fill). Safe to keep as-is; once the focus pool starts, `zoneLoads` drives the bar and grey fill via [demandProgress.ts:150-159](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProgress.ts#L150-L159).
- All other readers/writers, `checks/`/`tools/`, done command, and fixture checks match the code; no off-by-default setting or edit pricing step is added.

6. goal P3 still untrue: a reached city showing its bare (no-rail) copy still waits for the whole save (T-4359); held by nobody (plan asks Anita whether to file it)
goals: none further away

CHECK: PASS WITH FIXES

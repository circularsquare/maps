VERDICT: simplest
Replaces three arrival-order-only drop points ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L68), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1021), [pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L430-L435)) with one shared `heldBy` helper in `clickMap.ts`, avoiding the diagnosis's duplicate row copy in `pending.ts` and leaving `trackDraw.ts`, `openUnder`, and `stationTool.ts` untouched. Step 0 confirms the trigger on her real save before any edit and stops if `takePatch` refused the patch instead.

2. edit time ok
`clickNetIn` ([clickMap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/clickMap.ts#L66-L74)) and `pendingTaken` ([pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L424-L449)) check only laid patch/piece edge ids with O(1) `edgePts.has` lookups; `takeStateNow` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1014-L1022)) checks `patchLog` edge ids via `edgeOf` ([worldDiff.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/worldDiff.ts#L136-L147), binary search / cached map). No whole-world scan inside a loop.

3. derived state: none
`clickMap.ts` (`patches`, `view`) and `clockClient.ts` (`patchLog`, `patchedWorld`) are existing derived stores; the plan only adds immutable arrival metadata (`anchor`, `at`) to patch entries and unifies their drop condition behind `heldBy`.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L221-L223): blueprint track stays drawn and pickable for station placement after switching tools; no new UI or player text, one changelog fix item.

4b. limits: ok
Step 0's stop rules ([T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L55-L60)) use no fixed speed or memory numbers; no penalty, rule, or test limit is removed, and the backstop reuses existing `ARMED_MAX_MS` ([pending.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pending.ts#L109)).

5. gaps: two minor fixes needed (readers table verified complete against master: `clickNetIn`, `patches`, `patchClickNet`, `patchLog`, `pendingTaken`, `ARMED_MAX_MS`; no off-by-default setting and no pricing/charging step added)
- Anchor check in `pendingTaken`'s `clickMap.ts` variant: [T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L20) drops patches by order alone when the draw anchor changes, because local `Float32Array` points cannot be laid at another anchor. The `pendingTaken` variant ([T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L66-L67), [T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L75-L76)) must apply the same anchor check (against `on?.anchor?.version` / the patch's anchor) so an entry's old-anchor `pieces` are not left drawn at shifted local coordinates by [aheadShow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/aheadShow.ts#L35-L44) after `clickNetIn` clears `view`.
- Step 0 / Done probe wording: [T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L51-L52) clicks the station with `act.hover` + `act.press` (not `act.placeStation`), then [T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L52) and [T-6766-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6766-plan.md#L132) ask for "`act.placeStation`'s answer" / "`act.placeStation` ok"; verify the placed station node on segment 2's edge from the settled world/log instead.

6. goal P1 still untrue: the wait after an edit still grows with save size (5-6 s worker block after a pause on North America, station preview and hover waits on Asia); held by T-6767, T-6763, T-6764.
goals: none further away
None of T1-T9, L1-L4, P1-P3, or D1-D5 in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L43) is made less true.

CHECK: PASS WITH FIXES

1.
VERDICT: simplest
- Extending [lineRunning.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRunning.ts#L36-L51) with `idleWhy(id)` and having `idleLines` derive from it keeps one owner for both faded bullets and the panel alert, while replacing the duplicate `st.status === "planned" && nStops >= 2` check at [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L874) with `why?.kind === "notBuilt"`.

2. edit time ok
- `idleLines` already loops `w.lineStats` in a `computed` ([lineRunning.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRunning.ts#L36-L51)); checking `l.stops.length < 2` and `st.status` before `trainsNowAt` does no more work per line than today (less for non-running lines). `RailLineInspector` calls `idleWhy(l.id)` once for the selected line and already subscribes to `clock.hour.value` via `lineSeconds` at [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L556-L557).

3. derived state: none
- All four reasons are computed on read from existing `world.value`, `rowTrainsShown`, `rowWeekendShown`, `rowHeadwayShown`, `clock.hour.value`, and `routeFaults.value`; no new fields or signals are stored.

4. visible: as asked
- Matches Anita's 12-19 request in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L385-L387) (one red alert row under `LineSub` for `< 2` stops, broken, not constructed, or no trains set; unchanged on running lines and broken lines). Unasked extras (bus/ferry panel, bullet hover text, yellow warning mark, unnamed-gap sim work) are kept out under "Not asked for".

4b. limits: ok
- No fixed speed or memory stop rules, no penalties/rules/test limits removed, and 0 track rule rows added or rewritten.

5. gaps: none
- Readers verified by grep match the plan's table: `idleLines` ([lineRunning.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRunning.ts#L36-L54), [trackTagRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackTagRows.ts#L229)), `isIdleLine`/`IDLE_TIP` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L39-L42)), `trainsNowAt` ([lineRunning.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRunning.ts#L43), [LinesTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LinesTab.tsx#L234), [GroupInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/GroupInspector.tsx#L56), [stationLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/stationLines.ts#L58)), `routeFaults`/`faultText`/`brokenIssueText` ([LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L869-L882), [TroubleList.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L77-L161)), and `rowLabel` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L301), [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L908)).
- Fixture `artifacts/trainworld/scratch/d-stops/trainsworld-tashkent-day-1.save` exists; done command matches the App logic budget (`npm run check`, `i18n.mjs`, one game run, `gates.mjs`); no new off-by-default mode or edit pricing step; `idleLines` membership and set identity stay identical so [t1792-idle-bullets.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t1792-idle-bullets.mjs) and callers do not break.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L385) carries no goal tag. No track rules, refusals, rollbacks, map drawing, demand, or edit/load performance paths are affected, so no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) moves further away.

CHECK: PASS

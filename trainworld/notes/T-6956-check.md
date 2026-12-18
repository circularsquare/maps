VERDICT: simplest
The figures are already stored per-run (T-6879) and nothing new needs to be stored; centralising `runStops`, `run0Stop`, `run0Cover`, and `backLoadAt` in [lineRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRuns.ts) removes the duplicated `paired(...) ? row[n - 1 + (n - 2 - k)] : 0` copies across the six readers.

2. edit time ok
`backLoadAt` is O(1) on mirrored lines (`!backRun`) and only scans run 1 on asymmetric exact lines. [demandLayers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L85-L140) keeps `numsKept` (`:103`) and `busiestKept` (`:134`), both already keyed on `st` (which carries `backRun`); [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L63-L74) reads one line on hover.

3. derived state: none
All readers derive from `l.stops`, `LineStats.backRun` ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L672)), and the demand layout rows.

4. visible: as asked
Only exact-stops lines with an asymmetric way back change; mirrored lines are byte-for-byte identical.

4b. limits: ok
No fixed speed or memory stop rules, and no penalty, rule, or test limit is removed.

5. gaps: two fixes needed before launch
- **`demandSteps.ts` layout shape is wrong in the plan:** the plan says `localStep` reads `backRun.stops` from `fresh` ("which `demandClientPublish` already passes in `fresh`; the layout type names `backRun`"). In master, `Solve["layout"]` ([demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L234), built in [demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L163)) has **no** `backRun` field — an asymmetric line is split into two rows (`{ id, stops }` and `{ id: "${id}:back", backOf: id, stops: br.stops }`), and [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L574-L575) maps those rows directly by `l.id`. Fix: either pass `foldedLayout(fresh)` / `foldedLayout(was)` ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L437-L442), reading `returnRow?.stops`) from `demandClientPublish.ts` (and add `demandClientPublish.ts` to Production files), or have `localStep` look up `layoutNow.get(`${id}:back`)` / `layoutWas.get(`${id}:back`)`.
- **Stale `dm` length guard in `stretchDay`, `dailyRiders`, `lineNumbers`, and `ComplexMap`:** [demandLayers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L68-L69) and [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L65-L66) currently pass `dv?.lines.get(lineId)?.backCount` to `lineLoadsFor`. Once `backLoadAt` indexes the row using `st.backRun`, both must pass `backRun?.length` to `lineLoadsFor` (and [demandLayers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L108) / [ComplexMap.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ComplexMap.tsx#L34) should pass `st?.backRun?.length, dm` to `figuresFit`), otherwise an edit that changes `backRun` before demand finishes will accept a stale `dm` and index out of bounds (`NaN`).
- Verified against `git grep`: all readers of `paired`, `dailyRiders`, and `stretchDay` match the plan's table; `test:ts` exists in [package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L15); no new off-by-default mode/setting; no edit-pricing path touched.

6. goals: none further away
T-6956 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L387-L390). Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no Track, Lines/trains on the map, Performance, or Demand/world data goal is made less true, and no refusal or rollback is added.

CHECK: PASS WITH FIXES

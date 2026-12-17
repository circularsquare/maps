VERDICT: simplest
Moving `tablesForRuns` and `complexOfNodes` into an `ahead.late()` hook after `postTrackAhead` on one-go builds (`!pieces`, i.e. `!posted.net`) touches two code files ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L686), [network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L259-L264)), adds no stored/derived state, and keeps the drawn output identical. Gating T2–T4 on measuring re-saved NYC against v0.4.7.2 during T1's held bench is also the simplest split.

2. edit time ok
Edits always run with `pieces = rowsCanGo() = !!posted.net = true` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L866), [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L926)), so they keep today's order, piece yields, and caches (`runTables` at [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L536), `complexOfNodes` at [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L904)).

3. derived state: none
`r` and `ns.complexOf` are mutated only inside the synchronous `!pieces` `stateSteps` build before `buildLines` / `buildStationsRest` read them; nothing outlives the build.

4. visible: as asked
Track and stations show sooner on big-save loads; lines and drawn geometry are unchanged (digest-checked); no new controls, rules, or player text.

4b. limits: §3's Gate uses fixed numbers (`9.2 s`, `9.2–9.9 s`, `over 10 s`, derived from 12-16's `7.7 s`) instead of `1.2x` the same held run's `v0.4.7.2` `map` time ([T-6269-next-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-next-plan.md#L47-L50)). T1's own stop rule compares with master in the same run (`limits: ok` for T1), and no penalty, rule, or test limit is removed.

5. gaps:
- **Gate dist path does not exist:** [T-6269-next-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-next-plan.md#L47) names `artifacts/trainworld/perfbench/dist/v0472`, which is missing; the actual directory is `artifacts/trainworld/perfbench/dist/v0.4.7.2`.
- **`lapT` attribution in `networkStepsFrom`:** [network.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L259-L264) resets `lapT = performance.now()` at `:262` right before `buildLines`, whose first lap is `lap("lines.setup")` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L934)). Calling `ahead?.late()` after `:262` would charge ~1.1 s to `n.lines.setup`; call `ahead?.late()` before `lapT = performance.now()` (or reset `lapT` right after it).
- **`cxOf` shifted from `buffers` into `state`:** Today `complexOfNodes` runs at [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L965), after `t1`, so `cxOf` (~0.23 s) is counted in `buffers`, not `state` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L991-L993)). Adding all of `lateMs` (`sSamples` + `cxOf`) to `cs.timing.state` and subtracting it from `buffers` moves `cxOf` into `state` and could trip step 1's stop rule if `cs.timing.state` is compared to master's (also clarify whether step 1's "state ms" is `laps.mjs:35`'s total wall time or `cs.timing.state`). Move only `sSamples` from `buffers` to `state`, leaving `cxOf` in `buffers`.
- **Readers table slip (no code impact):** [T-6269-next-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6269-next-plan.md#L92) lists `clockMain.ts:965` as the only caller of `complexOfNodes`, missing [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L66) (`postDiagram`, runs after `postState`) and [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L59) (`lineRelated`). Neither runs mid-build when `!pieces`. All other readers (`tablesForRuns`, `r.samples`/`r.lineTable`/`r.sampleSide`/`r.sampleBend`/`r.bends`, `s.complexOf`, `buildState`, `service` fast path) and fixture files (`resaved-nyc.save`, `resaved-tokyo.save`, `t921-montana-4lines-converted.save`) check out.

6. goal P2 still untrue: T1 moves only NYC's `track` preview (full `map` unchanged), and P2 also covers NYC's trip calculation, Tokyo and Belgrade loads/edits, and players' big saves; held by T-6269 (Gate / T2–T4), T-6260, and T-6596 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L117-L125)).
goals: none further away

CHECK: PASS WITH FIXES

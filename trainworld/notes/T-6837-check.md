VERDICT: simplest
Narrowing `samePhasesOf` and `sameMetaOf` in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L317-L340) to the fields that `lineTrainSpeeds`, `phaseFinder`, `speedAt`, and `phaseDelta` actually read (`count`, `len`, and phase words `s, v, a`) avoids new state, protocol fields, or sim changes; keeping `speedPhases` as a 4-word `subarray` copy avoids re-indexing `phaseDelta` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L211-L228), [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L341-L360)).

2. edit time ok
Removes work on edits that retime far lines without changing `s, v, a` (skips `speedPhases` copy, `phaseDelta`, and `lineTrainSpeeds`' keep walk in [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1385-L1416)). No new loop scans, no skipped cache gates, and no whole-save work added.

3. derived state: none
`LineSpeeds.ph` and `LineSpeeds.meta` already exist ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L618-L632)). Leaving older `t` words in `LineSpeeds.ph` cannot go stale because no reader of `cache.speeds` reads `t` (only `samePhasesOf` at `:1374` and `phaseDelta` at `:1393`, which already skips word 0 at `:220`).

4. visible: as asked
Nothing drawn changes; removing an end stop (and any edit that retimes far lines without changing train speeds) shows up faster.

4b. limits: ok
Step 1's go/stop uses the class (b) vs (a)/(c) share, and Step 3's stop rule compares `w.speeds` and `n.speeds` median against master in the same `bench_hold.ps1` session ([T-6837-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6837-plan.md#L54-L69))—no fixed ms or memory threshold. No penalty, rule, or test limit is removed.

5. gaps: none
All readers in the plan's table match master by grep: `samePhasesOf` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L327), called only at `:1374`), `sameMetaOf` (`:317`, called only at `:1369`), `LineSpeeds.ph` (`:1374`, `:1391`, `:1393`, stored `:1415-1416`), `LineSpeeds.meta` (`:1369`, `:1393`), `phaseDelta` (`:211-228`), `phaseFinder` (`:292-305`), `speedAt` ([networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L19-L29)), and `push_phases` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L762-L775)). `checkNet` under `?patch=check` ([clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L322-L352)) compares the cached build against a full build from scratch. Done command (`npm run check`, `gates.mjs --change fix`, one NYC `?patch=check` game run, and one `edit_bench` session on `T-007-real-nyc.save`) matches the "Edit speed" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L184). No new off-by-default option and no edit pricing step.

6. Goals
Note: T-6837's head line in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L219) has no `{goal:...}` tag (`[P2]` is priority, though the plan cites P2 as tagged). Evaluating P2 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L34)):
goal P2 still untrue: NYC end-stop drop still has band-geometry and shared-apply gaps (and station build gap); held by T-6807 and T-6806.
goals: none further away

CHECK: PASS

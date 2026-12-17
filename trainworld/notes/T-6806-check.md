VERDICT: simplest
Adding `begun: boolean` (`!!f.job`) to `GoesAheadEnv` and gating only the `stationName` clause in [clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L138-L153) via [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L194-L196) is minimal (2 production files, 1 check, 1 doc) and avoids the regressions of making `stationName` `"wait"` (stalls `namePatch` up to `HOLD_MS` during quick station clicks, breaking [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L981-L983)) or dropping its `later` call (leaves already-read rows unnamed).

2. edit time ok
`begun` is a single `!!f.job` check at [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L195). When `stationName` arrives mid-build, [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L433-L437) finishes the remaining pieces of `f.job` in one block instead of discarding `f.job` in `standAside` ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L206-L212)) and rebuilding rows and network from scratch; the follow-up `later` is light (`net: false`, [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L984)).

3. derived state: none
`begun` is read directly from `f.job` at the call site ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L195)) and never stored.

4. visible: as asked
Stations show up faster; if a name lookup lands after the network build has begun, the label arrives a few ms later in the light `name: true` state (already possible when lookup finishes after the network state). No new UI, text, or behavior.

4b. limits: stop rule in [T-6806-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6806-plan.md#L123-L126) uses a fixed historical speed number ("within 20% of live 0.4.7.4 (85-93 ms in T-6801's passes)") as its "Done when" threshold while only reporting same-run master beside it.
Fix: define the step 3 stop rule relative to same-run master (e.g. matching T-6801's live/master ratio on the same run) or compare against a same-run live 0.4.7.4 dist build, rather than fixed ms from an earlier run. No penalty, rule, or test limit is removed.

5. gaps: none
Verified by search: every reader of `goesAheadRule`, `GoesAheadEnv`, `goesAhead`, `f.job`, and worker `stationName` matches the plan's readers table ([clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L195), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L194), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L425), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L433), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L474), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L977-L985), [t5495-clock-msg-table.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5495-clock-msg-table.mjs#L211-L244)). `--only station` and `--steps` (`stateTiming.fromApply`, set at [clockFollowUp.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUp.ts#L94)) are valid in [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L300) and [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs#L585). Done commands, docs ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L275-L278)), and fixture are complete; no mode/setting or pricing step is added.

6. goal P2 still untrue: loading and other edits (undo, panel rows, group drop end stop, Tokyo, NYC load) remain outside 20% of 0.4.7 ([T-6801-bench-pass2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6801-bench-pass2.md#L37-L38)); held by T-6260, T-6596, T-6275, T-6311, T-6804, T-6805, T-6807 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L121-L210)).
goals: none further away
No track, line, demand, or performance goal is regressed, and no refusal, rollback, or undo is added.

CHECK: PASS WITH FIXES

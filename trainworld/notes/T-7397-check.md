1. Does a simpler model exist?
VERDICT: simplest
Grouping the four worker-result fields into `SolveGot` with `replaceSolve` called from the `cur` and `fsolve` setters makes the invariant structural and deletes the ad-hoc clearing loop at [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L309) and `refreshDays`'s log search at [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L231-L232). Passing `seg` directly to `CellLevels` ([cellIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cellIndex.ts#L278)), using `WeakRef<DemandView>` in [attractionMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/attractionMarks.ts#L111) and [airportMarks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/airportMarks.ts#L47) (matching `lastMain` in [snapIndex.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/snapIndex.ts#L51)), and cutting `ptsFrom`/`drawFrom` links at `posted.net` ([clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L308)) each remove the retaining edge directly with no old path kept beside the new one (except `perf_bench.mjs` reading `got?.byRound ?? byRound` so it can still measure older builds).

2. edit time ok
`replaceSolve` is an O(1) object swap on solve start, `CellLevels` avoids closure allocation, `WeakRef.deref()` is O(1), and `cutEdgeLinks` deletes two `WeakMap` entries per post while `pointsSetSince` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L499-L504)) and `drawSetSince` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L512-L517)) stop at `m === was` (`posted.net`), keeping incremental diffs O(|dirty|).

3. derived state: none
`settled` already exists at [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L90-L99) and is already updated in `settle()`; adding `version`, `layout`, and `results` from the same final solve replaces `refreshDays`'s lookup into `log` with no new sync point.

4. visible: as asked
No new UI, text, or unasked player-visible change; the optional commuter-bubble 3-vs-6 cap is parked as an `Ask Anita`.

5. limits: ok
The stop rule ([T-7397-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7397-plan.md#L137-L144)) compares against master's 12-minute figures (`+48.8 MB` grids, `+29.2 MB` marks, `+157.8 MB` page arrays) and a structural invariant (`<= 2` log entries holding arrays). No penalty, rule, test limit, or track rule row is added or removed.

6. gaps: none
- All grepped readers of `results`, `byRound`, `clusterRes`, `partsIn`, `cur`, `fsolve`, `settled`, `CellLevels`, marks' `at`, and `ptsFrom`/`drawFrom` match the plan; `pointsSetSince`/`drawSetSince` are called only in [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L270) and [clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L289), and `receive` already deletes summed `partsIn` keys at [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L624).
- Commands fit the **Loading, memory** budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L189)) and pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208) (`ts_test_form`, `checks_scripts`, and scratch `.mjs` under `--tree t7397` at [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L334) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L693)). Both [heap_diff.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7397/heap_diff.mjs) and [quantify_m12.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7397/quantify_m12.mjs) exist and use the real beta save; master's 12-minute baseline is recorded.
- Minor factual note (non-blocking): [T-7397-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7397-plan.md#L145) says T-4233's notes record `t3303-local-fares.mjs` failing, whereas [T-4233.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4233.md#L29) records it passing after T-4233's fix; skipping it in this tree is still right since only its field name changes and it is outside the budget row.

## Goals

goal P1 still untrue: fixes long-session memory growth, while edit-wait scaling with save size is still held by T-7228, T-7229, T-7231, T-7236, T-7311, T-7313, T-7343, T-7414, T-7415, T-6946, T-6948, and T-7103 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L134-L188), [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L36)).
goals: none further away

CHECK: PASS

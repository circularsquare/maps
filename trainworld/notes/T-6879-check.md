VERDICT: simplest
Storing run-shaped figures once per run (`(n0 - 1) + (n1 - 1)` loads, `n0 + n1` board/alight/arrive) in [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L486-L533) and [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L712-L755) with one `game/lineRuns.ts` helper replaces the five `stopS[0].length === n && stopS[1].length === n` checks and the `2 * (n - 1)` guards without inventing fake stretches. For symmetric lines (`n1 === n0`, no `backRun`), the layout is byte-for-byte identical to today, keeping their income unchanged.

2. edit time ok
`runsOf` and `figuresFit` are O(stops) per line; `lineGeo` ([moneyRules.ts:332-360](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L332-L360)) and `scalesOf` ([moneyRules.ts:366-383](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L366-L383)) stay cached per line with `backRun` stations in the key; `readHeavy` ([stateRowsParts.ts:658-688](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L658-L688)) only runs on touched lines whose stamp in [touched.rs:112](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L112) already hashes `line_exact_asymmetric` and `line_back_run_stops`.

3. derived state: none
`LineStats.backRun` / `ClockLine.backRun` is a direct snapshot read of `TrackApi.line_back_run_stops` beside `stopS` in [stateRowsParts.ts:658-688](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L658-L688) and is already invalidated by [touched.rs:112](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L112).

4. visible: as asked
Asymmetric exact lines with `n1 != n0` earn and display fares on both runs instead of $0 and their Profit view stretches turn from red to their real colour; symmetric lines' income is unchanged.

4b. limits: ok
No fixed speed or memory numbers; symmetric lines are checked for exact equality against master's `incomeFor` and `baseTrips` in [moneyRules.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.test.ts#L57-L102); no penalty, rule, or test limit is removed.

5. gaps: two missed readers marked "Not readers" in [T-6879-plan.md:31](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6879-plan.md#L31) (plus two small implementation notes)
- [TrainInspector.tsx:84,88](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L84-L88) reads `dm?.loads[p]` and checks `loads.length !== 2 * (n - 1)`. On master, `loads.length` is `2 * (n0 - 1)` so run 0 trains display their riders; after T-6879 changes `loads.length` to `(n0 - 1) + (n1 - 1)`, this check will fail and regress every train on an asymmetric line to "Calculating...". **Fix:** move `TrainInspector.tsx:88` into "Guards only" (use `figuresFit`).
- [TrainStops.tsx:43,47,93](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L43-L47) (`alightShares`) reads `dm.board[p]` and `dm.alight[p]` directly at `r * n + k` and assumes `n` stops on both runs (and line 93 reverses `line.stops`). **Fix:** add `TrainStops.tsx` to "Guards only" in T-6879 (guard `run === 1` when `n1 != n0`) and to New task A for full `backRun` support.
- Worker notes (already in plan, worth explicit care):
  - [demandSteps.ts:86](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSteps.ts#L86) indexes `b[2 * n - 1 - k]` with no length check; when `n1 < n0`, that reads `undefined` and turns `ridersPerDay` into `NaN`, so the planned guard there must cover line 86 too.
  - In [moneyRules.ts:170-186](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L170-L186) (`lineBaseScale`) and [moneyRules.ts:366-383](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L366-L383) (`scalesOf`), keep the symmetric fast path when `backRun` is absent so floating-point addition order stays bit-identical for the exact-equality pin on symmetric lines.
  - [clockPatchLines.ts:58,75](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L58-L75) checks `row.backStops` / `api.line_back_stops`; check `row.backRun` / `api.line_back_run_stops` alongside it if a patched edit can change `backRun`.
- All other readers (`profitEstimate.ts:105` sums over `b.length` safely; every other reader of `.loads`/`.board`/`.alight`/`.arrive`/`tripStarts`/`lineFiguresIn`/`lineLoadsFor`/`stopS[`) are in the plan's table. Done command, fixture, and tests are ok; no new off-by-default mode; no edit-pricing step added.

6. goals: none further away
No goal tag on T-6879 ([TASKS.md:369-371](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L369-L371)). The change adds no refusal, rollback, track/rendering rule change, or performance regression.

CHECK: PASS WITH FIXES

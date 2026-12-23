VERDICT: simplest

1. One owner (`TrackApi::line_run_rates`, [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L127-L141)) already prices a line's trains per period; sharing a 2-line `weekdayCost` helper in [runningCost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/runningCost.ts) between [profitEstimate.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/profitEstimate.ts#L38-L40) and [pointsRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pointsRules.ts#L176-L185) and deleting the old sim sums (`running_cost`, `running_cost_period`, `running_cost_with`, `set_line_run_factors`, `line_run_factor`, [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L154) `running`) leaves no second model beside it (the `running_cost_period` fallback in [old-save-survey.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/old-save-survey.mjs#L99) is only for reading historical 0.4 WASM builds until T-7506 deletes that tool).
rule: A line's points are scaled by fares divided by weekday running cost (capped at 1) using the same running cost as profit, including trains finishing their last trip after service ends; exceptions: none.

2. edit time ok
   - Landing A replaces `runPerKm` + a `PERIODS` loop in [pointsRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pointsRules.ts#L176-L185) with `weekdayCost`, and drops `coverFor`'s unused `pair` map and `clockWorked.ts`'s `runNow`/`keptRun`.
   - Landing B removes the 10-period `running_cost_with` loop in `fleets_and_running` ([kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1082-L1090)) and `run_factor` tracking from every edit refresh, verified with `edit-work.mjs`.

3. derived state: none
   - `LineDemand.runCost` already exists ([demand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demand.ts#L58), [clockDemand.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L540), [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L215)); `FedLine` forwards it while dropping `tph` and `cars`. Landing B deletes `Kept.running`, `Kept.lines`, `LineMoney.run_factor`, and `TrackApi.run_factor`.

4. visible: Landing A changes points on loss-making lines that stop at night (typically 1–3% lower, up to ~10% on long ferries) and lines with changed service hours, with no new text or controls; the plan already gates Landing A on `Ask Anita` while Landing B (nothing visible) can build now.

5. limits: ok
   - No fixed speed or memory stop rule (section 4's stop rule checks only that existing Rust running-cost test numbers do not change).
   - Every deleted test assertion is named with the deleted function/state it covered ([runningCost.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/runningCost.test.ts#L41-L43), [blueprint_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#L283-L289), [kept_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept_tests.rs#L91-L92), duplicate [ferry_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry_tests.rs#L71)).
   - [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L142) R96 only updates its `Code` cell; its rule text stays 18 words (limit 30).

6. gaps: none
   - Callers verified by `git grep`: every reader of `runPricesOf`, `runPerKm`, `RunPrices`, `busRunKm`, `BusRates`, `keptRun`, `runNow`, `FedLine.tph`/`.cars` (only [pointsRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/pointsRules.ts#L179) among clock-worker rules), `running_cost`, `running_cost_period`, `running_cost_with`, `set_line_run_factors`, `line_run_factor`, `fleets_and_running`, `note_lines`, and `run_factor` is accounted for in the plan. `boatRunKm` is still read by [MoneyTab.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/MoneyTab.tsx#L264).
   - Master claims verified: [clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L116) casts `FedLine` to `DemandView`; `artifacts/trainworld/scratch/t6215/fetched/trainsworld-helsinki-day-114.save` exists; `c1002` is in [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L223) and `fares` is in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58); [util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs) and [edit-work.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/edit-work.mjs) exist.
   - Worker commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L209) (`npm run check`, `npm run test:ts --prefix trainworld/app src/game/<name>.test.ts`, `agent_cargo.py test`/`wasm`, `edit-work.mjs`, `gates.mjs`, `play.mjs`) and fit the testing budget in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L183-L189). No new Rust track tests are added.
   - Minor implementation note (not a gap): `line_run_rates` returns US$ while `running_cost_period` returned US$M ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L123-L141)), so [old-save-survey.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/old-save-survey.mjs#L99) needs `/ 1e6` and [frontier.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/frontier.rs#L405) drops `* 1e6`.

## Goals

- T-7481 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L473-L476)) carries no `{goal:...}` tag.
- goals: none further away (no track rules/refusals, line drawing, save conversion, or demand rules change; P1 improves slightly by removing `kept.rs` running-cost sums).

CHECK: PASS

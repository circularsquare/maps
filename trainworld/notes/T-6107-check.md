VERDICT: simplest
1. Pure deletion of code that has been unreachable since T-5687 (`build_line` always passes `part: None` in [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L327)). Splitting Landing 1 (sim, WASM, worker/map/diagram/invariants) from Landing 2 (UI `LineInput` readers) keeps each under the 90-minute cap without a shim because `LineInput.planStops` and `stopStart` are already optional ([types.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L112-L113), [clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L507)).

2. edit time ok
Removes dead per-line/per-edge `runs_on` checks ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L504), [spacing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/spacing.rs#L194), [kept.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1130), [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L381)), three WASM calls per line in snapshot/patch reads ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L614-L617), [clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L56-L70), [touched.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/touched.rs#L95)), and the extra `planPath` loop in [stateRows.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRows.ts#L404-L412). No new scans.

3. derived state: none
Deletes `LineSvc.part` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L179)), `Heavy`'s four plan fields ([stateRowsParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsParts.ts#L123-L126)), `ClockLine`'s four plan fields ([protocolState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolState.ts#L342-L345)), and `LineEntry`'s three offset fields ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L574-L577)).

4. visible: as asked
Nothing visible changes; every deleted branch was dead after T-5687. No player strings, changelog items, or doc changes.

4b. limits: ok
No fixed speed/memory stop rule and no penalty, rule, or test limit removed. Restated Rust asserts keep the same coverage ([tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L247-L349), [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L2245-L2254)); `## Deletes` parses only Landing 1's `symbols:` and `net lines: <= -100` ([deletes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/deletes.mjs#L21-L37)).

5. gaps: none
Independent `git grep` across `sim/`, `app/`, `checks/`, and `tools/` matches every entry in the plan's Readers table (including comments checked by `deletes.mjs`, such as [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L561) and [t5262-line-jumps.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5262-line-jumps.mjs#L354-L381), both in Landing 1's file list). All callers, binaries (`edit_fuzz.rs`, `frontier.rs`), Rust/TS tests, and done commands (`agent_cargo.py wasm` before `npm run check`, `test:ts` paths matching [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L160)) are covered; no new fixture or pricing step is added, and there is no semantic overlap with [T-6017-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6017-plan.md).

CHECK: PASS

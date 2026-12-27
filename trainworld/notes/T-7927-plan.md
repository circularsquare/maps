# T-7927: the app reads a line's train type from the sim

This is part B of notes/T-7581-landing4-plan.md: read that plan first. Its rule, "The model", "Saves", section "B" and the runs listed for B under "For all three" hold here.
Its checks (notes/T-7581-landing4-check.md and T-7581-recheck.md, 12-26) cover all three parts; their fixes are in the plan.

Build part B only. T-7929 is in; T-7928 follows.
Done when: the app asks for the type everywhere it asked whether a line is high speed, every figure is as on master, no string changes, and grep finds no `line_fast`.
Opus. Line numbers in the plan are from 12-26: T-7959, T-7983 and the part before this one moved them, so find each place by its name.
T-7983 (upkeep by country) and T-7981 (the Modes window) landed meanwhile: money.ts, moneyRules.ts, regionRules.ts, stretchMoney.ts and ui.ts are newer than the plan.

## Production files

- `trainworld/app/src/game/boarding.ts#*`
- `trainworld/app/src/game/bridge.ts#*`
- `trainworld/app/src/game/fleets.ts#*`
- `trainworld/app/src/game/format.ts#*`
- `trainworld/app/src/game/lineFigures.ts#*`
- `trainworld/app/src/game/money.ts#*`
- `trainworld/app/src/game/moneyRules.ts#*`
- `trainworld/app/src/game/newHeadway.ts#*`
- `trainworld/app/src/game/regionRules.ts#*`
- `trainworld/app/src/game/stretchMoney.ts#*`
- `trainworld/app/src/game/vehicle.ts#*`
- `trainworld/app/src/game/lineActions.ts#*`
- `trainworld/app/src/game/ui.ts#*`
- `trainworld/app/src/game/types.ts#*`
- `trainworld/app/src/map/aheadShow.ts#*`
- `trainworld/app/src/map/lineAhead.ts#*`
- `trainworld/app/src/map/lineTool.ts#*`
- `trainworld/app/src/map/lineToolAhead.ts#*`
- `trainworld/app/src/map/networkLines.ts#*`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#TrainLength#TrainType#RailLineInspector`
- `trainworld/app/src/ui/inspector/LineTopSpeed.tsx#*`
- `trainworld/app/src/ui/inspector/LineMoney.tsx#*`
- `trainworld/app/src/ui/MoneyTab.tsx#*`
- `trainworld/app/src/diagram/graph.ts#*`
- `trainworld/app/src/workers/clockEdits.ts#*`
- `trainworld/app/src/workers/clockDemand.ts#*`
- `trainworld/app/src/workers/clockSnapshot.ts#*`
- `trainworld/app/src/workers/stateRowsParts.ts#*`
- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/workers/editTraits.ts#*`
- `trainworld/app/src/map/buildSound.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/workers/clockPatchLines.test.ts#*`
- `trainworld/sim/src/bin/edit_fuzz.rs#*`
- `trainworld/sim/src/bin/frontier.rs#*`
- `trainworld/sim/src/track/wasm/ramp_speed_tests.rs#*`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#*`
- `trainworld/sim/src/track/wasm/tests/line_tests.rs#*`
- `trainworld/sim/src/track/wasm/touched.rs#*`
- `trainworld/sim/src/track/wasm/money.rs#*`

Beyond these: tests that only follow a rename.

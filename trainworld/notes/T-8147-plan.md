# T-8147: A stop added after a station goes right after it

**After the check (T-8147-check.md):** The closed exact lap case uses `scenes::double_ring()`; the Edit stops run uses the same shape from docs/test-scenes.md. If something doesn't reproduce in 2 runs, stop and report the shape you need.

Read-only plan, 12-28. `master` at `5fe07daad`, T-8055 in `.tw-trees/t8055b`, T-7783 A at `origin/claude/t-7783-a` (`1a499e981`). Line numbers below are T-7783 A unless marked master. No tests run.

## Simplest model

The circuit already stores stops and waypoints in running order. Inserting a stop immediately beside a named place needs no distance calculation. Use the existing insertion slot. No new state or repair after insertion.

## Now [R]

- `trainworld/TASKS.md:358-360` and `trainworld/notes/T-7783-plan.md:3,182-185` settle the scope. Stops only. D4 already says this on master (`trainworld/docs/track-rules.md:112`).
- Master `trainworld/sim/src/track/wasm/platforms.rs:512-555`, `add_exact_stop_after_in`, leaves the split unspecified after a station.
- **T-7783 A does part of this.** `trainworld/app/src/ui/inspector/ExactStops.tsx:98-104,127-132` sends the place, including `before` for reversed waypoint rows. `trainworld/sim/src/track/circuit.rs:211-221`, `gap_beside`, supplies the precise slot beside a waypoint. Beside a station it still supplies `None`.
- `trainworld/sim/src/track/wasm/platforms.rs:506-518,534-538`, `put_stop_by_in`, passes that `None` to `recut` on an open exact line, or uses `update_runs` elsewhere.
- `trainworld/sim/src/track/ring.rs:209-240`, `recut`, chooses the least added distance without a split. `trainworld/sim/src/track/circuit.rs:408-413`, `passed_before`, even puts a waypoint before the stop on a tie.
- `trainworld/sim/src/track/wasm/vias.rs:240-248`, `via_slot`, shares `gap_beside`. Changing its default would change waypoint additions too.

## The rule

A stop added after a station comes before all waypoints in its outgoing gap. Beside a waypoint it keeps the exact requested position. Ordinary map clicks and adding waypoints keep their present search.

## Steps

1. In `put_stop_by_in`, keep the simple-line eligibility check at lines 506-507 **before** resolving the missing slot. A simple line still accepts this operation only beside a waypoint.
2. Resolve the slot once there. Keep a supplied slot. After a station use zero. For `before` a station use the number of that hop's waypoints, available from `Circuit::vias` (`circuit.rs:224-227`).
3. Give `recut` `Some(slot)` in every candidate at line 513. Replace the match at 535-538 with `d.circuit.insert_stop(r, hop, slot, stop)` (`circuit.rs:336-341`).
4. Leave `gap_beside`, `via_slot`, ordinary stop insertion, routing refusals and the app alone. The existing documentation already promises this (`trainworld/docs/track-and-service.md:1820-1821`).

## Tests and changed results

- Extend `waypoint_row_insertion`, `trainworld/sim/src/track/wasm/vias_tests.rs:390-434` (master `:299-340`). Use its exact-line cases on both runs, immediately before the existing insertion before the first waypoint.
- With `[first,last]` present, add `stop` after `place_of(&t,l,run,0)` using `put_stop_by(...,false,stop,2,255)`. Compare with adding before the first waypoint from the same starting state. Undo between attempts.
- Require the same acceptance or refusal. On success both hops must be `(stop,to)` in their original order. On refusal the original stops and waypoints must remain. The existing fixture explicitly identifies distance as preferring `first` before `stop` at line 424.
- On master the corresponding calls use `add_exact_stop_after` with `None` versus `Some(0)`. Expected difference before the fix is the split or acceptance. I haven't run the fixture to establish which. Require a demonstrated failure before landing.
- Keep the existing successful insertion after the first waypoint at lines 431-433, and the reversed and same-track waypoint cases at lines 408-422,435-450. Add a closed exact lap case with a waypoint in its first gap to exercise `insert_stop` independently of `recut`.
- No existing waypoint-addition expectation should change. No outstanding Anita or track-lead decision.

## Done when

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`  
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`  
`npm run check --prefix trainworld/app`  
`npm run test:ts --prefix trainworld/app src/game/exactRows.test.ts`  
`node trainworld/checks/gates.mjs --change fix`

In Edit stops, try both ways of the line and a circle. Add after the station, after the waypoint, then undo each. Confirm the waypoint button still chooses its existing position.

## Production files

- `trainworld/sim/src/track/wasm/platforms.rs#put_stop_by_in`
- `trainworld/sim/src/track/wasm/vias_tests.rs#waypoint_row_insertion`

VERDICT: simplest

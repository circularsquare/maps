# T-8214: A cable car counts as crowded only when full

**Call made mid-build, 12-28 23:30 (orchestrator, to t8214):** One correction to my decision: the plan's head is right about the trip panel. A ride by cable only never shows the crowding tooltip after this, so change no wording there; just say so in the report.

**Call made mid-build, 12-29 00:00 (orchestrator, to t8214):** Opus reviewed it (artifacts/trainworld/review/t8214-opus.md): the trip side is right; two readers were missed. (1) game/today.ts:170 counts a crowded stretch from CROWD_GRADES[0] (1.005), which a cabin can't reach now, so the hint today.shortStretch never shows for cabins: use the cabins' 0.95, and from the one place that holds it for the app, not a second copy; grep for every other reader of CROWD_GRADES or of 1.0 rated that a cabin meets. (2) wiki/full-trains.md: one sentence that everyone in a cable car sits, so a full cabin only adds waiting; rebuild the read copy. Neon's review is still running, I pass its points on if it has any. Then to the end: full Rust tests, WASM, typecheck, TypeScript tests, gates, one game look at a cable line that is full on one stretch (build a small one with play.mjs). Report, Fate: done.

**Call made mid-build, 12-29 00:01 (orchestrator, to t8214):** The gate opens when Neon's review is written, a few minutes more. Do the two Opus fixes now, with typecheck, TypeScript tests and the filtered Rust tests; leave the full suite, and report Code written. I resume you for the rest.

**Call made mid-build, 12-29 00:02 (orchestrator, to t8214):** Neon's review is in and passes, so the gate is open: after the two fixes go straight on with the full suite, WASM, typecheck, TypeScript tests, gates and the one game look, and report Fate: done. No stop in between.

**New modes, 12-28 (overrides step 2's 1.0):** the Traffic view and the stops diagram mark a cabin as full from 0.95, 9.5 of 10, the same mark T-8212's gauge uses (crush - 0.5). They read a mean over the hour, and one cabin with 9 riders in 300 would keep a cable that turns riders away under 1.0. One more test case: a stretch averaging 9.6 is marked, 9 isn't. Capacity and riders left behind stay as they are.

**After the check (T-8214-check.md):** Nobody stands in a cabin, so after this a ride by cable only has no crowding minutes and the trip panel never shows `tripInspector.crowdingTip` for it: say so in the report, change no wording (a full cable keeps `waitForRoom` and `fullWaitTip`). No extra penalty for a full cabin. Step 6's figures go into `a_boat_is_two_cars_and_no_bus` (demand/api/tests.rs), the test that calls `period_net`, not `every_network_input_reaches_its_field`. The game look uses a cable scene from docs/test-scenes.md; no figure diff in the tree, the landing runs it. If something doesn't reproduce in 2 runs, stop and report the shape you need.

## Now
- Wait for T-8212 on master (`trainworld/TASKS.md:245–247,251–253`). Its planned `vehicleRoom` gives a cabin ten seats, ten rated and ten maximum (`trainworld/notes/T-8212-plan.md:24–31,118–119`). That helper is absent from the master I read.
- **The suggested one-figure change would increase capacity.** `CABIN.riders_scale` is 10/240. `build` multiplies it by crush, and `LineSvc::rated` takes two thirds of crush (`trainworld/sim/src/track/params.rs:980–990`, `trainworld/sim/src/track/service/build.rs:544`, `trainworld/sim/src/track/service.rs:499–505`).
- `stretch_hours` divides by rated. `line_hour` marks stretches from 1.005 of rated (`trainworld/sim/src/track/boarding.rs:1004–1019,1605–1606`, `trainworld/sim/src/track/boarding/hour.rs:190–203`). At ten rated, a full cabin would never qualify.
- `averageLoad` and the track hover calculate capacity independently (`trainworld/app/src/ui/inspector/schedule.tsx:610–619`, `trainworld/app/src/map/stretchLoad.ts:43–53`). The dots consume rated shares (`trainworld/app/src/game/today.ts:115–123,140–150`).
- Demand receives cable kind and scaled cars (`trainworld/app/src/workers/clockDemand.ts:553–557`). `period_net` scales seats, rated and crush separately (`trainworld/sim/src/demand/api/pass.rs:20–34,49`).
- `crowd_factors` normally starts at max(seats, 70% rated) and divides by rated minus that start. Ten seats and ten rated would give a zero denominator (`trainworld/sim/src/demand/kernel.rs:373–375`, `trainworld/sim/src/demand/kernel/assign.rs:699–713`).

## The rule
**A cabin has ten places, all seated. Its rated load equals its maximum.** Seven riders means 70%, nine means 90%, ten means 100% and full. Other vehicles keep their current figures.

## Steps
1. Leave `CABIN.riders_scale` alone. In `LineSvc::rated`, return `self.crush()` for `Some(TrainType::Cabin)`. The service already holds the train type (`trainworld/sim/src/track/service.rs:281,581`).
2. In `line_hour`, use an inclusive 1.0 threshold for cabins and the existing threshold elsewhere. Pass the actual share through. The Traffic shader accepts a positive mark (`trainworld/app/src/map/rendererShaders.ts:492–497`).
3. Reuse T-8212's `vehicleRoom` for Average load, the crowding panel's fallback and capacity summary, the line capacity text and mode figures. Pass rated and crush into `stretchLoad` from `trackHover` instead of reconstructing them from cars.
4. Keep the existing dot colour scale. A 100% cabin uses the 100% colour (`trainworld/app/src/game/palette.ts:81–87`). No artificial 150% share to make it red.
5. In `period_net`, for `LineKind::Cable` set seats and rated equal to the computed crush. In `crowd_factors`, give an all-seated cable no standing penalty. Keep the existing capacity and left-behind calculation (`trainworld/sim/src/demand/kernel/stalls.rs:61`).
6. Update `trainworld/docs/demand-kernel.md:206–207`. **Anita's call** if she wants an additional penalty for waiting for a full cabin beyond existing left-behind costs. I recommend none. I can't predict the trip-count change without a run.

## Tests
- Extend `trainworld/sim/src/track/wasm/tests/fleet_tests.rs:438–495`. Assert `(rated, crush) == (10, 10)` before and after loading. Master gives approximately `(6.67, 10)`. Keep the scale expectation at line 600.
- Extend `trainworld/sim/src/track/boarding/tests.rs:1255–1270` with cabin stretches averaging 7, 9 and 10. Only ten appears in Traffic, with share 1.0. Keep the existing train threshold assertion.
- Extend `trainworld/sim/src/demand/api/tests.rs:1347–1376` with a cable of 10/240 cars. Expect `(seats, rated, crush) = (10, 10, 10)`.
- Extend `trainworld/sim/src/demand/kernel/tests.rs:272–289,1150` with loads below, at and above ten per departure. No standing penalty or nonfinite cost. Keep the six-second wait and capacity cap.
- Extend T-8212's planned `trainworld/app/src/game/boarding.test.ts` (`trainworld/notes/T-8212-plan.md:74`) with aggregate shares of 70%, 90%, 100%, capped at 100%, and unchanged train and bus controls.

## Done when
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
`npm run check --prefix trainworld/app` and `npm run test:ts --prefix trainworld/app src/game/boarding.test.ts`
`node trainworld/checks/gates.mjs --change feature`. In game compare a busy cable's gauge, dots, Traffic, hover and Average load against the same underlying loads. Record changes in trips and riders left behind.

## Production files
- `trainworld/sim/src/track/service.rs#rated`
- `trainworld/sim/src/track/boarding/hour.rs#line_hour`
- `trainworld/sim/src/demand/api/pass.rs#period_net`
- `trainworld/sim/src/demand/kernel/assign.rs#crowd_factors`
- `trainworld/app/src/game/boarding.ts#*`
- `trainworld/app/src/game/modeFigures.ts#trainRow`
- `trainworld/app/src/map/stretchLoad.ts#stretchLoad`
- `trainworld/app/src/map/trackHover.ts#*`
- `trainworld/app/src/ui/inspector/schedule.tsx#averageLoad`
- `trainworld/app/src/ui/inspector/CrowdingPanel.tsx#*`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#*`
- `trainworld/docs/demand-kernel.md#*`

VERDICT: simplest

Read-only review of master. No files changed and no tests or gates run. Expected failures above are inferred from the code.

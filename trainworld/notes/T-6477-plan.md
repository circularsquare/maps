# T-6477 plan: a stopped train's whole length lies on its track

Landing 2 of notes/T-6201-design.md, checked against master debade1d7 on 12-14, and written for master with T-6201 landed
(notes/T-6201-plan.md: rows hold sim points with a sideways distance, from `run_samples`). Read only, nothing was run.
Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**Goal:** a train stopped at any line end lies along its platform's track from front to back, and the map guesses no track
for it.

## What happens today
A run starts and ends at its stop, mid-platform at a through station, so half the train sticks out past its row. Three app
guesses fill that in: `lineTails.ts` (the piece most nearly straight on, along its centre line), `rowAt` (the other run's row
where `BAY_RUNS_ON`), and a straight line. The CPU has no `rowAt`, so at loop ends a train is picked where it isn't drawn.

## Invariant
**A row covers the track under the whole train at every moment of its trip. The app only measures along it.**
- The sim's row goes on past both ends of the run by a fixed lead, in whole sample steps.
- The lead is 200 m, four steps: half of `PLATFORM_MAX` (400 m). A train is no longer than its platform (`line_cars_cap`), so
  its overhang fits. One constant for every row: no number per row, and changing cars moves nothing.
- `lineTable`'s first sample stays the run's start, so distances along a run mean what they mean now. The lead's samples sit
  before the first and after the last.

**What the lead follows,** in this order:
1. **Trains carry on into the other run** (the test `line_run_rows` makes for `RUNS_ON`: same node, and not a turn back): that
   run's own entries. On a circle or balloon, the same run's other end, as `line_entries` already wraps its neighbours.
2. **Trains turn back there:** the platform's own track past the stop, from `platform_walk_from`, which already makes the
   line's Terminal rows in `line_polylines_in` step (b). Train and stroke then share one walk.
3. **Past the end of the track:** straight on. No train is there, because `endClear` keeps it inside at a dead end.

**Why nothing simpler works:** the smaller fix (set `RUNS_ON` only where nothing reverses after the last stop) keeps all three
guesses. Sending the exact overhang per line would make samples depend on the number of cars.

## Order of work
1. **Sim (Gemini Neon, about 45 min).** `run_samples` takes sample numbers below 0 and past the last one and answers them
   from the lead. One helper picks the lead's entries. Step (b)'s walk moves into a helper both call. Nothing reads it yet,
   so it can be its own commit with its own id.
2. **App (Astra, about 60 min).** Rows with leads, then the deletes.

## Changes, sim
- **wasm/polylines.rs**: `line_polylines_in` step (b)'s walk becomes a helper giving a run end's platform segments.
  Step (b) and the lead both read it.
- **wasm/service.rs `run_samples`**: the lead at both ends. A run that isn't a whole number of steps long keeps its short last
  interval, and the lead counts on from the run's end.
- **wasm/runrows.rs**: the "carries on" test becomes a function the lead reads too. `RUNS_ON_0` and `RUNS_ON_1` stay:
  `terminalEnds` still needs to know that no bay is there, and `checks/t5419-tallinn-invariants.mjs` reads them.
- **What must mark a lead as moved:** a platform made longer, a joint or a push in the half platform past the stop.
  - `note_moved` counts touched pieces under a run's entries. It must also count those under its leads, and extend the
    span to that end.
  - Its line is rebuilt already when its end station is touched (`lines_touched` on `t.stations`).
  - Where the lead is the other run, a move near that run's start marks this run's end too.

## Changes, app
- **workers/clockMain.ts**: rows with leads. `splice` and `checkSamples` cover the lead samples.
- **map/networkLines.ts `makeSamples`, `runSamples`**: a lead's samples take their stroke from the rows that draw that track
  (the other run's, or the Terminal branch row in `rowSegs`), so the slot and bends carry on past the end at every zoom.
- **Shader and networkEval.ts**: `lineAt` reads a distance from -200 m to the length plus 200 m. `lineAtX` goes, and its callers
  use `lineAt`. The side and slot read the same samples, so nothing is frozen at the row's end.
- **map/terminalBays.ts**: an end where trains carry on is a through end with no bay. `assignBays` writes the start
  distance from the other run's end for every through end, not only those, so a trip with no earlier trip in the
  window also stands at its stop.
- **One call for a train's drawn place**: `drawnTrip(renderer, trip, time)` in networkEval.ts fills in the slot, pitch and bay
  that each caller passes or leaves out today. Picking, follow, tips and the inspector call it.

## Readers, from a search
```
lineAtX          networkEval.ts:267 367 368 432 433   rendererShaders.ts:1436 1529 1548   curvedTerminus.test.ts
rowAt            rendererShaders.ts:1449 1521 1546 1547
lineTail, u_tail networkLines.ts:43 881 934 1298 1302 1316  network.ts:397  networkTypes.ts:265  networkEval.ts:7 271  clockPost.ts:160
                 renderer.ts:446 785  rendererDraw.ts:14 1050-1053  rendererShaders.ts:17 1364 1365 1434-1443
BAY_RUNS_ON      terminalBays.ts:199 409 417  rendererShaders.ts:16 1511 1512
runsOn           terminalBays.ts:237 273 408 417 422  clockBays.ts:38  runRows.ts:15 33  clockPatchLines.ts:93
                 t5419-tallinn-invariants.mjs:123  clockPatchLines.test.ts:133 253
lineTable first and count, as a range of samples
                 networkLines.ts runSamples, sameLayout, slotsSeen   networkEval.ts sampleSegment, strokeSpans, lineAt, laneAt
                 trainGuard.ts:1581   trainSlots.ts bendRows and rows   rendererShaders.ts lineAt, laneAt, u_slevel, u_fill
tripAt callers   pick.ts:477  cameraFollow.ts:33  networkTips.ts:76  TrainInspector.tsx:33  main.ts:1096
lineAt direct    trainSound.ts:464  platformCrowds.ts:172  stationLife.ts:105
```
Owners after this: the row (`run_samples`) for where the track is, `drawnTrip` for where a train is. The builder greps
`lineTable` again first: code that reads "first, count" as all of a row's samples must take in the leads, and code that
reads it as the run must not.

## Deletes
- `lineTails.ts`, `lineTail`, the tail texture and its unit, `TailLook`
- `edgeHeadingOut` and `continuingEdge` in `buildLines` (only the tails use them)
- `lineAtX` and the straight line past an end, `rowAt` with `contStart` and `contEnd`, `BAY_RUNS_ON`, the `runsOn` branches in
  `terminalBays.ts` and `clockBays.ts`
- `curvedTerminus.test.ts`. Its cases (a curve past a mid-piece cut, a split piece, no track beyond) move to Rust.

`endClear` stays for dead ends, where it keeps a train off the buffer.

## Left for their own tasks
- **A Terminal's other platform.** The slide (`acrossAt`) is an invented 50 m ease. It does something only where the platforms
  don't push the tracks apart. On spread tracks two trains stand on one platform, though capacity counts both. "Never off
  track" covers it. The sim already lists that platform's track and the scissors' legs (`terminal_alt_ends`). Trains would
  need an alternate end row and a way to pick it. That is a third landing of about 80 minutes, after this one, and it must
  name what happens at v0.4 turning, where no crossover exists to follow. It shouldn't be folded in here.
- **A train longer than the gap past its last stop** folds its nose back over itself at a mid-run turn (`build_run`'s `room`
  stops it at half the gap). It stays on its track. Letting the train use the whole gap where the neighbour is an
  ordinary stop would end it, but that moves trip times, so it needs its own figure diff. About 40 minutes, Neon.

## What the player will see
Trains stopped at a line's end lie along their platform's curve from front to back, also where the line carries on around a
loop. Clicking a train there hits it where it is drawn. Following a train in a zoomed out bundle centers on its colored
line. No new text. Changelog (track, fix): "fixed the front or back of trains drawn off the track at the end of a line".

**Not asked for**
- Should trains at a Terminal with spread tracks use both platforms on the map, through the real crossover?
- Where a line turns back with no crossover, its train slides over to the other track. Should it keep sliding?

## Edit time, load and memory
- **Memory:** 8 samples more per row. NYC has about 90,000 samples and 110 to 220 rows, so 1-2%. Out go 272 bytes a row.
- **Edit time:** two short platform walks per rebuilt line, the same ones its stroke makes. No whole-world scan.
  `rowTails` goes; it ran for every line on every network build.
- **Frame:** one texture and up to three row lookups per car fewer.
- **Stop rule:** `edit_bench` and `perf_bench` on NYC against master in the same run. Outside master's own spread: stop and
  report.

**Derived state:** the kept samples, as in T-6201, now with their leads. Same sync point, same `?patch=check` comparison.

## Done
- **Sim tests** (copy `double_line` and `quad` from wasm/tests/scenes.rs, and T-5459's shapes from curvedTerminus.test.ts):
  - at a through terminus on a curve, the lead lies on the Terminal branch rows' rail for the whole half platform;
  - the same with the platform across a joint and with the stop mid-piece;
  - at a loop end the lead is the other run's first 200 m, point for point;
  - her tram's shape (out past the platform, back, then carrying on) gives the next run's track, not a turn;
  - lengthening an end platform, and pushing a track past the stop, lists the run as moved, and patched samples equal whole.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `npm run check --prefix trainworld/app`
- **`checks/t4075-on-track.mjs`**: its "past a run's end" group becomes a must-pass at 0.5 m on Tallinn, Amsterdam and NYC, and a
  click at each standing train's front car picks that train. Only the slide to another platform is still printed.
- `node trainworld/checks/t2980-terminus.mjs` once, since it covers stands at ends.
- One screenshot each: Suurekivi põik standing, and a loop terminal like `artifacts/trainworld/t4816-loop-stand.png`.
- `node trainworld/checks/gates.mjs --change fix`

## Production files
```
sim
trainworld/sim/src/track/wasm/service.rs#run_samples
trainworld/sim/src/track/wasm/polylines.rs#line_polylines_in#line_entries
trainworld/sim/src/track/wasm/runrows.rs#line_run_rows
trainworld/sim/src/track/service/build.rs#note_moved#span_of
trainworld/sim/src/track/wasm/changed_tests.rs
trainworld/sim/src/track/wasm/polylines_tests.rs
app
trainworld/app/src/workers/clockMain.ts#splice#checkSamples#drawnLine#drawnBack#buildState
trainworld/app/src/workers/clockPost.ts#SAME_FIELDS
trainworld/app/src/workers/clockBays.ts#endLook
trainworld/app/src/map/lineTails.ts#*
trainworld/app/src/map/curvedTerminus.test.ts#*
trainworld/app/src/map/networkLines.ts#makeSamples#buildLines#LinesBuildResult
trainworld/app/src/map/network.ts#networkSteps
trainworld/app/src/map/networkTypes.ts#NetworkBuffers
trainworld/app/src/map/networkEval.ts#lineAt#lineAtX#sampleSegment#tripAt#pointAt#trainCarAt#drawnTrip
trainworld/app/src/map/rendererShaders.ts#POS_GLSL#TRAIN_VS
trainworld/app/src/map/rendererDraw.ts
trainworld/app/src/map/renderer.ts
trainworld/app/src/map/terminalBays.ts#BAY_RUNS_ON#TerminalEnd#terminalEnds#assignBays
trainworld/app/src/map/trainSlots.ts
trainworld/app/src/map/trainGuard.ts#laneAt
trainworld/app/src/map/pick.ts
trainworld/app/src/map/cameraFollow.ts
trainworld/app/src/map/networkTips.ts
trainworld/app/src/ui/inspector/TrainInspector.tsx
trainworld/checks/t4075-on-track.mjs
trainworld/docs/ui-map.md
trainworld/docs/track-rules.md
```
docs/track-rules.md: R40 says the whole train, not only its stand point.

## Overlap
- **T-6201** must be landed, both halves.
- **T-6473**: done by then. If it changes which rows join at a reversal, check the lead's choice against its rule.
- **T-6472**: no shared function.

## Estimate
About 105 minutes over two builders (sim 45, app 60), review 10-20 each. Similar: T-5852 (the same walk, Neon) was planned at
80-90, T-4075 took 80. If one worker takes both halves it is over the 90 minute limit, so keep the two commits.

VERDICT: simplest

# T-6201 plan: trains are drawn on the simulation's own track path

## Settled during the build (12-14, orchestrator 10; wins over the text below; reasons in notes/T-6480-diag.md)
- **T-6480: a train that reverses past a platform on a plain double stays on its own rail.** An entry whose neighbour in the same run is its own track
  run the other way has no partner: own rail, side 0 (`line_entry_pair`). Without it the side flips sign at the turn and the page's blend leaves the track by up to 2 m.
- **T-6480's rail test** compares the exact point the simulation holds (`SamplePt.own`) with the run's live rail, 0.1 m in every scene. A second test copies the
  page's reader every metre, at most 0.5 m off. Scenes and asserts: the note's part 4.
- **T-6480: a piece that is only cut again (a station placed on it) is in `Derived::rails` but adds no neighbours**, since cutting moves no rail or lead (Opus review, finding 3). Lines that are
  only on `rails` are marked through `note_moved` and not rebuilt (finding 2, the second option in T-6201-check item 5).
- **T-6201:** (a) at a Terminal, run 0 already starts on the arrival track, so "side times `acrossAt`" would draw trains on the wrong platform:
  compare with the row's own first track. (b) `trainCarAt` uses each car end's own side, not the centre's. (c) app files the check added: trainCull.ts, bandConstants.ts.

Landing 1 of notes/T-6201-design.md, checked against master debade1d7 on 12-14. Read only, nothing was run.
Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**Goal:** no car on its run is more than 0.5 m off its track, at stations, turns and crossovers, on her Tallinn save,
Amsterdam and NYC. The part of a train past its run's end is T-6477.

## What the check of the design found
- **The cause holds in the code.** `Service::position` gives the piece's centre line every 50 m. `makeSamples` adds the
  track's offset per sample, signed by travel direction, and `trackAt` blends the two neighbours. Run 1 goes out and back
  on one piece, so the two samples around the turn hold opposite offsets and the blend crosses zero.
  - Measured off the screenshot: the track lies about 12 m from the piece's middle, the turn is about 54 m past the stop,
    and the cab is about 2 m from the middle line, 39 m past the stop. A blend across one 50 m gap gives that.
- **The fix is not "one function in `Service::position`".** Four things the design missed:
  1. **One row serves both directions** on most double track (`MIRROR`; all 109 lines of the NYC save when T-4811 counted).
     A row on run 0's rail alone would draw run 1 on the wrong track. A row per run would double the samples, so no.
  2. **Plain doubles keep a 2 m shift in the app.** Rail points beside that shift would be up to 2 m off near every joint
     between a plain double and spread tracks: worse than today, where the two blends cancel.
  3. **The line's stroke also follows leads** (`lead_ends`: a track end moved onto the track it joins). `track_pos_at`
     doesn't. `line_entries` (wasm/polylines.rs) already gives each run entry's rail with them.
  4. **Kept samples would go stale.** `note_moved` gets `Derived::edges`. A station that only pushes tracks aside changes
     `Touch::spread_edges`, which goes into `Derived::moved` alone. Today's samples don't depend on that. Rail ones do.
- **A train over a mid-run turn is possible, as the design says.** `build_run`'s `room` lets the middle come within half the
  gap to the last stop (27 m here) with 40 m of train ahead. Its nose folds back over its own track. Today it folds
  and swerves, so landing 1 alone is no worse there.

## Invariant
**A train's row holds, at each place, a point and one sideways distance, both from the sim, and a car is at the point plus
(run 0) or minus (run 1) that distance.**
- On a piece drawn as one pair (not `drawn_by_track`, with a partner): the middle of the two rails, and how far left of it
  run 0's rail is. Everywhere else: the run's own rail, and 0.
- Both rails come from the same lead-moved `Rail` as the line's stroke and stand points (R37, R40).
- It depends only on the entry, its neighbours and the piece, so a patched stretch stays right when a line starts or stops
  sharing one row between its directions.

**Why nothing simpler works:** rails only, with the app's 2 m kept, breaks at joints (2). A row per run doubles NYC's
samples (1). Blending the app's offsets in finer steps keeps the second copy that has failed since T-4034.

## Two builders, two commits
Both halves must reach the player together, but the sim half can land first: it adds a call nothing reads yet.
- **T-6201a, sim, Gemini Neon, about 50 min.** Needs its own id. Steps 0 to 2.
- **T-6201, app, Astra, about 80 min,** after a. Steps 3 to 6.

**Step 0, the probe (10 min, Neon, `play.mjs`, no code).** Load
`artifacts/trainworld/scratch/t6473/fetched/trainsworld-helsinki-day-121.save`, find the pink line's run 1 trip at Suurekivi
põik, and print for each car as it passes the stop: its row, its place along it, the two samples around it with their
`sampleTrack` offsets, the blended offset, and whether `lineTail` or `BAY_RUNS_ON` applies.
- **Proved:** the samples either side of the turn have opposite signs and the front car's blended offset is near zero.
- **Disproved:** stop and report the printout. If the front car is past its row's end, the fault is T-6477's, so T-6477
  comes first or the two become one landing. If it is neither, the design goes back for another look. Build nothing.

## Changes, sim (T-6201a)
1. **wasm/service.rs, a new `run_samples`**: for one run, a step, a tolerance and a range of samples, the points with their
   sideways distances, then the bend points with theirs. Rails are built once per entry in the range, not per point.
   Buses and ferries keep `Service::position` with 0.
   - **wasm/polylines.rs `line_entries`**: split so one entry can be asked for alone, plus its partner's rail the other way
     (`reverse_entry`). `leads_at` gets only the range's pieces.
   - **service/bends.rs `bends_in`**: an interval is cut where either rail strays past the tolerance, not where the middle
     does. A joint where the middle jumps and the distance makes up for it then needs no cut.
2. **Which rails moved**: `Derived` gets `rails`: today's `edges`, plus what `derive_with` already collects as `fresh` (spread
   pieces and linked followers), plus every piece at their end nodes (a lead's ramp sits on the neighbour; the app's
   `railReach` uses the same rule). `services_begin` hands it to `note_moved` in place of `edges`. Followers also join
   `moved`, so a line that runs only on one is rebuilt. Capacity keeps `edges`.

## Changes, app (T-6201)
3. **workers/clockMain.ts**: `drawnLine`, `drawnBack`, `splice`, `checkSamples` read `run_samples`. `bendsOf` and
   `bendTables` carry a third number per bend point, and the state gains `sampleSide` beside `samples`.
4. **map/networkLines.ts `makeSamples`**: `track` goes. On a single track drawn split at its station (`splitEdge`) the app
   still adds the split to `sampleSide`, because the app invents that split. `sampleLane` stays for the train's width and
   `trainGuard`.
   - **The slot and the place share a base:** `sampleOnStroke` measures from the sample to the stroke, so rail samples
     give metres from the rail with no correction, at every pitch (`sampleCurve` holds T-6238's change by zoom).
   - It runs today only for lines in a bundle. It must also run for a line alone whose strokes carry metres of their own
     (`trackShiftOf`), or a lone line's trains stop folding onto its stroke zoomed out.
   - `alikeSamples` copies old samples only where the stroke is the same, in a bundle or not.
5. **Shader and its CPU twin**: `lineAt` returns the side too. `shiftAt` becomes the side times `acrossAt`, the slot, and the
   pull. `trackAt` goes. `tripAt` and `pointAt` lose `shiftM` and the unused `passM`, so picking, follow, tips and the
   inspector all start from the own rail. The side goes in the lane texture's unused fourth number. Bends become RGBA32F.
6. **map/terminalBays.ts `terminalEnds`**: `cross` becomes "the next run starts on another track than this one ends on", read
   from `runRows`. Today it is assumed, which slides a train that leaves on its arrival track (noted as latent in
   notes/line61-tallinn-diagnosis.md).

**The "other platform" slide:** it does work today, but only where platforms don't push the tracks apart (side platforms on
a plain double). On spread tracks `lane` is 0 and trains share a platform. It stays exactly as it is here, through
side times `acrossAt`.

## Readers, from a search
```
run_polyline / run_bends (+ _range)  clockMain.ts:258 264 297 299 403 407 425 430  edit_fuzz.rs:520  wasm/changed_tests.rs:163 231 249 250
                                     wasm/t4116_tests.rs:16-21 80  wasm/ferry_tests.rs:385 390
Service::position                    wasm/service.rs:190 202 211 219  wasm.rs:711 (train_at)  tests.rs, transition_tests.rs, bus, ferry, loop_way, t1071 tests
note_moved / take_moved_*            service/build.rs:750 882  wasm/touched.rs:252 259  clockMain.ts (forget)  wasm/changed_tests.rs:137-301
sampleTrack                          network.ts:407 networkEval.ts:375 407 networkLines.ts:784-787 1282 networkTypes.ts:284
                                     rendererTrains.ts:206 rendererDraw.ts:1044-1048 rendererShaders.ts:1360 1410-1417 clockPost.ts:160
bends / sampleBend                   networkEval.ts bendAt  rendererShaders.ts lineAt  rendererTrains.ts bendAt, bends  pick.ts line blocks
                                     trainSlots.ts:148 bendRows  protocolState.ts:518  clockPost.ts:160
laneShiftM / shiftM                  renderer.ts:222 rendererDraw.ts:209 pick.ts:467 477 networkEval.ts:313 366 415 431
checks passing it                    t1799-bands.mjs:129  t3264-overlaps.mjs:110  t2980-terminus.mjs:96 181 256
```
CPU readers of a train's place, one owner each after this (`lineAt` with its side):
| Reader | Today | After |
|---|---|---|
| picking, pick.ts:477 482 | rail, side, slot | the same point as drawn |
| follow cameraFollow.ts:33, tips networkTips.ts:76, TrainInspector.tsx:33 | no 2 m side | own rail; still no slot (T-6477) |
| probe main.ts:1096 and `PROBE_VS` | row point | row point and side |
| sound trainSound.ts:464 | row point | row point, up to 2 m off, can't be heard |
| crowds platformCrowds.ts:172, stationLife.ts:105 | direction only | unchanged |
| trainGuard.ts | distance along, and `sampleLane` | unchanged |

## Deletes
- `run_polyline`, `run_polyline_range`, `run_bends`, `run_bends_range` (with the app half)
- `TrackRun`, `rowTracks`, `trkOf`, `railOffAt` with `railProfiles`, `sampleTrack` and its texture, `trackAt`, `sampleTrackAt`
- `laneShiftM`, `u_keep` in the train shader, `passM`

## What the player will see
Trains stay on their track where a tram turns just past a platform, through spread stations, and where single track joins
double. Nothing else moves. No new text. Changelog (track, fix): "fixed trains sliding off their track at some end stations".

**Not asked for**
- Should following a train in a zoomed out bundle center on its colored line and not its real track? T-6477 does it.

## Edit time, load and memory
- **No new whole-world scan.** `spread_all` is cached. `leads_at` looks at one range's nodes, and the stroke already asks it
  for every changed line.
- **Cost per point:** a plain rail adds a constant to today's work. An eased or pushed one adds a few sums, and a pair has two
  rails. Out goes a search per sample in the app. Lines resampled because of a push are ones already rebuilt.
- **Memory:** 4 bytes per sample and per bend in, 16 per sample out where a line runs on spread track.
- **Stop rule:** `edit_bench` and `perf_bench` on NYC, tree and master in the same run (the orchestrator's builder). If the
  tree's edit wait, load or `sSamples` is outside master's own spread across its runs, stop and report; don't tune.

**Derived state:** the kept samples, as now. Their one sync point is `Derived::rails`, and `?patch=check` compares them.

## Done
- **Sim tests** (copy `changed_tests.rs`' scenes, and `quad` and `double_line` from wasm/tests/scenes.rs):
  - every sample and bend point of both runs, plus or minus its side, lies on that run's `line_polylines` rail;
  - the same for a run that turns back past a platform on spread tracks;
  - a platform that pushes tracks with no centre line change lists its lines as moved, and the patched samples equal whole ones;
  - the same for a line only on a single linked to a pushed track.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- **App:** `npm run check --prefix trainworld/app`, `npx vite-node src/map/bandConstants.test.ts` (a train and its stroke agree
  at every zoom with samples on the rail), one `?patch=check` run that adds an island platform to a running line.
- **Standing check:** rewrite `checks/t4075-on-track.mjs` for her Tallinn save, Amsterdam and NYC. For ten game minutes,
  every car's middle and both ends (`trainCarAt`) against the rails of that run's own rows. It prints three groups:
  on the run (must be within 0.5 m), past a run's end (T-6477 makes it a pass), sliding to another platform. Show it fails
  on master on Tallinn. Keep the GPU against CPU step.
- `node trainworld/checks/gates.mjs --change fix`, one screenshot of Suurekivi põik like hers.

## Production files
```
T-6201a
trainworld/sim/src/track/wasm/service.rs#run_samples
trainworld/sim/src/track/wasm/polylines.rs#line_entries#lead_ends#EntryAt
trainworld/sim/src/track/service/bends.rs#bends#bends_in#worst
trainworld/sim/src/track/net.rs#Derived
trainworld/sim/src/track/net/derive.rs#derive_with
trainworld/sim/src/track/world/history.rs#services_begin#services_weekend
trainworld/sim/src/track/service/build.rs#update_scoped#update_from#note_moved
trainworld/sim/src/track/wasm/changed_tests.rs
T-6201
trainworld/app/src/workers/clockMain.ts#bendsOf#bendTables#splice#checkSamples#drawnLine#drawnBack#buildState
trainworld/app/src/workers/clockPost.ts#SAME_FIELDS
trainworld/app/src/workers/protocolState.ts#ClockRender
trainworld/app/src/map/networkLines.ts#makeSamples#LineSamples#TrackRun#buildLines
trainworld/app/src/map/networkEdges.ts#railOffAt
trainworld/app/src/map/network.ts#networkSteps
trainworld/app/src/map/networkTypes.ts#NetworkBuffers
trainworld/app/src/map/networkEval.ts#lineAt#bendAt#tripAt#pointAt#sampleTrackAt#rightOf#trainCarAt
trainworld/app/src/map/rendererShaders.ts#POS_GLSL#TRAIN_VS#PROBE_VS
trainworld/app/src/map/rendererTrains.ts#packLane#trainSrc
trainworld/app/src/map/rendererDraw.ts
trainworld/app/src/map/renderer.ts
trainworld/app/src/map/pick.ts
trainworld/app/src/map/terminalBays.ts#terminalEnds#assignBays
trainworld/app/src/workers/clockBays.ts#endLook
trainworld/app/src/main.ts#checkPrecision
trainworld/app/src/map/bandConstants.test.ts
trainworld/sim/src/track/wasm/service.rs#run_polyline#run_polyline_range#run_bends#run_bends_range
trainworld/checks/t4075-on-track.mjs
trainworld/docs/track-rules.md
trainworld/docs/ui-map.md
```
Plus the callers in "Readers" that name a deleted function. docs/track-rules.md: R37 says trains too.

## Overlap
- **T-6473** edits `networkLines.ts` and `drawnJoins.ts` now. The app half starts after it lands. If it ends up changing
  `lead_ends` or `line_entries`, the sim half rebases on it.
- **T-6472** edits `net/spread.rs`, `world/ops.rs`, `wasm/across.rs`: no shared function. The sim half reads what it stores.

## Estimate
Sim about 50 minutes with the probe, app about 80. Similar: T-4075 took 80 (Opus, the same files), T-4811 96 (Sonnet, sim and
app), T-5852 was planned at 80-90 (Neon). Review 10-20 each.

VERDICT: simplest that keeps load and edit time. A row per run would be simpler still, at about twice the samples on NYC.

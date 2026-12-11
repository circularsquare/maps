# T-6107 plan: delete the dead part-built line model

Written 12-10 against master 8dd2314d8 (T-5687 landed). Paths are under `trainworld/sim/src/track/` unless they start
with `app/`, `checks/` or `bin/` (= `sim/src/bin/`). Nothing here was run.

## Simplest model and invariant
- **Invariant:** a line's stops and path are its plan, one copy at every layer (sim service, worker rows, `ClockLine`,
  `LineInput`), with no offset into it; its trains run all of it (`running == line_constructed`) or none (R56).
- Since T-5687, `build_line` always passes `part: None` (service/build.rs:327), so `LineSvc.part` is always None,
  `runs_on` always true, `line_part` always empty, and every app branch on `planStops`/`planPath`/`stopStart`/`pathStart`
  is never taken. Deleting them changes no value anywhere.
- **Why nothing simpler:** this is the deletion itself; the only alternative is today's always-empty fields.
- `LineSvc.stops` stays (buses and ferries, and the change check that wakes demand); for a rail line it is the plan.
  `line_plan_info` stays with its layout (her_cases_tests.rs:119 reads its length, ConstructButton its crossovers flag).

## Two landings (one is about 115 min, over the 90-minute cap)
Split by layer, so each landing stands alone and shows nothing:
- **Landing 1, T-6107, "The part-built line model is gone from the sim and the clock worker's rows":** every Rust
  reader, the three WASM exports, and everything typed on `ClockLine`, `Heavy` or `PatchLine` (worker, map drawing,
  the dev invariants, two checks). About **70 min**.
- **Landing 2, a new task {after:T-6107}, "Line panels and stop tools read one stop list":** `LineInput.planStops`,
  `stopStart`, `planStopsOf`, `planLoops`, `servedStopCount`, `LineQuote.planM` and their UI readers, plus the four checks
  that read `window.tw` lines. After landing 1 `toWorld` no longer sets `planStops`, so landing 2 only removes code that
  already sees `undefined`. About **50 min**. Goal: "No line panel or stop tool keeps a second stop list".

## Changes, landing 1
- **net.rs:** `Stretch` and its impl go (the `Stretch` in capacity.rs, profile.rs and service/lattice.rs are other structs; they stay).
- **net/paths.rs:** `line_stretch`, `stretch_runs_once` go; `runs_once`'s doc drops "or the stretch it runs".
- **service.rs `LineSvc`:** field `part` and `runs_on` go; the `running` and `stops` docs say the whole plan.
- **service/build.rs `build_on`:** the `part` parameter, the `stop0` slicing and the `part.is_none() ||` term of
  `asymmetric` go; fold it into `build_line` (its only caller). Unused `Stretch` import.
- **capacity.rs `live_ports`, spacing.rs `seed_split`, wasm/kept.rs `edge_unit`, wasm/money.rs `upkeep_shares_of`:**
  drop the `runs_on` test (always true) and their T-3474 comments; `seed_split` reads `net.line_path(l)`.
- **wasm/kept.rs `line_units`, wasm/money.rs `upkeep_shares_of`:** stops are `n.line_stops(l)`. **`units_key`:** drop bit 3.
- **wasm.rs `line_cars_cap`:** stops are `net.line_stops(line)`.
- **wasm/snapshot.rs:** `line_part`, `line_run_stops`, `line_run_path`, `part_of` go; `line_back_path` loses its part branch.
- **wasm/lines.rs `line_plan_info`:** doc drops "`lines_info` has only the part a partly built line runs".
  **wasm/touched.rs `line_stamp`, bin/edit_fuzz.rs `line_reads`:** drop the three reads. **bin/frontier.rs `snapshot`:** `line_stops`.
- **app/src/workers/protocolState.ts:** `ClockLine` loses `planStops`, `planPath`, `stopStart`, `pathStart` (and the
  `stops` doc's T-3474 clause); `PatchLine` loses `planPath`, `clearPlan`.
- **stateRowsParts.ts:** `Heavy` loses the four fields; `readHeavy` reads `line_stops`/`line_path`; `lineRowOf` drops its spread.
- **clockPatchLines.ts `movedPaths`, `applyLinePatch`:** no `line_part`, `run`, `planPath` or `clearPlan`; a line's
  path is `line_path`. **clockSnapshot.ts:** `planPathOf` goes (`sameRunPath`, `lineEdgesOf` read `path`); `toWorld`
  drops the `planStops`/`stopStart` spread. **clockClient.ts `checkPatched`, stateRows.ts (the moved-paths loop),
  clockWordStations.ts `stationWord`, platformLines.ts, clockDemand.ts (`listed` = `line_stops`):** the plain fields.
- **app/src/map/network.ts `rowEdges`, networkLines.ts** (`lineCounts`, `rowEdgesOnce`, `lineTrainSpeeds`, `LineEntry`
  loses `pathStart`/`stopStart`/`runStops`, `buildLines`' `planOf`/`rowStrokes`/`pieceStrokes` and line loop,
  `buildSpeeds`' `runLen`), **networkMarks.ts `buildMarks`:** offsets are 0, `planPath`/`planStops` locals become
  `l.path`/`l.stops`, `stretch - stopStart` is `stretch`. **app/src/diagram/cut.ts:** `CutLineIn.pathStart` (no reader).
- **app/src/game/invariants.ts:** rule `line.plan-mismatch` and the `planStops`/`planPath` checks in `line` go;
  the `Pick` loses the fields. (Its `LineInput` side is untouched.)
- **checks/t4153-net.mjs, checks/t5262-line-jumps.mjs:** read `path` only.

## Changes, landing 2
- **app/src/game/types.ts:** `LineInput.planStops`, `stopStart`, `planStopsOf` go; `stops` doc says the plan.
- Every `planStopsOf(l)` becomes `l.stops`; every `!l.planStops` guard is true, every `l.planStops &&` false:
  bridge.ts `listStations`, `listLines` (and `BridgeLine.servedStopCount`); lineActions.ts `toggleEditStops`,
  `addAllPassedSelected`; pieceAhead.ts; main.ts (`setTrackHider`); map/lineTool.ts `queueStop`, `stopEdited`, `toggle`;
  lineToolAhead.ts `stopPath`, `cutBack`; stationAhead.ts `stationGoneShow`; stopMarkers.ts `StopMarkers`; tools.ts;
  trackHover.ts `lineTip`; ui/inspector/ttRows.ts `groupTable`; stopEdits.ts header comment.
- **exactRows.ts:** `planLoops` goes (readers use `st.loop`); `displayedStopCount` reads `l.stops`.
- **LineInspector.tsx `RailLineInspector`:** `partly`, `plan`, `lp`, `atPlan`, `s0`, `lastRun`, `planLoop` and the
  `useLineQuote` call go; distance is `st.km`; the Construct condition loses `|| (running && partly)`.
- **GroupInspector.tsx `GroupInspector`:** cells index `l.stops` directly (`svc` = `c.index`, `served` true, `loop` = `st.loop`).
- **quotes.ts:** `LineQuote.planM` goes (only LineInspector.tsx:1063 read it).
- **checks/lib/reads.mjs `lines`** (drops `served`), **t3166-quad.mjs, t3734-stops-out.mjs, t5419-tallinn-invariants.mjs:** `l.stops`.

## Readers, from a search (master 8dd2314d8)
| Thing | Owner | Readers |
|---|---|---|
| `Stretch` | net.rs:1506 | service.rs:179; service/build.rs:7, :332; net/paths.rs:214, :223 |
| `LineSvc.part` | service.rs:179 (one writer build.rs:339) | service.rs:460; spacing.rs:186; wasm.rs:673; wasm/kept.rs:293, :405; wasm/money.rs:397; wasm/snapshot.rs:369, :385; tests.rs:256, :265, :300, :307, :316; wasm/exact_tests.rs:2248, :2254; wasm/polylines_tests.rs:787, :812, :859, :870 |
| `LineSvc::runs_on` | service.rs:459 | capacity.rs:504; spacing.rs:194; wasm/kept.rs:1130; wasm/money.rs:381 (crossovers.rs:2019 `runs_on` is a local closure; stays) |
| `Network::line_stretch` | net/paths.rs:214 | tests only: tests.rs:251, :276, :298, :314, :340, :343; exact_tests.rs:2245; polylines_tests.rs:854 |
| `stretch_runs_once` | net/paths.rs:365 | tests.rs:305 |
| `line_part` | wasm/snapshot.rs:367 | app/.../stateRowsParts.ts:614; clockPatchLines.ts:56; wasm/touched.rs:95; bin/edit_fuzz.rs:520; derived_route_tests.rs:118; wasm/tests/ground_tests.rs:312; clockPatchLines.test.ts:104 |
| `line_run_stops` | wasm/snapshot.rs:377 | stateRowsParts.ts:617; clockPatchLines.ts:70; clockDemand.ts:532; touched.rs:95; edit_fuzz.rs:520; bin/frontier.rs:251; derived_route_tests.rs:119; exact_tests.rs:86, :507, :522, :533, :892; clockPatchLines.test.ts:110 |
| `line_run_path` | wasm/snapshot.rs:381 | stateRowsParts.ts:617; clockPatchLines.ts:65; touched.rs:95; edit_fuzz.rs:520; derived_route_tests.rs:118; wasm/t4116_tests.rs:78; clockPatchLines.test.ts:105 |
| `part_of` | wasm/snapshot.rs:384 | snapshot.rs:368, :378, :382, :394 |
| `ClockLine.planStops/planPath/stopStart/pathStart` | protocolState.ts:342-345 (writer stateRowsParts.ts:303 from `Heavy` :123-126) | clockSnapshot.ts:72-77, :120, :507; clockClient.ts:833, :842, :868; clockPatchLines.ts:55, :67, :69, :70, :76, :94, :97; stateRows.ts:404, :412; clockWordStations.ts:21, :28; platformLines.ts:10, :58; map/network.ts:332; networkLines.ts:65, :112, :254, :262, :1019, :1101-1117, :1132-1168, :1194-1204, :1213-1236, :1298, :1362; networkMarks.ts:483; game/invariants.ts:39, :90-100; invariants.test.ts:38-42, :65; checks/t4153-net.mjs:130; checks/t5262-line-jumps.mjs:355-381 |
| `LineEntry.pathStart/stopStart/runStops`; `CutLineIn.pathStart` | networkLines.ts:574-577; diagram/cut.ts:25 | networkLines.ts:1220, :1223, :1236; none |
| `PatchLine.planPath/clearPlan` | protocolState.ts:706 | clockPatchLines.ts:76, :97; clockClient.ts:842; clockPatchLines.test.ts:162, :204, :324, :362, :365 |
| `LineInput.planStops/stopStart`, `planStopsOf` | game/types.ts:112-113, :417 (writer clockSnapshot.ts:507) | bridge.ts:408, :485, :504; exactRows.ts:75-86; lineActions.ts:183, :204; pieceAhead.ts:99; main.ts:311; lineTool.ts:252, :262, :292, :302; lineToolAhead.ts:47, :59; stationAhead.ts:28; stopMarkers.ts:369, :697, :727, :731, :1109, :1299, :1310, :1323, :1436; tools.ts:338; trackHover.ts:89; GroupInspector.tsx:153, :157, :279-306; LineInspector.tsx:603, :613-621, :635, :645, :709-711, :950-953, :1007, :1062-1063; ttRows.ts:48; stopEdits.test.ts:1-29; checks/lib/reads.mjs:331-332; t3166-quad.mjs:78; t3734-stops-out.mjs:36; t5419-tallinn-invariants.mjs:68 |
| `planLoops`; `servedStopCount`; `LineQuote.planM` | exactRows.ts:75; bridge.ts:107; quotes.ts:19 | LineInspector.tsx:615, :711, :953, exactRows.ts:86; bridge.ts:504 (its writer, no reader); LineInspector.tsx:1063 |

**Saves:** none of this is saved. `LineSvc` is derived on load; `Stretch` was never encoded (save/encode.rs:43's
`part` is a `TrackSpan`'s piece part); the app fields are rebuilt from WASM on every state read. Old saves load unchanged.

## Deletes
symbols: line_stretch, stretch_runs_once, line_part, line_run_stops, line_run_path, part_of, planPath, pathStart, planPathOf, clearPlan
net lines: <= -100
- Also, not in `symbols:` (the words collide: three other `Stretch` structs, crossovers.rs's local `runs_on`,
  `LineSvc.part` vs every `.part`): `Stretch` in net.rs, `LineSvc.part`, `LineSvc::runs_on`.
- **Landing 2's block** (the orchestrator copies it into the new task's note): symbols: planStops, stopStart,
  planStopsOf, planLoops, servedStopCount, planM, atPlan; net lines: <= -40. (`stopStartSettle` is another word.)
- Tests: clockPatchLines.test.ts loses the partly-built halves of cases 2, 4 and 6 and case 11 whole (Construct of a
  Planned line is a plain ok/running patch, already covered); invariants.test.ts:38-42 go and :65 loses the fields.
  Landing 2: stopEdits.test.ts keeps its cases on a plain `stops` list (they test `withoutStop`/`refAt`, still live).

## What the player will see
Nothing. Every deleted branch was unreachable after T-5687. No strings, no changelog item, no doc change (docs and
the wiki already say a partly built line is Planned; R56 is unchanged).

## Edit time and derived state
Edit time: a `runs_on` call per line and edge leaves upkeep shares and capacity sections; else unchanged. **Derived
state: none new**; one derived field (`LineSvc.part`) and four protocol fields go.

## Production files
Landing 1:
- net.rs#Stretch; net/paths.rs#line_stretch#stretch_runs_once#runs_once; service.rs#LineSvc#runs_on; service/build.rs#build_line#build_on#use
- capacity.rs#live_ports; spacing.rs#seed_split; wasm.rs#line_cars_cap; wasm/kept.rs#line_units#units_key#edge_unit; wasm/money.rs#upkeep_shares_of
- wasm/snapshot.rs#line_part#line_run_stops#line_run_path#part_of#line_back_path; wasm/lines.rs#line_plan_info; wasm/touched.rs#line_stamp
- bin/edit_fuzz.rs#line_reads; bin/frontier.rs#snapshot
- app/src/workers/protocolState.ts#ClockLine#PatchLine; app/src/workers/stateRowsParts.ts#Heavy#readHeavy#lineRowOf; app/src/workers/clockPatchLines.ts#movedPaths#applyLinePatch
- app/src/workers/clockSnapshot.ts#planPathOf#sameRunPath#lineEdgesOf#toWorld; app/src/workers/clockClient.ts#checkPatched; app/src/workers/stateRows.ts#*
- app/src/workers/clockWordStations.ts#stationWord; app/src/workers/platformLines.ts#*; app/src/workers/clockDemand.ts#*
- app/src/map/network.ts#*; app/src/map/networkLines.ts#lineCounts#rowEdgesOnce#lineTrainSpeeds#LineEntry#buildLines#buildSpeeds; app/src/map/networkMarks.ts#buildMarks
- app/src/diagram/cut.ts#CutLineIn; app/src/game/invariants.ts#*; checks/t4153-net.mjs; checks/t5262-line-jumps.mjs
- Tests: tests.rs#a_partly_built_line_waits_for_construct_and_runs_once_whole#an_unbuilt_station_keeps_a_line_planned#a_built_arc_of_a_planned_loop_waits_for_construct#a_wholly_planned_line_previews_its_plan_without_running#a_partly_built_one_way_line_waits_for_construct;
  wasm/exact_tests.rs#reads#t4897_asymmetric_exact_runs_save_copy_and_switch#t5249_remove_platform_with_stopping_lines#a_part_built_asymmetric_exact_line_waits_for_construct;
  wasm/polylines_tests.rs#t5833_one_way_double_auto_blueprint_crossover_spines_join_before_and_after_construct#t5870_whole_outward_built_blueprint_return_stays_planned_until_construct;
  wasm/tests/ground_tests.rs#a_partly_built_line_pays_no_upkeep_until_constructed; derived_route_tests.rs#t4036_reads_of_a_line_ending_at_anchor_as_split;
  wasm/t4116_tests.rs#an_answered_removal_reads_its_lines_as_not_running_until_settled; app/src/workers/clockPatchLines.test.ts#*; app/src/game/invariants.test.ts#*

Landing 2:
- app/src/game/types.ts#LineInput#planStopsOf; app/src/game/bridge.ts#BridgeLine#listStations#listLines; app/src/game/exactRows.ts#planLoops#displayedStopCount
- app/src/game/lineActions.ts#toggleEditStops#addAllPassedSelected; app/src/game/pieceAhead.ts#*; app/src/game/quotes.ts#LineQuote#lineQuote; app/src/main.ts#*
- app/src/map/lineTool.ts#queueStop#stopEdited#toggle; app/src/map/lineToolAhead.ts#stopPath#cutBack; app/src/map/stationAhead.ts#stationGoneShow
- app/src/map/stopMarkers.ts#StopMarkers; app/src/map/tools.ts#*; app/src/map/trackHover.ts#lineTip
- app/src/ui/inspector/LineInspector.tsx#RailLineInspector; app/src/ui/inspector/GroupInspector.tsx#GroupInspector; app/src/ui/inspector/ttRows.ts#groupTable; app/src/ui/inspector/stopEdits.ts#*
- checks/lib/reads.mjs; checks/t3166-quad.mjs; checks/t3734-stops-out.mjs; checks/t5419-tallinn-invariants.mjs; Tests: app/src/ui/inspector/stopEdits.test.ts#*

## Tests, done command, stop rules
- **Restated Rust asserts** (none looser): `line_stretch(l).is_none()` becomes `!line_constructed(l)` where it isn't
  already asserted beside it; `ls.part.is_none()` clauses go; tests.rs:305 reads `line_runs_once`; ground_tests.rs:312
  goes (the test's upkeep asserts stay); the `line_run_*` reads become `line_stops`/`line_path` or go where a `line_*`
  read beside them already covers it.
- **Landing 1 done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: no figure can move);
  `agent_cargo.py wasm` first, so the typecheck sees the three exports gone; `npm run check --prefix trainworld/app`;
  `npm run test:ts --prefix trainworld/app -- src/workers/clockPatchLines.test.ts` and `-- src/game/invariants.test.ts`;
  `node trainworld/checks/boot-smoke.mjs --city nyc`
  (the one game run: lines draw, no I5 or invariant pill); `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change delete --deletes trainworld/notes/T-6107-plan.md`.
- **Landing 2 done:** typecheck; `npm run test:ts --prefix trainworld/app -- src/ui/inspector/stopEdits.test.ts`; one
  screenshot of a Planned line's panel on its Vite (stop list, distance, Construct button as before); gates with its block.
- **Budget:** "App logic" for both; no benchmarks, no figure diff. **Stop rules:** the first unexpected failure of
  any existing test: stop and report test, expected, got (CLAUDE.md).

## Estimate, builder, order
- Similar deletes, launch to landing (launches.jsonl / landings.jsonl): T-5687 64 min (+65/-1230, 39 files, mostly
  compiler-led), T-5916 77 (+138/-185), T-5686 85 (+171/-272), T-5683 104 (+165/-872), T-5684 113 (+49/-171).
- Landing 1: about +40/-260 over about 36 files, compiler-led on both sides (removing the fields lists every reader);
  networkLines' offset arithmetic is the only careful part. **About 70 minutes.** Landing 2: about +25/-120 over 23
  files; LineInspector's and GroupInspector's index mapping are the careful part. **About 50 minutes.** Gemini Neon both, the usual Opus review.
- **Order:** nothing waits. Open tree t6080 has uncommitted edits to wasm/snapshot.rs, wasm.rs, protocolState.ts and
  wasm/exact_tests.rs: rebase only (different functions). Landing 2 after landing 1.

VERDICT: simplest

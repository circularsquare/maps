# T-7302 plan: the old line drawing leaves the code

Written 2026-12-27 against master 77c9084ee. Revised the same day after Neon's check (T-7302-delete-check.md), each point read against the code. Nothing was run. "Places" is today's drawing (`sim/src/track/places/`, `app/src/map/linePlace.ts`). Paths are under `trainworld/`; `map/` is `app/src/map/`. The notes T-7302-thin-lines.md (called T-7302-plan.md until 12-27), -build-plan, -diagnosis and -mockup are a different job; take nothing from them.

## Landing 2, brought up to date (track lead, 12-28, read against master 9d67c6740)

Since landing 1, two commits touched its files. Neither changes what goes or stays:
- **T-7883** (cable cars): one row in `strokeLooks` (`trackStrokes.ts`), a plain look. Keep it.
- **T-7719** (panning with blueprints): `StrokeGather` keeps a second set, `planned`, filled through the same `put`. What landing 2 takes out of a stroke's buffers
  goes there once, for both sets. `strokeDraws` (`rendererDraw.ts`) picks the set above the lines that bind `bends`.

Two additions:
- **`a_wmul`'s second and third numbers go too.** They were the old Traffic ribbon's shift at a stroke's start and end. Since landing 1 nothing writes them:
  `renderer.ts` sets only the first of the three, and `plainWmul` leaves them 0. The width stays, one number a segment. Readers: `rendererShaders.ts` (`strokeEnd`'s
  calls), `isPlainWmul`, `writeWmul`, `plainWmul`, `rendererStrokes.ts:635`, `strokeGather.ts`. `u_band_traffic` stays; its comment is wrong.
- **Step 0 also looks at planned track:** one picture at z16 in Line view, before and after, with a planned double and a line on it in view, since it is drawn from the second set.
  Lay them in both trees with the same edits.

## Read first: one part is not yet dead
- **`shared_mid` still draws, for lines that have no place yet.** `networkLines.ts:1082` passes `places ? undefined : wp.mid`. A line has no place:
  - from a save's lines first showing to its first layout (New York about 16 s on a busy machine, notes/T-7373.md);
  - when newly made, until the next layout;
  - when the layout worker fails.
- In that time, zoomed out, a line on one rail of a double is drawn nearer the double's middle: up to 2 m on an ordinary double (about 1 px at z15), more at wide islands. Without the column it sits on its own rail, then moves when its place arrives.
- So landing 3 is not strictly "nothing changed on the map". Settled (orchestrator, 12-27): a line may sit on its own rail until its place arrives. Landings 1 and 2 change nothing.
- **The job is larger than "about 900 lines".** That figure is the `shared_mid` part. The older layout beside it is about 5,000 more.

## Simplest model and invariant
- **Invariant: a line stroke is drawn at its stored place, or on its own rail when it has none. No other code moves it sideways.** (After landing 2 the middle pull is the one exception; landing 3 removes it.)
- Nothing simpler works: `?places=0` is the only way into the old layout, so the switch and the layout go together. Leaving the emptied columns and shader terms would keep the second drawing half alive.
- Track rule rows: 0 added, 0 removed. R39 keeps its words and gets today's files and tests. Landing 3 trims R38.
- Goals: none less true.

## Is it old? (searched in app/, sim/, checks/, tools/)
| Thing | Readers outside itself | Verdict |
|---|---|---|
| `map/lineBands.ts` (1,239 lines) | `networkLines.ts:1065` (`placesOn ? null : ...`); `network.ts` (state, exports); `clock.worker.ts`, `clockMain.ts` (check switch, timings); t4153-net | old |
| `map/ribbonSlots.ts` (1,463), its test (1,329) and `ribbonSlots.z15.json` | `networkLines.ts:1154` (`bands ? ...`); `network.ts:13`; `clockPost.ts:10` | old |
| `map/trafficBands.ts` (245) | `demandLayers.ts:266,283,294`, each behind `placesOn`; `renderer.ts`, `rendererParts.ts`, `rendererDraw.ts:188`, `rendererTrains.ts:140,214`; t4153-net `--traffic` | old |
| `map/bandRuns.ts` (82) | `networkLines.ts:17`, only through `rowOffsets`; lineBands | old |
| `placesOn`, `setPlaces`, `?places` | demandLayers, demandViews, networkLines, renderer, rendererParts, strokePost, linePlaces, `clockClient.ts:501`, `clock.worker.ts:272`, `protocolEdits.ts` (`places` on `ToClock`); t4153-net:63 | old |
| `map/corridors.ts` `besideSamples` | **`clockPost.ts:81`, the network diagram**; types and `SAMPLE_M` in `diagram/graph.ts:8` | stays |
| `corridors.ts` `steadyBeside`, `Beside`, `Steady` | lineBands, its own test | old |
| `map/bandConstants.ts` | about 25 files | half stays (landing 2) |
| `shared_mid`: `drawn.rs`, `wasm/polylines.rs` column 6 | `railPolylines.ts` `mid`, then networkLines, `trackStrokes.ts:144`, `readRailOff` in drawnJoins, oneWayMarks and pick, `a_rail_off` in rendererShaders | drawn before places arrive |
| `line_places` input (`wasm/bundles.rs` `LINE_LAYOUT`) | takes the stride from `LINE_PT_STRIDE`, reads x, y and lane only | never reads column 6 |
| Setting "Lines side by side" (`display.lineBands`) | SettingsTab, renderer | **stays: a player setting that only shares the name** |

**Published play:** places are on for everyone since v0.5.1 (T-7362). The switch is only an address parameter, so nothing a player has saved refers to it.

**Saves and premade networks:** neither carries the column. `line_polylines` works it out at each read. A search for `shared_mid` in sim/src finds only `drawn.rs`, `wasm/polylines.rs` and two test files, nothing under `save/`; `saveFile.ts` and `clockSnapshot.ts` have none. Loading needs no conversion and no save level.

**TASKS.md:86 is wrong on memory:** the 44 bytes a segment are the whole `band` record, which places use. Landing 2 frees about 12 bytes a segment (counts 4, `knot` 8), landing 3 another 4.

## Landings
**1. The switch and the old layout (this task).** About 4,900 lines out. 95 min, about 15 of them game runs, Opus. After it `?places=0` does nothing.
**2. What it leaves in the strokes and shaders.** About 1,300 lines out. 85 min, Opus. {after: 1}
**3. The `shared_mid` column.** About 900 lines out. 70 min, Opus. {after: 2}

Each is safe to stop after. Estimates: deletions T-7709 (1,982 lines, 49 min), T-7656 (1,692, 38 min) and T-7310 (1,202, 125 min), launch to landing. These are more tangled than the first two. Track work is normally Neon's, but Gemini is refused `npx tsc` and scripts in the scratch folder, both needed here.

## Step 0, before editing anything: today's drawing at crossovers and wide joints
By code, a placed line gets no middle pull (`networkLines.ts:1082` and `:1174`), so removing the pull cannot move one. The comparison proves it, and every landing repeats it.
- **Baseline first.** A worker may not open 8800, so in the untouched, rebased tree: start its own Vite, record the values and pictures below into its scratch folder, and run `t4153-net.mjs 1 6 nyc` and `incremental-strokes.mjs`. These are master's results. Then edit, restart Vite and repeat.
- **Tool:** `checks/play.mjs start <save> --port <own>`, game paused, a probe through `do --file`. No new standing check.
- **Saves:** Helsinki day 121 (`artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-121.save`: Tallinn quads and Terminal crossovers) in Line and Traffic view; the real New York save in Line view only, as its trips alone take about 2 min.
- **Wait, Line view:** `wait.settled()`, and `tw.renderer.net.lines.places.length > 0` (the table is empty until a layout is taken).
- **Wait, Traffic view:** `wait.final()`, set `tw.display.value` to a copy with `trackColour: "traffic"`, then wait until `tw.renderer.net.placeFigures !== undefined`, then `wait.settled()`. Without the switch no Traffic places are laid out.
- **Read** the first `count` segments of `tw.renderer.net.lines`: `seg`, `edge`, `colour`, `flags`, `level`, `lane`, `dist`, `stretch`, `band`, `places`; `net.sampleBand` and `net.sampleCurve`; and from `tw.renderer`: `bandOn`, `placesClosed`, `placeLook`, `lineWidths`. Return one hash per field and line.
- **Compare:** equal. If only the order differs, sort by line, piece and `seg`. Landing 2 changes the record, so there hash each end's place row contents, across direction and track tangent instead of raw `band`, and only the metres of `sampleBand`.
- **Power:** the probe counts lined crossovers with both ends on doubles, and lined joints of three and of four tracks. If a kind is 0 on both saves, stop and report the shape needed.
- **Pictures** at z14, z15.3 and z17, same size and camera: one such crossover and one four-track joint; on Helsinki also a crowded stretch where lines run side by side, in Traffic view. Landing 2 needs these most: the values above don't show a shader mistake.
- **Stop rule:** any difference from the baseline. If a field differs between two loads of the untouched tree, it doesn't count: say so.
- **Time (estimate, not measured):** 3 to 4 min for Helsinki, 1 to 2 for New York, before and again after: about 10 min a landing.

## T-7189's three gaps
They were one place: line 0 at 24.66915, 59.41037, z15.3, on days 77, 99 and 121. The report was of a fold (3.33 m against 2.69 m) that only the old drawing makes, with side by side off, so I expect none now. Not proven.
- **Cheap check, in landing 1:** after the edit, open days 77 and 99 too (121 is open already) on the tree's Vite, wait for places as in Line view above, and read the "drawn gap" reports (`drawnJoinBreaks` runs once `placesFinal`). About a minute each.
- None on line 0 there: T-7189 is finished. One there: note its px and file it. Don't fix it here.
- Two gaps on Helsinki's line 15 are left on purpose (notes/T-7514.md). They are not these.

## Changes, landing 1
- **linePlace.ts:** `placesOn`, `setPlaces` and the address read go. `checkPlaceLayout` stays.
- **clockClient, clock.worker, protocolEdits, linePlaces:** the `places` field of the init message goes, with every `placesOn` test.
- **networkLines.ts `buildLines`:** `bandIn`, `rowOffsets`, `keyOf`, the `lineBands` and `ribbonSlots` calls, `linePoints`, `bandPoints` and the slot and knot arguments go. The plan of each row (piece, window, reversed, stretch) stays; its type moves here from ribbonSlots, without the slot fields.
- **network.ts, clockPost.ts, clockMain.ts:** the kept `bands`, `slots` and `bandIn`, the posted `corridor` table, `sameSlotTable`, `setBandCheck`, `bandSelfTest` and the band timings go. The diagram's `besideSamples` call stays.
- **strokePost.ts, lineAhead.ts:** lines always use the places table; `BENDS` and `tableOf` go. `lineAhead.ts` calls `tableOf` when it joins stroke sets, so it takes the places table directly.
- **Traffic:** demandLayers and demandViews keep only the places path. The renderer files lose `trafficBands`, `trafficReach` and `hasTrafficBands`.
- **corridors.ts:** the steadying half goes. `besideSamples` stays as it is, incremental path included, so the diagram is untouched.
- **checks/t4153-net.mjs:** `?places=0`, `--traffic` and the self-tests `orders` and `strokes` go, with `netSelfTest`. The `corridors` self-test and its fault in corridors.ts go too: only lineBands compared what it breaks, and this script never builds the diagram. Node has no layout worker, and `linePlaces.ts` fetches the WASM before it makes one, so stub `fetch` to never answer. A failed layout prints an error, which this check counts as a failure. It then compares lines on their own rails, patched against whole.

## Changes, landing 2
**Many names here sound old and are live.** Before removing a term, name the line that makes it constant; if you can't, it stays.

*Live today, must stay:*
- **`u_band_traffic`**: 1 in Traffic view; gives the riders' widths and the pale band.
- **`tBand`**: true in Traffic view outside station boxes, so not dead either, though the check says so. It stops a line narrowing in its slot (`bandOut` 0) and draws crowded red edges late (`waitIn`). Only its shift, pair-edge and pitch arms go. `VIEW_DIFFERENCES` in strokeWidth.ts and its test follow.
- **`band.z`** in the stroke shader: with places it is the share (`placeBand`), read by `bandOut`, `bandShare`, `shared` and the gap (`u_band_gap`, `bandGapPx`).
- **`u_curve`, `curveTexel`, `curveTable`, `sampleCurve`**: carry each train's place rows. Only `curveShift`, `u_curve_tail` and the bend tail go. `trainBandGLSL` holds both kinds, so split it.
- **`u_bands`**: trains' px a line width. **The metres half of `sampleBand`** (`lb.z`): how far a train is from its line's stroke.
- **`NetworkBuffers.bends`, `sampleBend`, `u_bends`**: the track's own curves for trains. Only the strokes' `Strokes.bends` is old.
- **`patch.bendRanges`**: also the range of the places table.
- **`lineGrowth`** for track strokes (`u_kind` 0). Only its line arms go.
- **`bandFold`, `placesClosed`**; in oneWayMarks, a lone chevron's `a_band`, `a_along` and `a_more.w`, which share attributes with loop chevrons.
- **The no-places arms** (side by side off, paint views, Traffic before its places): a line on its own rail with the middle pull. Drop the band terms there, not the arm; the pull goes in landing 3.

*Goes:*
- **bandConstants.ts:** pitch units, slot shift, ramps, bends, knots, slot table, profiles, smoothing constants, `pairExtra`, `bandAt`, `bandBounds`, `BAND_GLSL`, `ribbonMember`, and the counts in the record. `lineShiftPx` keeps only its middle-pull term.
- **Shaders and their TypeScript twins:** the slot, metres, bend, knot, pair-edge and count terms of line strokes, `u_stroke_bends`, `u_band_pitch`, `ridersAlone`, `bandStrength`, and the branches for `u_place_closed` below 0. The renderer's -1 before its first draw becomes a value in range.
- **Readers of `bandAt` and `bandBounds`:** pick and `bandReach` keep the reach of a place and of the middle pull; networkEval reads the metres from `sampleBand` alone.
- **strokeLod, strokeGather, rendererStrokes, rendererTrains, lineAhead, trackStrokes:** the strokes' `bends` and `knot`. `F_EASE` goes only if nothing sets it any more.
- **checks/t4153-net.mjs:** its train-on-stroke test uses `FIXED_PITCH` and `strokeBand`; it takes the stroke on its rail instead.

## Changes, landing 3
- **sim:** `drawn.rs` loses the shared-middle items and the fade points of `line_chainages`; `tangent` stays. `polylines.rs` `sample_into` and `LINE_PT_STRIDE` lose the column.
- **app:** `LINE_PT_STRIDE` in railPolylines.ts changes in the same landing. `mid`, `railOff`, `a_rail_off` and `lineShiftPx` go, also from t4153-net.mjs. `railOffAt` and `railOffsetsM` in networkEdges and trackStrokes stay unless the search shows only `mid` used them.
- Without the fade points a drawn row has fewer points on the same rail. Compare positions along it, not bytes.

## Deletes
- Landing 1: lineBands.ts, ribbonSlots.ts, ribbonSlots.test.ts, ribbonSlots.z15.json, trafficBands.ts, bandRuns.ts; the steadying half of corridors.ts and its tests; `?places`; the old parts of networkLines, network, strokePost and t4153-net.
- Landing 2: the old half of bandConstants.ts and its test; bend and knot fields; dead shader terms.
- Landing 3: the shared-middle code in drawn.rs and polylines.rs, its tests, `a_rail_off`, `lineShiftPx`.
- No fallback stays.

## What the player will see
Landings 1 and 2: nothing. Landing 3: for the seconds before a line's place arrives, a line on one side of a double sits on its own rail instead of nearer the middle, about 1 px at zoom 15. No text, no changelog item.

## Not asked for
Nothing. Landing 3's look is settled (top).

## Edit time and derived state
- Edit time: less work per edit (the tests for the old layout and the band timings go). No new scan, no skipped cache.
- Derived state: none added. The kept orders, slots and knots go.

## Files, landing 1 (landed)
Landing 1, none new.

Code:
- trainworld/app/src/map/lineBands.ts#*
- trainworld/app/src/map/ribbonSlots.ts#*
- trainworld/app/src/map/trafficBands.ts#*
- trainworld/app/src/map/bandRuns.ts#*
- trainworld/app/src/map/linePlace.ts#placesOn#setPlaces
- trainworld/app/src/map/lineAhead.ts#tableOf
- trainworld/app/src/map/networkLines.ts#buildLines#linePoints#bandPoints#windowPoints
- trainworld/app/src/map/network.ts#networkSteps
- trainworld/app/src/map/networkEdges.ts#netSelfTest
- trainworld/app/src/map/networkTypes.ts#NetworkBuffers
- trainworld/app/src/map/corridors.ts#steadyBeside#besideChanged
- trainworld/app/src/map/strokePost.ts#tableOf#bendCount#lay
- trainworld/app/src/map/demandLayers.ts#placesOn#trafficBands
- trainworld/app/src/map/demandViews.ts#placesOn
- trainworld/app/src/map/trafficHold.ts#placesOn
- trainworld/app/src/map/renderer.ts#trafficBands#trafficReach#placesOn
- trainworld/app/src/map/rendererParts.ts#viewStrokeSetup#bandFold
- trainworld/app/src/map/rendererDraw.ts#hasTrafficBands
- trainworld/app/src/map/rendererTrains.ts#trafficBands
- trainworld/app/src/workers/clockMain.ts#bandLaps#bandWork
- trainworld/app/src/workers/clockPost.ts#sameSlotTable
- trainworld/app/src/workers/linePlaces.ts#placesFinal#askPlaces
- trainworld/app/src/diagram/graph.ts#lineBands
- trainworld/app/src/diagram/layout.ts#lineBands
- trainworld/checks/t4153-net.mjs

Tests:
- trainworld/app/src/map/ribbonSlots.test.ts#*, and trainworld/app/src/map/ribbonSlots.z15.json
- trainworld/app/src/map/corridors.test.ts#steadyBeside
- trainworld/app/src/map/strokePost.test.ts#placesOn
- trainworld/app/src/map/linePlace.test.ts#placesOn
- trainworld/app/src/map/strokeWidth.test.ts#linePoints#flagRe
- trainworld/app/src/workers/linePlaces.test.ts#placesOn
- trainworld/app/src/workers/clockInvariants.test.ts#placesOn

Docs (every `placesOn` or old-layout mention):
- trainworld/docs/ui-map.md
- trainworld/docs/ui-demand-views.md
- trainworld/docs/architecture.md
- trainworld/docs/code-map.md
- trainworld/docs/memory-breakdown.md
- trainworld/docs/ui-diagram.md
- trainworld/docs/track-rules.md (R39's files)

## A few lines beside T-8006, made last

The places message in these three files; T-8006 has other lines of them, and whoever lands second rebases.

- trainworld/app/src/workers/clockClient.ts#placesOn
- trainworld/app/src/workers/clock.worker.ts#setPlaces#setBandCheck
- trainworld/app/src/workers/protocolEdits.ts#ToClock

## Production files
- `trainworld/app/src/map/bandConstants.ts#*`
- `trainworld/app/src/map/bandConstants.test.ts#*`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/oneWayMarks.ts#*`
- `trainworld/app/src/map/oneWayMarks.test.ts#*`
- `trainworld/app/src/map/pick.ts#*`
- `trainworld/app/src/map/drawnJoins.ts#*`
- `trainworld/app/src/map/drawnJoins.test.ts#*`
- `trainworld/app/src/map/networkEval.ts#*`
- `trainworld/app/src/map/networkEval.test.ts#*`
- `trainworld/app/src/map/strokeWidth.ts#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/app/src/map/strokeLod.ts#*`
- `trainworld/app/src/map/strokeGather.ts#*`
- `trainworld/app/src/map/strokePost.ts#*`
- `trainworld/app/src/map/strokePost.test.ts#*`
- `trainworld/app/src/map/renderer.ts#*`
- `trainworld/app/src/map/rendererParts.ts#*`
- `trainworld/app/src/map/rendererStrokes.ts#*`
- `trainworld/app/src/map/rendererTrains.ts#*`
- `trainworld/app/src/map/rendererDraw.ts#*`
- `trainworld/app/src/map/lineAhead.ts#*`
- `trainworld/app/src/map/lineAhead.test.ts#*`
- `trainworld/app/src/map/trackStrokes.ts#*`
- `trainworld/app/src/map/networkLines.ts#*`
- `trainworld/app/src/map/networkTypes.ts#*`
- `trainworld/checks/incremental-strokes.mjs#*`
- `trainworld/checks/t4153-net.mjs#*`
- `trainworld/docs/ui-map.md`

(Landing 2 only.)

## Files, landing 3 (not for landings 1 and 2)
trainworld/sim/src/track/drawn.rs, wasm/polylines.rs, wasm/polylines_tests.rs, wasm/tests/answer_tests.rs. trainworld/app/src/workers/railPolylines.ts and protocolState.ts. In map/: networkLines, networkEdges, trackStrokes, bandConstants, rendererShaders, oneWayMarks, pick, drawnJoins and networkEval, with their tests. trainworld/checks/t4153-net.mjs. trainworld/docs/track-rules.md (R38).

**Overlaps with trees not landed (checked 12-27):** none by function.
- t8011: only docs/code-map.md. t7916: `clockClient.ts` and `protocolState.ts`, both only the `stationsAhead` message, and code-map.md.
- t8006: `clock.worker.ts` `enqueue`, `protocolEdits.ts`, `clockQueries.ts`, `stopMarkers.ts`. t7997: ui-map.md. t8049: code-map.md.
- t5900 (two weeks old): `clockClient.ts`, `clockMain.ts`, `mapView.ts`, two docs. Whichever is second rebases.
- r0521 (the hotfix branch): t4153-net, rendererShaders, protocolState, two docs. Landing after it is easiest.

## Done command and tests
- `npx tsc --noEmit -p trainworld/app/tsconfig.json`, and `npm run test:ts --prefix trainworld/app -- src/map/<x>.test.ts` for each test file touched.
- `node trainworld/checks/t4153-net.mjs 1 6 nyc` after landings 1 and 2 (its header says nyc takes about 2 min). A failure the step 0 baseline also has is not yours.
- `node trainworld/checks/incremental-strokes.mjs` after landings 1 and 2.
- Landing 3: t4153-net again, and `agent_cargo.py test polylines`, `test places`, `wasm`.
- Search at the end of each landing: no reader of a deleted name, in docs too.
- Game: step 0's comparison, plus the three gap saves in landing 1. That is more than the "App logic" row's one game run, so the brief must allow it by name.
- Fixtures: the saves above. No new tests. Tests that check only the old layout go; a test of today's drawing that builds its strokes with an old writer is moved to a places table, not dropped. strokeWidth.test's `linePoints` case goes with `linePoints`: nothing is left there to move a stroke.

VERDICT: simplest

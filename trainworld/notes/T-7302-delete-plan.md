# T-7302 plan: the old line drawing leaves the code

Written 2026-12-27 against master 77c9084ee. Nothing was run: claims come from reading and searching. "Places" is today's drawing (`sim/src/track/places/`, `app/src/map/linePlace.ts`). Paths are under `trainworld/`; `map/` is `app/src/map/`. The notes T-7302-plan.md, -build-plan, -diagnosis and -mockup are a different job; take nothing from them.

## Read first: one part is not yet dead
- **`shared_mid` still draws, for lines that have no place yet.** `networkLines.ts:1082` passes `places ? undefined : wp.mid`. A line has no place:
  - from a save's lines first showing to its first layout (New York about 16 s on a busy machine, notes/T-7373.md);
  - when newly made, until the next layout;
  - when the layout worker fails.
- In that time, zoomed out, a line on one rail of a double is drawn nearer the double's middle: up to 2 m on an ordinary double (about 1 px at z15), more at wide islands. Without the column it sits on its own rail, then moves when its place arrives.
- So deleting it is not strictly "nothing changed on the map". That is Anita's question below, and it is landing 3. Landings 1 and 2 change nothing and need no answer.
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
| `placesOn`, `setPlaces`, `?places` | demandLayers, demandViews, networkLines, renderer, rendererParts, strokePost, linePlaces, `clockClient.ts:501`, `clock.worker.ts:272`; t4153-net:63 | old |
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
**1. The switch and the old layout (this task).** About 4,900 lines out. 85 min, Opus. After it `?places=0` does nothing.
**2. What it leaves in the strokes and shaders.** About 1,300 lines out. 85 min, Opus. {after: 1}
**3. The `shared_mid` column.** About 900 lines out. 70 min, Opus. {after: 2, Anita's yes}

Each is safe to stop after. Estimates: deletions T-7709 (1,982 lines, 49 min), T-7656 (1,692, 38 min) and T-7310 (1,202, 125 min), launch to landing. These are more tangled than the first two. Track work is normally Neon's, but Gemini is refused `npx tsc` and scripts in the scratch folder, both needed here.

## Step 0, before deleting: today's drawing at crossovers and wide joints
By code, a placed line gets no middle pull (`networkLines.ts:1082` and `:1174`), so removing the pull cannot move one. The comparison proves it and is reused by every landing.
- **Tool:** `checks/play.mjs`, one game on 8800 (master's build) and one on the tree's Vite, both paused, with a probe through `do --file`. No new standing check.
- **Saves:** `artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-121.save` (Tallinn quads and Terminal crossovers) and the real New York save.
- **Wait:** `window.tw.renderer.net.lines.places` has rows, and `renderer.netVersion` is the same on two reads in a row.
- **Read:** from `tw.renderer.net.lines`, for the first `count` segments: `seg`, `edge`, `flags`, `level`, `lane`, `dist`, `band`, and `places`. Then the same for Traffic after `wait.final()`.
- **Compare:** equal byte for byte. If only the order differs, sort by line, piece and `seg`. Landing 2 changes the record, so there compare each segment end's place row contents, across direction and track tangent instead of raw `band`.
- **Power:** the probe also counts lined crossovers whose two ends are both on doubles, and lined joints of three and of four tracks. If a kind is 0 on both saves, stop and report the shape needed.
- **Pictures:** one crossover and one four-track joint from that list, at z14, z15.3 and z17, in Line and Traffic view, both builds.
- **Stop rule:** any difference from master. If 8800 differs from itself on a second load, that field doesn't count: say so. If 8800 was built before the tree's base, ask for a rebuild.
- About a minute a save after it opens.

## T-7189's three gaps
They were one place: line 0 at 24.66915, 59.41037, z15.3, on days 77, 99 and 121. The report was of a fold (3.33 m against 2.69 m) that only the old drawing makes, with side by side off, so I expect none now. Not proven.
- **Cheap check, in landing 1:** open days 77, 99 and 121 on the tree's Vite, wait for places, and read the "drawn gap" reports (`drawnJoinBreaks` runs once `placesFinal`). About a minute each.
- None on line 0 there: T-7189 is finished. One there: note its px and file it. Don't fix it here.
- Two gaps on Helsinki's line 15 are left on purpose (notes/T-7514.md). They are not these.

## Changes, landing 1
- **linePlace.ts:** `placesOn`, `setPlaces` and the address read go. `checkPlaceLayout` stays.
- **clockClient, clock.worker, linePlaces:** the `places` field of the init message goes, with every `placesOn` test.
- **networkLines.ts `buildLines`:** `bandIn`, `rowOffsets`, `keyOf`, the `lineBands` and `ribbonSlots` calls, `linePoints`, `bandPoints` and the slot and knot arguments go. The plan of each row (piece, window, reversed, stretch) stays; its type moves here from ribbonSlots, without the slot fields.
- **network.ts, clockPost.ts, clockMain.ts:** the kept `bands`, `slots` and `bandIn`, the posted `corridor` table, `sameSlotTable`, `setBandCheck`, `bandSelfTest` and the band timings go. The diagram's `besideSamples` call stays.
- **strokePost.ts:** lines always use the places table; `BENDS` and `tableOf` go.
- **Traffic:** demandLayers and demandViews keep only the places path. The renderer files lose `trafficBands`, `trafficReach` and `hasTrafficBands`.
- **corridors.ts:** the steadying half goes. `besideSamples` stays as it is, incremental path included, so the diagram is untouched.
- **checks/t4153-net.mjs:** `?places=0`, `--traffic` and the self-tests `orders` and `strokes` go, with `netSelfTest`. The `corridors` self-test goes only if nothing it breaks is still compared; say which. Node has no layout worker, so give the script a layout that never answers: a failed one prints an error, which this check counts as a failure. It then compares lines on their own rails, patched against whole.

## Changes, landing 2
- **bandConstants.ts, out:** pitch units, slot shift, ramps, bends, knots, slot table, profiles, smoothing constants, `pairExtra`, `bandAt`, `bandBounds`, `BAND_GLSL`, `trainBandGLSL`, `ribbonMember`, and the counts in the record. **Stays:** band width, share and gap, the across and tangent code, place rows, `sampleOnStroke`. `lineShiftPx` keeps only its middle-pull term.
- **Shaders and their TypeScript twins** (rendererShaders, oneWayMarks, pick, drawnJoins, networkEval, strokeWidth): the terms that are always 0 with places on go: slot, bend, knot, pair edge, `u_stroke_bends`, `u_band_pitch`, `u_band_traffic`, and the branches for `u_place_closed` below 0. Before removing one, name the line that makes it constant. Trains keep their distance to the line's stroke (`lb.z`).
- **strokeLod, strokeGather, rendererStrokes, rendererTrains, lineAhead, trackStrokes:** the `bends` and `knot` fields.

## Changes, landing 3
- **sim:** `drawn.rs` loses the shared-middle items and the fade points of `line_chainages`; `tangent` stays. `polylines.rs` `sample_into` and `LINE_PT_STRIDE` lose the column.
- **app:** `LINE_PT_STRIDE` in railPolylines.ts changes in the same landing. `mid`, `railOff`, `a_rail_off` and `lineShiftPx` go. `railOffAt` and `railOffsetsM` in networkEdges and trackStrokes stay unless the search shows only `mid` used them.
- Without the fade points a drawn row has fewer points on the same rail. Compare positions along it, not bytes.

## Deletes
- Landing 1: lineBands.ts, ribbonSlots.ts, ribbonSlots.test.ts, ribbonSlots.z15.json, trafficBands.ts, bandRuns.ts; the steadying half of corridors.ts and its tests; `?places`; the old parts of networkLines, network, strokePost and t4153-net.
- Landing 2: the old half of bandConstants.ts and its test; bend and knot fields; dead shader terms.
- Landing 3: the shared-middle code in drawn.rs and polylines.rs, its tests, `a_rail_off`, `lineShiftPx`.
- No fallback stays.

## What the player will see
Landings 1 and 2: nothing. Landing 3: for the seconds before a line's place arrives, a line on one side of a double sits on its own rail instead of nearer the middle, about 1 px at zoom 15. No text, no changelog item.

## Not asked for
- **Anita:** may a line sit on its own rail for the seconds before its place arrives (after opening a save, or for a new line), instead of about 1 px nearer the double's middle? I'd say yes: every line moves to its place at that moment anyway. Landing 3 waits for this.

## Edit time and derived state
- Edit time: less work per edit (the tests for the old layout and the band timings go). No new scan, no skipped cache.
- Derived state: none added. The kept orders, slots and knots go.

## Production files
Landing 1 (none new):
- trainworld/app/src/map/lineBands.ts#*
- trainworld/app/src/map/ribbonSlots.ts#*
- trainworld/app/src/map/trafficBands.ts#*
- trainworld/app/src/map/bandRuns.ts#*
- trainworld/app/src/map/linePlace.ts#placesOn#setPlaces
- trainworld/app/src/map/networkLines.ts#buildLines#linePoints#bandPoints#windowPoints
- trainworld/app/src/map/network.ts#networkSteps
- trainworld/app/src/map/networkEdges.ts#netSelfTest
- trainworld/app/src/map/networkTypes.ts#NetworkBuffers
- trainworld/app/src/map/corridors.ts#steadyBeside
- trainworld/app/src/map/strokePost.ts#tableOf#bendCount#lay
- trainworld/app/src/map/demandLayers.ts, trainworld/app/src/map/demandViews.ts (each `placesOn` site)
- trainworld/app/src/map/renderer.ts, rendererParts.ts, rendererDraw.ts, rendererTrains.ts in the same folder (each `trafficBands` and `placesOn` site)
- trainworld/app/src/workers/clockClient.ts, clock.worker.ts, clockMain.ts, clockPost.ts, linePlaces.ts in the workers folder (each site in the table)
- trainworld/checks/t4153-net.mjs
- Tests: ribbonSlots, corridors, strokePost, linePlace, linePlaces, clockInvariants, strokeWidth (`flagRe`)
- Docs: trainworld/docs/ui-map.md, code-map.md, memory-breakdown.md, ui-diagram.md, track-rules.md (R39's files), and comments in trainworld/app/src/diagram/graph.ts and layout.ts

Landing 2: bandConstants, rendererShaders, oneWayMarks, pick, drawnJoins, networkEval, strokeWidth, strokeLod, strokeGather, strokePost, rendererStrokes, rendererTrains, rendererDraw, lineAhead, trackStrokes and networkTypes in trainworld/app/src/map/, their tests, trainworld/checks/incremental-strokes.mjs.

Landing 3: trainworld/sim/src/track/drawn.rs, wasm/polylines.rs, wasm/polylines_tests.rs, wasm/tests/answer_tests.rs; trainworld/app/src/workers/railPolylines.ts, protocolState.ts; networkLines, networkEdges, trackStrokes, bandConstants, rendererShaders, oneWayMarks, pick, drawnJoins and networkEval in map/; track-rules.md (R38).

**Overlaps with trees not landed (checked 12-27):** none by function.
- t8011: only docs/code-map.md. t7916: `clockClient.ts` and `protocolState.ts`, both only the `stationsAhead` message, and code-map.md.
- t8006: `clock.worker.ts` `enqueue`, `protocolEdits.ts`, `clockQueries.ts`, `stopMarkers.ts`. t7997: ui-map.md. t8049: code-map.md.
- t5900 (two weeks old): `clockClient.ts`, `clockMain.ts`, `mapView.ts`, two docs. Whichever is second rebases.
- r0521 (the hotfix branch): t4153-net, rendererShaders, protocolState, two docs. Landing after it is easiest.

## Done command and tests
- `npx tsc --noEmit -p trainworld/app/tsconfig.json`, and `npm run test:ts --prefix trainworld/app -- src/map/<x>.test.ts` for each test file touched.
- `node trainworld/checks/t4153-net.mjs 1 6 nyc` after landings 1 and 2 (its header says nyc takes about 2 min). Also run it on master first: a failure there too is not yours.
- `node trainworld/checks/incremental-strokes.mjs` after landings 1 and 2.
- Landing 3: `agent_cargo.py test polylines`, `test places`, `wasm`.
- Search at the end of each landing: no reader of a deleted name, in docs too.
- Game: step 0's comparison, plus the three gap saves in landing 1. That is more than the "App logic" row's one game run, so the brief must allow it by name.
- Fixtures: the saves above. No new tests. Tests that check only the old layout go; a test of today's drawing that builds its strokes with an old writer is moved to a places table, not dropped.

VERDICT: simplest

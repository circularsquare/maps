1.
VERDICT: simplest
Deleting the unreachable `?places=0` layout, then its leftover stroke/shader terms, then `shared_mid` leaves one drawing model with no fallback.
rule: A line draws at its stored place, or on its own rail before its place arrives; exceptions: none (after landing 3).

2. edit time ok
Deletes old-layout checks, band timings, and `corridor` table work; adds no scans, caches, or per-edit work.

3. derived state: none
Removes kept `bands`, `slots`, `bandIn`, and `corridor` state; adds none.

4. visible: as asked
Landings 1 and 2 change nothing on the map; landing 3's pre-place position on its own rail is already settled by the orchestrator.

5. limits: ok
No fixed speed or memory stop rules. R39 keeps its 29 words (≤ 30) in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L181) and updates its code/test columns; landing 3 trims R38 (currently 26 words, [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L180)).

6. gaps:
- **Step 0 cannot use `8800` (worker allowlist refusal):** [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L121), [L413-L418](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L413-L418), [L439](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L439) puts `"8800"` in `DENY_WORDS` for both Claude and Gemini workers, and [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L170) requires `--port`. Fix: run the baseline on the worker's own Vite *before* editing, save buffers/shots to scratch, then compare after editing.
- **Step 0 wait, Traffic coverage, and timing:** "two reads in a row" of `renderer.netVersion` is trivially equal if immediate; use `wait.settled()` + `places.length > 0`. For Traffic, `wait.final()` alone never computes Traffic places unless the probe switches to Traffic view (`trackColour === "traffic"`, [demandViews.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandViews.ts#L104)) and waits for `renderer.net.placeFigures !== undefined`. Also compare `colour`, `stretch`, and renderer state (`bandOn`, `placesClosed`, `placeLook`, `lineWidths`) so renderer/shader regressions aren't missed outside the 2 shot spots. Timing is ~3–4 min/save/build, not ~1 min (`wait.final()` on New York is ~2 min on 3 cores, [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L16)).
- **Missed callers / files in Landing 1:**
  - [lineAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L13) and [L230](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineAhead.ts#L230) import and call `tableOf` from `strokePost.ts`; deleting `tableOf` in Landing 1 breaks compilation unless `lineAhead.ts` is updated in Landing 1.
  - [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L427) owns `places?: boolean` on `ToClock` (missing from Landing 1's file list).
  - [strokeWidth.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L14) and [L859](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeWidth.test.ts#L859) import and call `linePoints` from `networkLines.ts` (plan only notes `flagRe`).
  - [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L549) and [ui-demand-views.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-demand-views.md#L112) still mention `placesOn`.
  - In [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L68), the `corridors` self-test fault ([corridors.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/corridors.ts#L435)) is dead once `lineBands` goes (`t4153-net.mjs` never calls `diagramGraphs`/`besideSamples`), so it can be removed. Also note `linePlaces.ts:95` calls `fetch(wasmUrl)` before `new Worker(...)` ([linePlaces.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/linePlaces.ts#L95-L102)), so stubbing a never-answering layout in Node must intercept `fetch` (or `compile`), not just `Worker`.
- **Wrong deletion in Landing 2:** `u_band_traffic` is **not** always 0 with places on — it is `1` in Traffic view ([rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L152), [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L219)) and drives `trafficLine` / `trafficWidth` in [rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L472) and [L508](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L508). Only `tBand` ([L494](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L494)) is dead.
- **Missed check updates in Landings 2 & 3:** [t4153-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L65) imports `FIXED_PITCH`, `bandAt as strokeBand` (deleted in Landing 2, used at [L221-L225](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L221-L225), [L273](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L273)) and `lineShiftPx` (deleted in Landing 3); add `t4153-net.mjs` to both landings.
- **Master results not recorded:** Plan states "Nothing was run" and leaves `t4153-net.mjs 1 6 nyc` / `incremental-strokes.mjs` master baselines to the worker. (All other done commands pass `worker_allowlist.py` for Opus; held saves `trainsworld-helsinki-day-{77,99,121}.save` exist.)

### Brief-specific checks (Landing 1 reachability & split)
- **Unreachable for players (proven):**
  - Published play & 8800: `placesOn` ([linePlace.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/linePlace.ts#L5)) reads only `?places=0`, independent of `localExtras()`/`published` ([localExtras.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/localExtras.ts#L2-L9)).
  - `&next=1`: `nextRules()` never touches `placesOn` or old band code (`ghostLocal.ts`, `clock.worker.ts`, `clockMoney.ts`, `clockSaveOpen.ts`, `clockWorked.ts`, `realRoute.worker.ts`, `saveFile.ts`).
  - Traffic, profit, speed views: Profit/speed set `paintCode` and draw no line strokes ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L106), [L179](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L179)); Traffic calls `trafficBands` only behind `!placesOn` ([demandLayers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L266), [L283](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L283), [L294](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandLayers.ts#L294); [demandViews.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/demandViews.ts#L93)).
  - Phones: `mobileDevice()` ([deviceMemory.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/deviceMemory.ts#L13)) is only read by `lineTool.ts`, `toolParts.ts`, `demandClientCache.ts`; never disables `placesOn`.
  - Loading & failed/late layout worker: `networkLines.ts` skips `bandIn` ([L1049](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1049)), `lineBands` ([L1065](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1065)), and `ribbonSlots` ([L1154](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1154)) unconditionally when `placesOn` is true; `linePlaces.ts:87-90` logs and leaves `row.places` undefined on failure without falling back.
  - Buses, ferries, busways: buses/ferries skip `bandIn` (`l.bus`, [networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1050)) and draw in `busLayer.ts`; busways are track strokes (`BUSWAY_LOOK`, [trackStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackStrokes.ts#L299)).
  - Network diagram: reads only `besideSamples` ([clockPost.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPost.ts#L81)) and `SAMPLE_M`/`EdgeSamples`/`RawBeside` ([graph.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/diagram/graph.ts#L8)), which stay.
  - Standing checks/tools: only `checks/t4153-net.mjs` imports deleted Landing 1 symbols (`diagram-saves.mjs`, `t3157-look.mjs`, `t3264-overlaps.mjs` are already absent from `checks/`).
- **Split soundness:** Sound; master stays whole after each landing once the missed files above (`lineAhead.ts`, `protocolEdits.ts`, `strokeWidth.test.ts`, `t4153-net.mjs`) and keeping `u_band_traffic` in Landing 2 are fixed.

## Goals
goal L3 still untrue: deleting the old drawing does not change the active places drawing (known redraw gaps such as lines on one track covering each other once bundles open remain); held by nobody.
goals: none further away

CHECK: PASS WITH FIXES

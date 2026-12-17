# T-6892 plan: a camera move that leaves the pointer's map spot alone redoes no tool hover

**Call made mid-build, 12-17 17:22 (orchestrator, to t6892):** Neon code review PASS (artifacts/trainworld/gemini/t6892-review.md). The US packs (NYC included) are offline until world data's US rebuild finishes, so do your one game run on a fresh Berlin game (?new=1 over Berlin) instead: arm the station tool, then the track tool with a click placed, drag-pan and wheel-zoom, and show the hover-call counts before and after (skipped on drag, redone on wheel). One screenshot of the ghost after a drag, copied to artifacts/trainworld/review/t6892-drag.png. Then report with Fate.

**Call made mid-build, 12-17 17:23 (orchestrator, answering t6892's question 1):** Orchestrator: yes, leave it in scratch/t6892/t6892-drag.png; I'll copy it to review/ after your report. Don't try to write review/ yourself. Question: "The worker sandbox and worker_copy restrict writes to tree, scratch and temp. The review directory is a shared junction. Can the orchestrator copy C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6892/t6892-drag.png to artifacts/trainworld/review/t6892-drag.png after the probe, or is there an approved copy command? I recommend orchestrator copy to keep the worker write boundary."

## Calls from the plan check (orchestrator 15, 12-17, notes/T-6892-check.md)
- The recorded hover input keys the world by `clickWorld()` (what `Tools.move` and its helpers read, including pending edit patches), not `world.peek()`.
- fps_bench `--tool`: jump the map to `center` first, then project the nearest station to the screen for the pointer move or click; clear `window.tw.overlay.drawMs` at the start of each phase.
- Builder is Astra (its rules allow `node --check trainworld/tools/fps_bench.mjs`). Measuring is not part of this landing: a bench builder runs fps_bench after landing once builders may (T-6895).

Written 12-17 against master 35138f939, read only (nothing run). Starting point: notes/T-6891-survey.md, section 2 and
fix A. Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`.

## Simplest model and invariant
- **What the hover depends on.** `Tools.move` works out the hover (snap, station kind, beside track, street and real
  snaps, the preview request, the station check) from the pointer's map spot, the camera's pixel scale (snap reach is
  in px: zoom, pitch, bearing), the tool and the tools' world. `cameraMoved` (trackDraw.ts) reruns all of it on every
  MapLibre `move` while a track or station hover exists, which with the pointer on the map is always.
- **Store once.** `move` records what it was worked out from: the spot (lng, lat as passed in), zoom, pitch, bearing,
  the tool and the `world.peek()` object. `cameraMoved` projects the recorded spot to the screen; when that lands within
  0.5 px of the pointer's screen point and the other five are equal, it returns.
- **Invariant:** the hover is worked out again only when one of its inputs changed. A drag pan keeps the grabbed spot
  under the pointer (the window mousemove capture listener in the `Tools` constructor keeps `pointer.px/py` current
  while a button is held), so every frame of a drag repeats nothing. A wheel zoom, the zoom buttons, the arrow keys, a
  fly-to and drag inertia still move the spot or the scale under a still pointer, and redo it as today (T-4208's reason
  for the hook stands).
- **"At most once a frame" needs no code.** MapLibre already sums gesture input and applies it once per animation
  frame (handler_manager.ts `_applyChanges`, from its `_requestFrame`), and camera animations fire one `move` per
  render frame. Deferring the redo to a rAF of our own would draw the ghost a frame behind the map. Nothing added.
- **Why nothing simpler works.** Throttling by time would let the ghost lag a zoom; dropping the hook brings back
  T-4208 (the ghost's end left at the pointer's old map spot after a zoom).
- **Not `pointer.lng/lat` as the key.** stationFree.ts `freeClick` writes `tk.pointer` without running `move`, so the
  key is its own field, written only by `move`.
- **Inputs outside the key.** The station settings already redraw through the constructor effect that watches
  `buildPlatform`, `buildTramPlatform`, `stationKind`, `stationTemplate`, `stationTracks`; that effect also clears the
  key, so the next camera move after a station setting change redoes the hover as today. Ctrl goes through
  `noSnapFrom`, which calls `move` (key updated). A track-tool setting flipped by a key while the pointer rests and the
  map is then dragged keeps the ghost as it was until the pointer moves, as it already does today with a still camera.
- **Track rules:** none touched. Rows added 0, removed 0.

## Measuring step, in this landing
`tools/fps_bench.mjs` arms no tool and moves the camera only by `jumpTo`, which shifts the spot under a still pointer
(the keyboard case, which this fix cannot skip). It gains, in the same landing, because this is the only task it
measures (T-6891 measures with the bench's existing phases):
- **`--tool station|track`.** After the save is drawn, before the phases: `window.tw.tool.value = <tool>`; a real
  Playwright `page.mouse.move` to the screen point of the station nearest the sweep centre (stations sit on track, so
  the hover snaps and the station tool shows its ghost). For `track`, a click there starts a run, then the pointer moves
  150 px right so a preview is asked for and the ghost is drawn.
- **A `drag_pan` phase, only with `--tool`.** In-page rAF recording as the other phases; from Node, `page.mouse.down`
  at the pointer, then 150 `page.mouse.move` steps about 16 ms apart along a fixed figure-eight (about 300 px wide),
  then `page.mouse.up`. Same path for both builds. The existing three `jumpTo` phases still run with the tool armed.
- **`--workers 0` is Cores on Auto** (the page's `demandWorkers=0`). Today `Number(x) || 3` turns 0 into 3.
- **Per phase, `overlayDrawMs`:** `window.tw.overlay.drawMs.avg()` read at the end of each phase.
- The usage line and header comment take the new flags.

## Places that change
- **trackDraw.ts `cameraMoved`:** the early return above, before building the event.
- **tools.ts `Tools`:** one field for the recorded key (spot, zoom, pitch, bearing, tool, world). `move` writes it,
  where it sets `this.pointer` (before the point tool's return, since `cameraMoved` repeats the point tool's
  `pointSpot` too). The constructor's station-settings effect clears it.
- **trainworld/tools/fps_bench.mjs:** `parseArgs` (`--tool`, `--workers 0`), `runSweepInPage` (overlayDrawMs per
  phase), a drag phase run from `main` around the in-page recorder, the tool set-up before the sweep, `usage`.

## Readers, from a search
- **`cameraMoved`:** tools.ts:238 (`map.on("move", ...)`), its only caller; trackDraw.ts:582 owns it.
- **`Tools.move`** (owner tools.ts:513), every caller writes the key through it: main.ts:780, :787; tools.ts:242
  (world anchor moved), :386 (`noSnapFrom`), :602, :610, :612, :622 (taps); toolTouch.ts:100; toolWait.ts:133, :139;
  trackDraw.ts:586.
- **`tk.pointer` writers** (not the key, listed because the key must not lean on them): tools.ts:208, :236, :532,
  :706; stationFree.ts:158.
- **fps_bench.mjs:** run by hand and by bench builders only; no check or tool imports it.

## Deletes
Nothing.

## What the player will see
Panning by dragging with the station or track tool picked gets smoother: the ghost, ring and tag stay on the same
spot of the map, as now, without the hover being worked out again each frame. Zooming with the wheel or buttons, the
arrow keys and a fly-to behave exactly as now. No new player text, no changelog item unless the measure shows a clear
gain (then one item, area the orchestrator's pick: "Panning with the station or track tool picked is smoother").

## Not asked for
- **Not in this landing:** the station tool's ghost box, rings and tag are still rebuilt from scratch every frame while
  the map moves (survey suspect 2). Filed below.
- Question for her, only if the measure shows the tool's direction arrows are a big part of what is left: hide the
  one-way arrows on all track while the map moves with the track tool picked? (Visible, so hers.)

## Edit time and derived state
- **Edit time:** nothing added per edit or preview. `cameraMoved` adds one `map.project` per `move`.
- **Derived state:** the recorded key on `Tools`. Kept in sync by having one writer (`move`) and one clearer (the
  station-settings effect).

## Production files
- trainworld/app/src/map/trackDraw.ts#cameraMoved
- trainworld/app/src/map/tools.ts#Tools#move#constructor
- trainworld/tools/fps_bench.mjs#parseArgs#runSweepInPage#main#usage

## Done command and tests
- `npm run check --prefix trainworld/app`
- `node --check trainworld/tools/fps_bench.mjs`
- One game run (App logic budget) through `checks/play.mjs` on `T-007-real-nyc.save`, station tool then track tool
  (with a run started): wrap `window.tw.tools.move` to count calls. It must show: during a mouse drag of the map, 0
  calls after the drag's first frame while the ghost stays on the same map spot (`tools.hover` unchanged); during a
  wheel zoom, one call per frame as before.
- `node trainworld/checks/gates.mjs --change fix`
- No unit test: the claim is checked by the game run, and the code is a single comparison.

## Measuring before and after (orchestrator; a Sonnet bench builder)
- **Prerequisite, the orchestrator's call:** builders may not run fps_bench today. `worker_allowlist.py` has
  `fps_bench.mjs` in `REFUSED_SCRIPTS` and not in `bench_forms`, and test_worker_allowlist.py lists
  `bench_hold ... -Run "node trainworld/tools/fps_bench.mjs"` as refused. fps_bench writes nothing but stdout (no ledger,
  baseline or save), so adding a `node trainworld/tools/fps_bench.mjs <dist> ...` form to `bench_forms` and moving that
  test line to the allowed list is the lasting fix (the T-6250 plan's follow-up, never filed). Otherwise the brief
  sanctions a scratch copy as T-6250 did.
- **Save:** copy `C:/Users/anita/Downloads/trainsworld-north-america-day-792.save` to
  `artifacts/trainworld/perfbench/saves/` (orchestrator, before launch).
- **Dists,** as notes/b6751.md: the bench builder's tree at master builds `<b>-master` (`perf_bench.mjs build . --label
  <b>-master`), applies the landing's diff, builds `<b>-tree`. Its fps_bench (with the new flags) drives both.
- **Runs,** back to back, master first, in one hold:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/fps_bench.mjs <dist> --save trainsworld-north-america-day-792 --workers 0 --tool station --label <b>-master-station"`,
  then `--tool track`, then the same two on `<b>-tree`. Four runs, about 3 min each.
- **Report:** per run and phase, fps, p95 ms, jank, overlayDrawMs; the cores pinned.
- **Stop rule:** if the tree's `drag_pan` p95 is not below master's in the same hold for either tool, report both runs'
  phases and stop (no retry). The jumpTo phases are expected to match master within noise.

## Goals
No goal is made less true; none is about frame rate. No refusal or rollback added.

## Estimate and builder
- Fix about 15 lines, bench about 60 lines. Similar: the T-6250 guard fix (diagnosed 20 min, the worker 19 min), T-6877
  and T-6854 tooling landings (20-27 lines). **About 50-70 min.**
- Builder: Astra (app code). Budget row: App logic (typecheck + 1 game run); the four fps runs above are the
  orchestrator's.

## Filed task for the orchestrator (new id)
- **Title:** Station ghost and tag rebuilt every frame while the map moves
- **Context:** After T-6892, a drag pan with the station tool no longer works the hover out again, but `placeMarks`
  (toolMarks.ts) still runs each frame from `afterMapFrame` and rebuilds the station ghost's box, rings and tag from
  nothing: `stationGhost` -> `boxParts` filters every piece of track, new SVG paths, `helpLines` renders the kind icon,
  `lastPlacedName` loops every station. Survey suspect 2 (notes/T-6891-survey.md).
- **Goal:** Panning with the station tool picked costs about the same per frame as with no tool, measured with
  `fps_bench --tool station` against master. About 60-90 min, Astra.

VERDICT: simplest

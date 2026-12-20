# T-6479 plan: the ghost from a station's loose end keeps up with the pointer

**Call made mid-build, 12-20 07:45 (orchestrator, to t6479):** Neon's diagnosis is in notes/T-6479.md under "## Before rerun 1" (report r-d9284ade); the plan's model still holds. Two causes: (1) test setup: t6479_station_start's 4 -> 2 target turns right because preview_route shifts the start 7 m, and the test hard-coded a left-turn heading; compute the heading with ghostLocal.ts leaveOf's sign and assert the ghost is non-empty, naming the case, before indexing. (2) production: start_rows in wasm/draw.rs stores rail.own against the unshifted centre line while preview_route's verts are already shifted by route_shift, so every point lands 7 m off; take route_shift into start_rows and the drawn_off_line comparison as the diagnosis describes, or the simpler equivalent you find in the code. Then finish the plan's done list: agent_cargo.py check and test, wasm, typecheck, ghostLocal.test.ts, the NYC sweep, changelog item, gates. The general rule for the full run: fix your own code and test setup and carry on; ask (question.py) before you change any test's expected result, loosen or skip a check, or change a rule. Report with Fate.

**Call made mid-build, 12-20 08:03 (orchestrator, answering t6479's question 1):** NYC is open again on :6184 (play.mjs start nyc --port 6184, ready in 26 s). Run your sweep with play.mjs do/reload --port 6184 as directed. Question: "The :6184 NYC host was ready before wasm but play.mjs reload nyc --port 6184 now says no game open and status says no games open. Rust test and check, WASM, typecheck and ghostLocal.test.ts pass. Can you reopen the hosted NYC game for my required sweep and tell me the port? I will use play.mjs do only as directed."

**Call made mid-build, 12-20 08:10 (orchestrator, to t6479):** Neon code review: FIX, two findings in artifacts/trainworld/review/t6479-code-review.md (return an empty ghost in ghost_tangent when moved_left fails; keep a non-empty route_express off-line, without start_rows). Check each against the code; fix the real ones, rerun the Rust tests of the modules you touched, typecheck, ghostLocal.test.ts and gates (no new game sweep unless the fix changes what the page draws), and report with Fate. Ask (question.py) before changing a test's expected result.

Read-only plan, 12-20, on master 511ab549c. Nothing was run. Paths are under `trainworld/sim/src/track/` unless they
start with `app/` (`trainworld/app/src/`). Her words 12-14: "the track ghost is slightly slow to respond when
extending from a station loose end ... we should def try to get this faster"; after 0.5.0.2: "still pretty laggy".

- **Goals made less true:** none.
- **Differs from her ask:** both her reports are from 12-14, before T-6576 (12-15) made new track start on the drawn
  rail. Since then a **single** from a spread end is laid on the page already (spread_tests.rs
  `t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown` asserts `preview_off_line` false). What is
  left, read from the code: two or more tracks from an end a station has pushed apart. Step 1 confirms it before any
  code. T-6476-design.md (named in Other) is about which track is clicked, not speed; nothing in it applies here.

## Why it still waits
- The page lays the ghost itself for every pointer move (trackDraw.ts `laidFromStart`, stroke.rs `ghost_tangent`)
  unless the newest answer says `offLine` (trackDraw.ts:363 sets `tk.localOff`); then `drawGhost` shows the worker's
  answer as it came, one round trip behind. While trips are calculating the page also rests 50-250 ms between
  previews (clockClient.ts:133-136, `previewRestUntil`), which a laid ghost hides and a waiting one doesn't.
- `drawn_off_line` (wasm/draw.rs:782) is true when any track's drawn offset at either end of the route's pieces is off
  its own offset by more than 1 mm. Since T-6576 a multi-track piece from a spread end keeps its own pitch and stores
  a start ramp (ends.rs `end_eases`, a `TrackEase` from the jump onto each drawn rail). So its start end is always "off".
- `ghost_tangent` draws own offsets only (`laid_tracks` at the tool's pitch, or one centre line for a plain double),
  so the page can't draw that ramp today.

## Simplest model and invariant
- **Invariant: the ghost from a start on track is laid on the page wherever the worker's route is the tangent route
  plus each track's own offset and its stored start ramp. The answer carries those per track; the page evaluates
  the ramp with the sim's own `ease_value` inside `ghost_tangent`. `offLine` keeps its T-6417 meaning, narrowed to
  what that doesn't explain.**
- The start ramp depends only on the start (the clicked rails, the tool's settings) while the piece is longer than
  the ramp, so the newest answer's ramp holds for every pointer spot until the next answer replaces it. Where the
  ramp reaches the far end (`ramp_lens` clamps it to the piece's length), it depends on the pointer: that case stays
  `offLine`.
- **Why nothing simpler works:**
  - Recomputing the ramp on the page: `end_eases` takes the jump, platform cover, room and a radius floor
    (ends.rs:450-505); a second copy would drift. Carrying the stored record has one source.
  - Showing the laid ghost even when off line: brings back T-6417's flicker (start jumps between frames).
  - Only lifting the preview rest while the ghost waits (`ghostWaits`, never passed today): still one round trip
    behind on every frame. Cheaper, about 15 min, but the goal (as from open track) stays untrue.
- **Track rule rows:** none added or removed. R5 (a new track and its ghost start exactly at the clicked end): its test
  column gains the new test.

## Step 1, before any code (stop rule)
- In `t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown`, add the case tracks = 2 from the same
  spread end, and one from the fixture below with 2 and 4 tracks. On master assert `preview_off_line()` is **true**.
- If it is false for every multi-track case, stop and report: the lag is then the preview rest and queue, and the
  cheaper `ghostWaits` change above is the fix to plan.

## Places that change
- **wasm/draw.rs**
  - `preview_route`'s draw closure also returns the route's start rows: for each track of the first route piece, in
    slot order, its own offset and its start ramp (amplitude, start position, length, shape) from that piece's
    `TrackEase` records at the route's start end. Stored on `TrackApi` beside `preview_off_line`, cleared at the top
    beside it. Empty when nothing is eased there.
  - `drawn_off_line`: the route's start end is exempt when every track's drawn offset there equals its own plus its
    start ramp, each ramp ends before the piece's far end, and the piece is drawn per track (the `apart` rule below);
    every other end checked as now. A plain double whose eased ends stay within one pitch is drawn by
    `preview_route_pieces` as one mid-line stroke with varying lanes (draw.rs:839-891), which `ghost_tangent` doesn't
    lay, so it stays `offLine`.
  - `preview_route_pieces`: its per-track rule (`n > 2`, or a spread, or `wide_double`, draw.rs:839-845) moves into one
    helper that `ghost_tangent` calls too, so both choose per-track drawing and `member` the same way (check fix 1).
- **wasm.rs** `TrackApi`: the new field, empty in `new`. **wasm/snapshot.rs**: its getter beside `preview_off_line`,
  doc saying the page lays the ghost with it.
- **wasm/stroke.rs** `ghost_tangent`: one more argument, the start rows. Non-empty:
  - per-track drawing when the shared helper says so, each slot's offset its own plus `ease_value` at that chainage;
  - chainages as `Rail::chainages` takes them (drawn.rs:97-111): `render_chainages` plus every `OFFSET_STEP_M` (5 m)
    grid point where the offset moves, with `base_speeds` over those chainages. The grid rule moves into one helper
    both call (check fix 2: `render_chainages` alone steps 100 m on straights, a chord across the ramp);
  - its output says whether it drew per track (`member`), read by `lay`.
  Empty: as now. Doc at :871 updated.
- **lateral.rs** `ease_value`: unchanged; `ghost_tangent` calls it, so page and worker share one ramp shape.
- **app/workers/protocolState.ts** preview message: an optional start-rows array beside `offLine` (:834).
- **app/workers/clock.worker.ts** preview send (:886, :910): the getter, for `msg.kind === "preview"` only, sent like
  `offLine` (transferred buffer).
- **app/workers/clockClient.ts** "preview" case (:1371): copy it.
- **app/map/ghostLocal.ts**: `Leave` gains the start rows; `leaveOf` copies them from the answer; `ghostTangent`'s
  cache key includes them; `lay` passes them to `ghost_tangent` and takes `member` (and lanes 0 per track) from its
  output instead of its own formula (:170-171), which ignores the rows (check fix 1). `facing` drops the rows on its
  reversed branch (:92): they were laid for the other way out, and the next answer for this way brings its own (check
  fix 3; loose ends never reverse, `twoWay` false, so the station case is unaffected). Header (:2-6) names the station
  start as laid now.
- **app/map/trackDraw.ts** `requestPreview` (:351-366): `tk.leave` takes the rows through `leaveOf`, so the next laid
  ghosts use them. Nothing else changes; `offLine` still sets `localOff`.
- **docs/ui-building.md** "Following the pointer" (:429-432): a start moved by a station's spread is laid on the page;
  the answer as drawn stays only where its start ramp reaches the far end, or another push or ramp lies on the route.

## Readers, from a search
- `preview_off_line` / `drawn_off_line` (owner wasm/draw.rs:782, field wasm.rs:203): draw.rs:205, :260, :282;
  snapshot.rs:272; spread_tests.rs:843; clock.worker.ts:886.
- `offLine` (owner protocolState.ts:834): clockClient.ts:1371; trackDraw.ts:363.
- `ghost_tangent` (owner wasm/stroke.rs:877): ghostLocal.ts:133; spread_tests.rs:834; re-export wasm.rs:538; generated
  `app/wasm/track/sim.d.ts:3617`. (Check fix 4: no stroke_tests.rs calls it on master; the two tests T-6417's plan
  named don't exist.)
- `preview_route_pieces`'s per-track rule (owner wasm/draw.rs:839-845): only there; the new helper's second caller is
  `ghost_tangent`. `Rail::chainages`' grid (owner drawn.rs:97): its readers stay; `ghost_tangent` is the new caller.
- `member` / `lanes` of a laid ghost (owner ghostLocal.ts:170-172): read by `laidStrokes` :177-178.
- `facing` (owner ghostLocal.ts:88): trackDraw.ts:398; ghostLocal.test.ts.
- `Leave` (owner ghostLocal.ts:60): tools.ts:116, :123; trackDraw.ts:356, :385, :396; ghostLocal.test.ts (13 calls;
  rows optional, so they compile unchanged).
- `tk.leave` (owner tools.ts:123): written trackDraw.ts:356, read :396.

## Deletes
- ghostLocal.ts header words "a route the network changes" as a case the page can't lay, for station starts.
- ui-building.md's "a start moved by a station's spread" from the list of routes the page keeps as drawn.
- ghostLocal.ts's own `member` formula (:170), a second copy of the sim's rule; `lay` reads it from `ghost_tangent`.

## What the player will see
- Drawing double or wider track from a loose end a station has pushed apart, the ghost follows the pointer every
  frame as it does on open ground, also while trips are calculating. Its price and checks still come with the worker's
  answer, a moment later, as everywhere else.
- No new player text. Changelog: one raw item, area track, `--fix`, `--note "fixes T-6479 her 12-14 report"`:
  "The track ghost keeps up with the pointer when extending from a station's loose end."

## Not asked for
- Before a start's first answer the stand-in still leaves from the node's centre and jumps onto the spread rail when
  the answer lands (T-6417 left it). Fix it too? Out of this build.
- Street and real-route ghosts are also rested up to 250 ms between answers while trips calculate: clockClient.ts's
  comment says they keep only the idle spacing, but no caller passes `ghostWaits`. Fix that? Out of this build.

## Edit time and derived state
- Speed task, page only. The worker's preview work grows by one read of the first piece's ease records (a handful
  per track); `ghost_tangent` draws per track as its spaced path already does. No edit-path change, so no edit_bench.
- **How the gain is measured:** one play.mjs run in the builder's tree on a `?new=1` game laid by the player's path
  (a 4-track line about 1 km, an island station placed at its east end with the station tool, as the fixture below).
  Start a double at the east loose end, sweep the pointer 30 steps eastward, and per step read whether the drawn ghost
  is the page's laid one (`tk.localOff === null` and `tk.bent` set). Do the same from an open-ground start in the same
  run. Master's figure is known from step 1 and the code: 0 laid of 30 from the station end.
  **Stop rule:** the station start must be laid on at least as many steps as the open-ground start in that run; fewer,
  stop and report the steps that weren't.
- Derived state: the page holds the newest answer's start rows on `tk.leave`, keyed by start and tool settings as
  `tk.leave` already is, and every answer for that start replaces them. Storing nothing was the T-6417 wait.

## Production files
- trainworld/sim/src/track/wasm/draw.rs#preview_route#drawn_off_line#preview_route_pieces
- trainworld/sim/src/track/drawn.rs#chainages (grid rule shared with ghost_tangent)
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/sim/src/track/wasm/snapshot.rs#preview_off_line
- trainworld/sim/src/track/wasm/stroke.rs#ghost_tangent
- trainworld/sim/src/track/wasm/spread_tests.rs#t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown
  (also the only Rust caller of `ghost_tangent`, updated for the new argument)
- trainworld/app/src/workers/protocolState.ts (preview message type)
- trainworld/app/src/workers/clock.worker.ts#handlePreviewTrack
- trainworld/app/src/workers/clockClient.ts#receiveMessage
- trainworld/app/src/map/ghostLocal.ts#leaveOf#facing#ghostTangent#lay
- trainworld/app/src/map/trackDraw.ts#requestPreview
- trainworld/docs/ui-building.md, trainworld/docs/track-rules.md (R5 test column)
- Not touched: app/src/i18n (en.json). Touched: app/src/workers/protocolState.ts.

## Done command, test, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: routes and capacity don't move).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`.
- `npx vite-node src/map/ghostLocal.test.ts` from trainworld/app if Astra's allowlist has it; else the typecheck.
- The play.mjs sweep above. `node trainworld/checks/gates.mjs --change fix`.
- **Test** (spread_tests.rs, extending the T-6417 test, fails on master first via step 1):
  - Fixture: `straight(4, 1000, &[(930.0, "East")])` (docs/test-scenes.md; islands across four tracks), built with
    `api_rich`. First assert the east loose end's drawn rails are off their own offsets (the spread reaches it); if
    not, move the station east until it does, keeping the platform short of the end. Plus the T-6417 test's own
    double-with-island case.
  - For 2 and 4 tracks drawn straight east 600 m and at 30 degrees left: pass the answer's start rows to
    `ghost_tangent` from the answer's first vertex and heading (as `leaveOf` does). Assert the same point count per
    track, every drawn point within 1 mm of the answer's (the straight case catches 100 m chords across the ramp), the
    same per-track flag as the answer's `member`, and `preview_off_line()` false.
  - Then the rows of the 600 m answer laid to a 400 m target: within 1 mm of that target's own answer (the rows hold
    as the pointer moves).
  - A target close enough that the ramp reaches the far end: `preview_off_line()` true.
  - The single case (existing) stays: rows empty, off line false.
  - ghostLocal.test.ts (if vite-node is allowed): `facing` reversing a start drops its rows; a laid ghost with rows
    takes `member` from `ghost_tangent`.

## Neon check (notes/T-6479-check.md), fix by fix
All four hold against master and are folded above; none rejected.
1. `member`/lanes: right. ghostLocal.ts:170 ignores rows, and draw.rs:839-845 draws an apart double per track as
   members. Fixed by one shared per-track rule and `member` read from `ghost_tangent`; a not-apart eased double stays
   `offLine` (draw.rs draws it as a mid line, which the page doesn't lay).
2. Sampling: right. geom.rs:800 steps 100 m on straights; drawn.rs:97-111 adds the 5 m grid where the offset moves.
   One grid helper for both.
3. `facing`: right in principle; loose ends never reverse (`twoWay` false, trackDraw.ts:403-407), but a mid-track
   start with a ramp would. Rows dropped on the reversed branch.
4. Stale readers: right. Only spread_tests.rs:834 calls `ghost_tangent` in Rust; stroke_tests.rs removed from the
   readers and files.
- Budget: "Trip figures, sim" without `--full` plus App logic's one game run (the sweep). No benchmarks.

## Builder and estimate
- Astra (sim and app). T-6417, the same shape (a flag through the same five files plus a Rust test), took 30 min for
  Astra. This adds a row array, the ramp in `ghost_tangent`, two shared helpers (per-track rule, offset grid) and the
  sweep: about 90 lines of code, 80 of test: **60-80 min**, one WASM build.
- Overlap: t6492 (Astra, building) holds protocolState.ts; launch after it lands. Check the taking marks for
  draw.rs, stroke.rs and trackDraw.ts at launch.

VERDICT: simplest
edit time ok (page only; one record read per preview in the worker)
derived state: the newest answer's start rows on tk.leave, replaced by every answer
visible: double or wider ghosts from a spread station end follow the pointer every frame
gaps: the stand-in before the first answer still starts at the node centre; street and real-route ghosts still rest while trips calculate; a double whose start ramp keeps it within one pitch (drawn as a mid line) still waits for the answer

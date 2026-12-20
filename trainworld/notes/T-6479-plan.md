# T-6479 plan: the ghost from a station's loose end keeps up with the pointer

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
    start ramp and each ramp ends before the piece's far end; every other end checked as now.
- **wasm.rs** `TrackApi`: the new field, empty in `new`. **wasm/snapshot.rs**: its getter beside `preview_off_line`,
  doc saying the page lays the ghost with it.
- **wasm/stroke.rs** `ghost_tangent`: one more argument, the start rows. Non-empty: per-track drawing (as the spaced
  path already does) with each slot's offset its own plus `ease_value` at that chainage. Empty: as now. Doc at :871
  updated.
- **lateral.rs** `ease_value`: unchanged; `ghost_tangent` calls it, so page and worker share one ramp shape.
- **app/workers/protocolState.ts** preview message: an optional start-rows array beside `offLine` (:834).
- **app/workers/clock.worker.ts** preview send (:886, :910): the getter, for `msg.kind === "preview"` only, sent like
  `offLine` (transferred buffer).
- **app/workers/clockClient.ts** "preview" case (:1371): copy it.
- **app/map/ghostLocal.ts**: `Leave` gains the start rows; `leaveOf` copies them from the answer; `ghostTangent`'s
  cache key includes them; `lay` passes them to `ghost_tangent`. Header (:2-6) names the station start as laid now.
- **app/map/trackDraw.ts** `requestPreview` (:351-366): `tk.leave` takes the rows through `leaveOf`, so the next laid
  ghosts use them. Nothing else changes; `offLine` still sets `localOff`.
- **docs/ui-building.md** "Following the pointer" (:429-432): a start moved by a station's spread is laid on the page;
  the answer as drawn stays only where its start ramp reaches the far end, or another push or ramp lies on the route.

## Readers, from a search
- `preview_off_line` / `drawn_off_line` (owner wasm/draw.rs:782, field wasm.rs:203): draw.rs:205, :260, :282;
  snapshot.rs:272; spread_tests.rs:843; clock.worker.ts:886.
- `offLine` (owner protocolState.ts:834): clockClient.ts:1371; trackDraw.ts:363.
- `ghost_tangent` (owner wasm/stroke.rs:877): ghostLocal.ts:133; spread_tests.rs:834; stroke_tests.rs (the two tests
  T-6417 named: `the_ghost_tangent_is_the_previewed_route`, `t5858_the_ghost_tangent_lays_each_track_as_the_preview`,
  which pass an empty row list); generated `app/wasm/track/sim.d.ts:3617`.
- `Leave` (owner ghostLocal.ts:60): tools.ts:116, :123; trackDraw.ts:356, :385, :396; ghostLocal.test.ts (13 calls;
  rows optional, so they compile unchanged).
- `tk.leave` (owner tools.ts:123): written trackDraw.ts:356, read :396.

## Deletes
- ghostLocal.ts header words "a route the network changes" as a case the page can't lay, for station starts.
- ui-building.md's "a start moved by a station's spread" from the list of routes the page keeps as drawn.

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
- trainworld/sim/src/track/wasm/draw.rs#preview_route#drawn_off_line
- trainworld/sim/src/track/wasm.rs#TrackApi#new
- trainworld/sim/src/track/wasm/snapshot.rs#preview_off_line
- trainworld/sim/src/track/wasm/stroke.rs#ghost_tangent
- trainworld/sim/src/track/wasm/spread_tests.rs#t6417_a_laid_ghost_from_a_spread_end_is_the_preview_or_is_not_shown
- trainworld/sim/src/track/wasm/stroke_tests.rs (the two ghost_tangent calls)
- trainworld/app/src/workers/protocolState.ts (preview message type)
- trainworld/app/src/workers/clock.worker.ts#handlePreviewTrack
- trainworld/app/src/workers/clockClient.ts#receiveMessage
- trainworld/app/src/map/ghostLocal.ts#leaveOf#ghostTangent#lay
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
    `ghost_tangent` from the answer's first vertex and heading (as `leaveOf` does). Assert every drawn point of each
    track within 1 mm of the answer's, and `preview_off_line()` false.
  - Then the rows of the 600 m answer laid to a 400 m target: within 1 mm of that target's own answer (the rows hold
    as the pointer moves).
  - A target close enough that the ramp reaches the far end: `preview_off_line()` true.
  - The single case (existing) stays: rows empty, off line false.
- Budget: "Trip figures, sim" without `--full` plus App logic's one game run (the sweep). No benchmarks.

## Builder and estimate
- Astra (sim and app). T-6417, the same shape (a flag through the same five files plus a Rust test), took 30 min for
  Astra. This adds a row array, the ramp in `ghost_tangent` and the sweep: about 60 lines of code, 70 of test:
  **50-70 min**, one WASM build.
- Overlap: t6492 (Astra, building) holds protocolState.ts; launch after it lands. Check the taking marks for
  draw.rs, stroke.rs and trackDraw.ts at launch.

VERDICT: simplest
edit time ok (page only; one record read per preview in the worker)
derived state: the newest answer's start rows on tk.leave, replaced by every answer
visible: double or wider ghosts from a spread station end follow the pointer every frame
gaps: the stand-in before the first answer still starts at the node centre; street and real-route ghosts still rest while trips calculate

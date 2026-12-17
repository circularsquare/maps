# T-6761 plan: the first map shows track and stations before the line ribbons

**Call made mid-build, 12-16 20:03 (orchestrator, to t6761):** Neon review PASS (trainworld/notes/T-6761-review.md). Finish your plan's remaining checks: Tokyo, Montana, the browser check and the remaining tests your budget row names; record the preview rule's DECISIONS line text in your report for me to add. On a failing test, fix your own code and carry on; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule. Then report with Fate: done.

**Call made mid-build, 12-16 20:06 (orchestrator, answering t6761's question 1):** Yes: keep the approved gate (elapsed >= BUSY_MS from stateSteps start), no size cutoff. Change the Montana check to assert the gate itself: a preview posts exactly when elapsed reached BUSY_MS, and the final state hashes match either way. Note the 374/537 ms on a loaded machine in your report. Carry on. Question: "Montana expected no preview but posted at 374 ms and 537 ms isolated, with matching state hashes. The approved gate is elapsed >= BUSY_MS (150 ms) from stateSteps start, so this small save can qualify on a slow machine. May I change the Montana expectation to check the actual elapsed gate, retaining all other checks, or do you want a different runtime rule? I recommend keeping the approved gate and verifying the elapsed condition, without a second size cutoff."

**Call made mid-build, 12-16 20:20 (orchestrator, to t6761):** Landing refused by the close check (artifacts/trainworld/review/close-check-T-6761-2026-12-16.md): your pick.ts world guard (and the later picking-stacking.mjs edit) breaks app test crossoverPick.test.ts. Read the close check, fix your code so that test passes unchanged (the guard should not change picking once a full state is in), run npm run test:ts for crossoverPick and picking tests plus typecheck, and report with Fate: done. On a failing test, fix your own code; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule. The NYC perf_bench compare is mine to run; don't run it.

Written 12-16 against master 55adb14a6, read only. Paths under `trainworld/app/src/` unless they start with `trainworld/`.
Her words (12-16, a-2026-12-16-37): "can draw track first, doesn't matter that much to me". Timings below are Node laps on the
re-saved NYC save (notes/T-6269.md part B, L1-L6); nothing here was run.

## Simplest model and invariant
- **Invariant:** a load's states and networks are exactly today's. Before its first state, the clock worker may post the
  track and stations it has already worked out as one extra network with no lines, `trackAhead`. The page draws it only
  while it has no game yet. The first state's network then replaces it whole. Nothing the extra post sends is read back by
  the build, and nothing on the page keys on it.
- **Why it works:** at a load nothing yields (`rowsCanGo()` is false until a network is posted, clockMain.ts:903, :929), so
  the build runs to its end in one task. Stations need only the lines' counts, which take milliseconds (networkLines.ts:937-938).
  Moving the stations piece before the lines piece puts track and stations ahead of the bands (1.6 s) and slots (1.7-2.1 s),
  plus strokes, samples, speeds and marks.
- **Why not simpler:** post the stations where they are now (after lines) and nothing moves. Drawing lines without slots
  first is what she objected to before ("lines jump apart", T-6269-overlap-design.md "Simpler things").
- **Why not a state:** sending the preview as an early *state* (world, panels, names early) means changing six page readers
  keyed on the first state: demand's hold (`onFirstState`, clockClient.ts:938), the busy tag's kind and learned rate
  (:947-951, :989), trips-off loads (:1032), the posted lists' `touched` (clockPost.ts:514-516), and the bench's mark. A
  message the page hands straight to the renderer touches none of them. Names and clicks early are under "Not asked for".
- **No extra work on small cities:** the worker builds and posts the preview only when the load's state build has
  already taken at least `BUSY_MS` (game/busy.ts:9, 150 ms, the game's existing line for a wait the page shows as busy) by
  the time stations are ready. A small city's whole first build is under that, so it posts nothing new. A
  hook asked before anything is assembled keeps the cost at one `performance.now()`.

## Changes
1. **map/network.ts `networkSteps`, `networkStepsFrom`:**
   - **Order:** splits, edges, stations, lines, speeds, rest. Lines and stations currently run in the opposite order
     (:282, :292).
   - Work out `countsWas`/`counted` once before stations, with `countsOf(cache.counts, s.lines)` and `cache.counts?.counts`.
     Pass them to `buildStations` and `buildLines`.
   - **`buildStationsRest` stays in the last piece.** Its car parks, buildings and passages are kept against their own last
     inputs (the comment at :226-228). Moving it before a yield would let a dropped edit build leave them ahead of
     `kept0`.
   - `networkSteps` gains an optional `ahead` hook (`wants(): boolean`, `post(n: NetworkBuffers)`). Right after stations,
     if the hook is given and `wants()`, it is posted `trackAheadOf(...)`. `networkFromState` passes no hook.
   - **New `trackAheadOf`:** a NetworkBuffers with:
     - track as `strokePieces` of `trackOrder`'s `edgesSeen` pieces, without trains (`buildSpeeds` hasn't run);
     - an empty lines set, with `lineIds` [] and `lineColours` of 4 bytes;
     - every station field `buildStations` gives (`sb`, as at :380-405), `turnbacks`, `edgePts`, `edgeDraw`, `conflicts`,
       `singles`, `platforms`, `keep`, and `anchor`;
     - empty trains' tables (`phases`, `meta`, `samples` and `lineTable` of length 0; the renderer already takes empty
       ones, rendererTrains.ts:134-135);
     - no marks, junctions, lots, buildings or links;
     - `serial: ++cache.serial`, so it can never be a patch base.

     Copy the shape of `logoNetwork.ts:320`, the other NetworkBuffers built by hand with an empty set.
2. **map/networkLines.ts `buildLines`:** takes `countsWas`/`counted` from its caller in place of :937-938, and still
   returns them in `LinesBuildResult` for network.ts:319-322.
3. **map/networkStations.ts `buildStations`:** its `lb` parameter narrows to `{ countsWas, counted }`.
   `buildStationsRest` keeps `lb` (it reads `changed`, :770).
4. **workers/clockMain.ts `stateSteps`, `NET_PIECES`, new `postTrackAhead`:**
   - Pass the hook only when `!posted.net` (a load's first network).
   - `wants()` is `performance.now() - started >= BUSY_MS`.
   - `post` runs `netForPost(n)` and sends `{ kind: "trackAhead", net, anchor: anchorSpec() }`.
   - It transfers only the buffers `netForPost` made fresh: the stroke sets and the packed `edgePts` and `edgeDraw`. Station
     arrays are `sb`'s own and the final network posts them too, so they are cloned. Today's transfer list at :1003-1012
     would detach them.
   - It sets `cs.timing.ahead` to the post's ms.
   - `NET_PIECES` reorders to: counts and splits, track, stations, lines, speeds, rest and post.
5. **workers/protocolState.ts `FromClock`:** add `{ kind: "trackAhead"; net: NetworkBuffers; anchor: ... }` beside
   `netAhead` (:894).
6. **workers/clockClient.ts `receiveMessage`, `takeStateNow`, new `onTrackAhead`:**
   - Case `"trackAhead"`: drop it when `world.peek()` is set (a load into a running page: its world is another game's).
     Otherwise switch the anchor as `takeStateNow` does (:998-1001 before, :1033-1036 after), then call the sink.
   - Fold that anchor code into one private method both use.
   - Add `"trackAhead"` to the `markAlive` kinds (:1069).
7. **main.ts:** `onTrackAhead((n) => { renderer.setNetwork(n); map.triggerRepaint(); overlay.invalidate(); })`, beside
   `onStationsAhead` (:1000), with a `noteLoad("track in the page")` for diagnostics.
   - No `clickNetIn`, `pendingNetIn`, `carryGrids` or `followTrack`: tools stay inert until the world comes.
8. **trainworld/tools/perf_bench.mjs `PROBE`, `summarise`, `line`:**
   - New mark `track`: the first poll where `tw.renderer.net` is set and differs from the one seen at the probe's start,
     or where `drawn` is set.
   - `wall.trackShown = s(rec.marks?.track)`, and print `track Xs` before `map`.
   - `drawn` (firstMap) keeps its meaning (the world's lines in), so the ledger stays comparable. On a build without the
     preview, track equals map, because the world and the network land in the same task.
9. **Docs:**
   - trainworld/docs/architecture.md:141 gets one sentence on the track-ahead post and its two gates.
   - notes/T-4025.md gets one line defining `trackShown`.
   - DECISIONS.md (Loading) records the BUSY_MS gate and what the preview leaves out.

## Readers of what moves or is shared (grep, master)
- **The lines' counts** (owner: `networkStepsFrom`, worked out once):
  - networkStations.ts:298-300, :308, :318, :360, :412, :421;
  - network.ts:319, :321, :322 (through `lb.counted`);
  - networkLines.ts:937-938 (moved out).
- **Piece order:**
  - `NET_PIECES` clockMain.ts:919, read at :986;
  - lap keys at clockMain.ts:999 (names unchanged).
  - Only network.ts calls the build functions (:282, :287, :292, :297, :298).
- **`posted.net` set by a post that is no state** (owner: clockPost.ts `netForPost`):
  - clockPost.ts:245, :319, :360;
  - clockMain.ts:903 `rowsCanGo`. Its only load-time read, :929, comes before the hook.
  - The first state's network is whole either way: `cache.last` is null at a fresh worker. In a running page, its base is
    the old game's serial, never the preview's. Then clockPost.ts:268 deletes `patch`.
- **Serial against `patch.base`** (none can match the preview's): renderer.ts:685, :802; trainGuard.ts:261;
  networkEval.ts:42, :96; pick.ts:81; stationCull.ts:88; rendererSelect.ts:352; transferBubbles.ts:113;
  demandLayers.ts:235, :363; snapIndex.ts:263.
- **`DrawMap.commit`** (clockPost.ts:359) now runs twice on one `edgeDraw`. Check that a second call with nothing pending
  changes nothing.
- **A renderer network with no world:**
  - rendererDraw.ts:1231, :1233 (null-safe);
  - main.ts:309 (fails closed);
  - StartLogo.tsx:35 already draws a network with no game.

## Deletes
- networkLines.ts:937-938: the counts inside `buildLines` (worked out by its caller).
- Nothing else. No switch or probe stays.

## What the player will see
On a big save (NYC, Tokyo), the track and the station boxes appear about 2-3 s before the line ribbons. Until the ribbons
come there are no trains, station names, junction marks, car parks, station buildings or bridges between linked stations,
and clicks and hovers do nothing. All of these arrive with the lines, as one map, the same as today's. The loading card is
unchanged. A small city loads as today. No new player text.
- Changelog, one raw item: "Big saves show their track and stations a few seconds before the lines" (area loading).

## Not asked for
- Should station names, panels and clicks also come before the lines? That needs the game state to arrive early as well:
  the six page readers named above, about one more landing.

## Edit time
- No whole-world scan is added, no cache is skipped, and there's no new work per edit or preview.
- Edits run the same pieces in a new order. The hook is given only to a load's first network.

## Derived state
- None new. The preview is assembled from the build's own values and never read back.
- The worker's `posted` bookkeeping after it is overwritten by the first state's whole post.
- The page's preview network is replaced whole.

## Production files
- trainworld/app/src/map/network.ts#networkSteps#networkStepsFrom#trackAheadOf
- trainworld/app/src/map/networkLines.ts#buildLines#LinesBuildResult
- trainworld/app/src/map/networkStations.ts#buildStations
- trainworld/app/src/workers/clockMain.ts#stateSteps#NET_PIECES#postTrackAhead
- trainworld/app/src/workers/protocolState.ts#FromClock
- trainworld/app/src/workers/clockClient.ts#receiveMessage#takeStateNow#onTrackAhead
- trainworld/app/src/main.ts#onTrackAhead
- trainworld/tools/perf_bench.mjs#PROBE#summarise#line
- trainworld/docs/architecture.md, trainworld/notes/T-4025.md, trainworld/DECISIONS.md

Tests: no new standing test.
- `?patch=check` already compares the load's final network with a build from scratch (clockMain.ts:995, clockPost.ts
  `checkNet`). So a preview that changed the final shows up as a T-1029 console error.
- The one-off proof below lives in the scratchpad.

## Done command, checks, stop rule, budget
- `npm run check --prefix trainworld/app`
- **The one-off proof.** Copy artifacts/trainworld/scratch/t6756/laps.mjs (the fixture) into the scratchpad, pointed at
  this tree and at master's main tree. It must print:
  - the ms to `trackAhead` and to `state`;
  - the preview's line stroke count (0);
  - its station count against the state's.

  Run it on bench6269c/resaved-nyc.save and resaved-tokyo.save, plus a small one,
  perfbench/saves/t921-montana-4lines-converted.save. **Stop rule** (same session, master vs tree):
  - the state's typed-array SHA-256 equals master's on NYC and Tokyo;
  - NYC and Tokyo post a `trackAhead` before the state;
  - Montana posts none.

  If a digest differs, stop and report which arrays.
- One game run (own Vite, `?patch=check`) on resaved-nyc.save:
  - a screenshot while `tw.renderer.net` is set and `tw.world.value` is null (track and stations, no lines), and one
    after;
  - hover a track and a station in the gap: no console error, no T-1029 or T-4153 check line.
- `node trainworld/checks/gates.mjs --change feature`
- **Budget row: "Loading, memory".** Typecheck, the one game run, then one `perf_bench` NYC compare (master vs tree), run
  by the orchestrator's bench builder with **this tree's** perf_bench.mjs, so both builds get the `track` mark.
  - **How the result is measured:** a new "track shown" figure (`wall.trackShown`, printed `track Xs`) beside perf_bench's
    first-map figure. First map (`map`, `marks.drawn`) waits for the world's lines, which this change does not move. So
    the bench has no point for the preview today.
  - **Judged:** bytes and memory first (`tabPeak`, settled), within the compare's own noise. Then tree `track` against
    master `map` (the gain) and tree `map` against master `map`: not later beyond the compare's NOISY stamp.

## Estimate and builder
- Similar landings: Loading, memory median 21 min (agent_tokens stats, n=40). The Astra Loading tasks T-6603 and T-6722
  took 21 and 29 min. T-6738 was +76/-26 lines.
- This is about +170/-15 lines in 8 files, plus three harness runs and one game run: **45-60 min**.
- Builder: **Astra** (app and tooling).
- **Overlap:** t6760 edits clockMain.ts `buildStateSteps` and `ROWS_PIECES`. Those are other functions in the same file:
  rebase after it lands.

VERDICT: simplest

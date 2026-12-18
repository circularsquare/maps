# T-6974 plan: a stop click no longer draws its line's trains off the track

Written 12-18 against master c8410c4d7, read only, nothing run. Paths are under `trainworld/app/src/` unless they start
with `trainworld/`. Goal L4: trains are always drawn on the track they run on.

## What happens (the cause)
- Her case (save `trainsworld-leeds-day-2.save`, copy in artifacts/trainworld/scratch/t6904/): Line 3 in stop editing,
  stops Regent St, Edward St, Marcelo Bielsa Way, Edward St. Clicking Regent St's circle sends a stop click
  (`ClockClient.edit(op, "rows")`, clockClient.ts:1530), so the worker's follow-up has `path` set.
- `followSteps` (workers/clockFollowUp.ts:104-107): while the click owes its train work (`owes_trains`), it first posts a
  network without trips (T-6460/T-6462, "the route is ready, keep the current trips"). No trips, so the page does not
  hold it (clockClient.ts:1091) and draws it at once. The trips state follows after the train work: on her small save a
  couple of frames, on big saves up to a second or more.
- In that early network the sim still serves the line's old service for everything trains are drawn with: samples
  (`run_samples` via `drawn_geom`, sim wasm/service.rs:194), drawn rows (`line_polylines_in`, `line_run_rows` via
  `svc_geom`, :927), phases and meta. That part is consistent with the old trips.
- But the page's network build lays the line's run 0 along `l.path`, which is `line_path` (stateRowsParts.ts:661), the
  **new plan**, already without Regent St. Every per-entry lookup is then shifted by the removed entries:
  - networkLines.ts:1174-1181 `rowStrokes` reads the drawn spine by plan index (`sp.fwd[k]`, rows are numbered by the
    service's path, `appEntry`), so strokes, windows and track keys per entry are the wrong entries';
  - :1299 `runSamples` lays the old samples (old count and step) over the new path's lengths, so each sample's stroke,
    lane, band, curve, side and stretch belong to another place;
  - :1300 `rowTails` puts the new path's end tails on the old row's ends; :1006 band tracks, :243 Speed view entries and
    networkMarks.ts:481 the path table (guard, Marey) pair the plan with old rows or phases too.
- The train's centre is still on its samples, but its two ends get band and curve shifts from the wrong strokes (and a
  tail from the wrong end), so the pill turns and sticks out diagonally. Hatched: the stretch per sample is shifted too.
- The return run already does it right: it is read from the service rows (`backPathOf(l.runRows)`, map/runRows.ts:42).
- Confidence: high that the two paths differ in that network; medium that the band/curve shift (not the tail) is what she
  saw. Step 1 confirms before any fix.

## Simplest model and invariant
- **Invariant:** the drawn network lays each line's run 0 along the path of the service its rows and samples come from
  (`runRows`), as run 1 already is. The plan path is for panels and tools and never indexes drawn rows, samples or phases.
- **How:** one place. At the top of `networkStepsFrom` (map/network.ts) the lines are read through `drawnRow(l)`: `l`
  itself when its service path equals `l.path` (every line, nearly always), else `{ ...l, path: ownPathOf(l.runRows) }`.
  `ownPathOf` sits beside `backPathOf` and folds `rr.own` the same way (cached by `rr`). Buses, ferries and lines with no
  rows keep `l.path`. Every reader in the build (strokes, samples, tails, bands, speeds, path table, edge index, counts)
  then sees one path, with no reader changed.
- Why nothing simpler works:
  - **One version stamp on trips and samples (the brief's idea):** the trips were not the mixed part. Trips, samples and
    phases are all the old service; the early network disagrees with itself. A stamp would match and still draw it.
  - **Hold the renderer's train tables until the trips come:** needs a second network pointer read by every train reader
    (guard, cull index, pick, follow, sounds, Marey), slot deltas joined across skipped networks, and still leaves the
    line's strokes and bands misaligned in that network.
  - **Drop the line's trains until the trips come:** they blink out for the whole train work (up to seconds on big
    saves), a visible change; strokes stay wrong.
  - **No early network:** takes back T-6462's map half, which she accepted.
  - **Make `line_path` return the service path while owed:** the stop editor and panels need the new plan at once.
- Track rules: adds 0 rows, removes 0 (drawing internals; no rule a player reasons about).

## Cousins (same fault: a frame mixes two versions)
- **Diagram graph between a state and its trips** (workers/clockMain.ts `stateSteps`, :1011 before :1012): with the
  schematic on, `postDiagram` lands between them and releases the held state (clockClient.ts:1029) a task before its
  trips, so a frame draws the new network with old trips (bays, ends). Fix: post the graph after the trips, as T-648's
  own rule says ("a state's trips follow it before anything else"). One line moved; the graph reads the world either way.
- **Deleting track under a running train / removing a station with the delete tool:** no early network (`path` is
  false), the state comes after the train work with its trips and is held for them. Not affected. If track a train is
  on goes, `svc_geom` gives no rows and no samples, so its line's trains are not drawn until the trips state; never off
  the track.
- **A line edit that reroutes running trains** (panel stop edits, vias, platform picks: `LINE_STOPS` ops, `shareRows`):
  same early network, same fault, fixed by the same change.
- **Not fixed, a gap:** the page holds a state at most 250 ms for its trips (`HOLD_MS`, clockClient.ts:232). If a big
  save's trips take longer in the worker, a frame draws new tables with old trips. Not seen; not sure it is ever hit. A
  timed edit on the Asia save would say; the orchestrator decides whether to file it.

## Steps
1. **Confirm (stop rule):** extend trainworld/checks/t4153-net.mjs (below) and run it on master's code with her Leeds
   save. It must fail on Line 3 (trains drawn elsewhere in the early network). If it passes on master, stop and report:
   the cause is not this, and the next step is a frame probe on the page (`node trainworld/checks/play.mjs`).
2. `ownPathOf` and `drawnRow`; use them in `networkStepsFrom`.
3. In `stateSteps`, `postDiagram()` after `sendTrips`.
4. Run the check again (passes), on Leeds and on NYC's real save.
5. **Stop rule, steady state:** the same check asserts that once nothing is owed, `ownPathOf(runRows)` equals `l.path`
   for every rail line with rows. If any line differs on NYC or Leeds, stop and report the lines: today's drawing already
   pairs plan and service there, and this change would move how they look.

## Readers, from a search (owner of the drawn path: the sim's `svc_geom`, through `line_run_rows`; owner of the plan:
`line_path`, Heavy.path)
- `l.path` inside the network build (all see `drawnRow`'s path after the change): map/network.ts:318 (edge index);
  networkLines.ts:65, :112 (edges of a row), :243-261 (Speed view entries), :1006 (band tracks), :1110, :1174-1211
  (strokes per entry), :1225-1228 (cache key), :1299-1300 (samples, tails), :1365-1440 (per-entry lengths, phases);
  networkMarks.ts:428 (uses), :481 (path table); lineBands.ts:153-780 and bandRuns.ts:37-56 (through `bandIn`).
- Outside the build, unchanged (plan readers): workers/clockMain.ts:670 `terminalEnds` (bays, made only with trips,
  after the train work); the patch check t4153-net.mjs:127; panels and the line tool through `world`.
- `backPathOf`: networkLines.ts:986, :1002, :1132, :1220; networkMarks.ts:482; network.ts:319; t4153-net.mjs:127.
- Held-state release: clockClient.ts:1029 (any message but older trips, cash, loadStep); `postDiagram` callers:
  clockMain.ts:1011, clockFollowUp.ts:122.
- Train readers of the network's path table: trainGuard.ts:268-1259, ui/inspector/mareyShare.ts:27-64 (now consistent).

## Deletes
Nothing.

## What the player will see
Removing a stop from a line while one of its trains stands there (or any stop click on a running line) leaves the train
where it is, on its track, until its new timetable comes in a moment later; then it moves on as before. The line and the
Speed view's colours no longer jump for those frames either. With the schematic open, trains no longer step for a frame
after an edit. No new text. Changelog (map, --fix): "Trains are no longer drawn off the track for a moment after a stop
click on their line".

## Not asked for
Nothing.

## Edit time
- `drawnRow` is cached by row and `ownPathOf` by `runRows` (both kept by identity while a line is unchanged), so a build
  adds one lookup per line and a path compare only for rows that changed. No whole-world scan in a loop, no cache
  skipped. An owed line's row is a new object, so that one line is built again (it was anyway).

## Derived state
None stored. The drawn row is worked out from the line's row on each build; its one source is the service rows.

## Production files
- `trainworld/app/src/map/runRows.ts#ownPathOf#drawnRow`
- `trainworld/app/src/map/network.ts#networkStepsFrom`
- `trainworld/app/src/workers/clockMain.ts#stateSteps`
- `trainworld/checks/t4153-net.mjs#state` (and its header comment), `trainworld/checks/INDEX.md` (its line)

## Test, done command, fixture
- **t4153-net.mjs** gains, per seed, a fixed first step: remove the first stop of a running line with 3+ stops by the op
  the stop tool sends (map/lineTool.ts), at a time a train of that line stands at it (its departure from that stop, read
  off the line's trips). After each network sent while services are owed, every trip of a line whose plan changed is
  drawn (`tripAt`, networkEval.ts:308, the train shader's CPU twin, bands on) at the same place, to 1 mm, as on the
  network before the edit. Plus step 5's steady-state assert. The save argument already takes a file.
- Done: `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`
  (fails on master, passes after), the same with `nyc`, `npm run check --prefix trainworld/app`,
  `node trainworld/checks/gates.mjs --change fix`. One game run on her save (stop editing Line 3, remove Regent St with a
  train standing) and one screenshot in artifacts/trainworld/scratch/t6974/.
- Budget: App logic. No benchmarks.

## Estimate and builder
About 55 min (similar app fixes of 100-250 lines: T-6957, T-6962, T-6904 landed in one run each; the check run on
Leeds/NYC is about 2 min each). Builder: Astra (app; nothing in sim/).

VERDICT: simplest

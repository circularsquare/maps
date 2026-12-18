# T-6974 plan: a stop click no longer draws its line's trains off the track

**Call made mid-build, 12-18 10:38 (orchestrator, to t6974):** Review findings: artifacts/trainworld/claude-reviews/t6974.md (FIX - 4). Both PLAN CHANGEs are accepted as mid-build calls, since they make the drawn train follow its run's own rows, the plan's invariant: (1) an entry's window is always the run rows' own window, under every matching rule, never the drawn spine row's; (2) an unused turn row of the run beats a faded spine row on the same piece and way. Finding 3: the train readers read the run path the line entry was built for (the cached one), not work it out again. Finding 4: add the tests it asks for. Then rerun t4153-net.mjs on Leeds and NYC, typecheck, gates, and report. General rule: fix your own code and carry on; ask before you change a test's expected result, loosen or skip a check, or change a rule.

Written 12-18 against master c8410c4d7, revised the same day against b10ad4237 after the Neon plan check
(notes/T-6974-check.md, FAIL). Read only, nothing run. Paths are under `trainworld/app/src/` unless they start with
`trainworld/`. Goal L4: "Trains are always drawn on the track they run on."

## Plan check fixes
- **Cause corrected.** The forward spine the drawn rows are numbered by (`sp.fwd`) is the plan: `line_spines` builds it
  from `net.line_path` (sim track/wasm/polylines.rs). The old service (`svc_geom`) only fades spine rows and adds turn
  rows for its segments off the spine. The first plan said the rows came from the service; they do not.
- **`drawnRow` dropped.** Swapping `l.path` for the service path at the top of `networkStepsFrom` would leave `l.path`
  out of step with the plan-numbered `sp.fwd` in `rowStrokes` and `bandIn`, and would touch bands and counts.
- **New scope:** only the readers that place a train (samples, tails, the path table, the Speed view) walk the service
  path. The line's own drawing (strokes, bands, counts, plans) keeps `l.path`, so blueprint stretches stay in bands and
  counts whatever `runRows` holds (a line not running has none: protocolState.ts:345).
- **Strokes and windows per run entry** come from one helper used by both runs, which replaces `backOffset` and the
  `onPiece` fallback. Where no spine entry lines up, the window is the service row's own (`rr.own`/`rr.back`).
- **The steady-state stop rule** now covers running rail lines only, checks both runs, and runs first, on master,
  before any fix.
- **Readers table** gains networkMarks.ts:460, terminalBays.ts:287/294, clock.worker.ts:1140/1146 and the `backPathOf`
  callers outside map/.
- **HOLD_MS** weighed below. It stays out of this task; a measure-first follow-up is proposed.
- Estimate 55 -> 80 min.

## What happens (the cause)
- Her case (save `trainsworld-leeds-day-2.save`, copy in artifacts/trainworld/scratch/t6904/): Line 3 in stop editing,
  Regent St clicked. A stop click (`ClockClient.edit(op, "rows")`) sets `path` on the follow-up, so `followSteps`
  (workers/clockFollowUp.ts) first posts a network without trips while the click owes its train work (T-6460/T-6462).
  The page draws it at once (no trips, so not held). The trips state follows after the train work.
- In that network, everything a train is drawn with is the **old service**: samples (`run_samples` via `drawn_geom`),
  `runRows` (`line_run_rows` via `drawn_geom`), phases and meta. The line's `path` (`line_path`, stateRowsParts.ts:661)
  and its forward spine are the **new plan**, without Regent St. The old Regent St stretch is drawn as turn rows.
- The train readers pair the two: `runSamples` (networkLines.ts:1299) lays the old samples over the plan's entries and
  lengths, with strokes and windows per plan entry (`c.firstStroke`, `c.windows`, from `sp.fwd[k]`); `rowTails` (:1300)
  puts the plan's end tails on the old run; the path table (networkMarks.ts:481) and the Speed view (`lineTrainSpeeds`,
  `buildSpeeds`) read old phases by plan offsets. So a sample's stroke, band, curve and stretch belong to another place:
  the two ends of the train get the wrong shifts and the pill sticks out diagonally.
- The return run has the same fault in that network: its path is the old service's (`backPathOf`), its spine is the new
  stored return, so `backOffset` finds no fit and every entry falls back to a whole-piece window.

## Simplest model and invariant
- **Invariant:** the path a drawn train follows is its run's path as the service sends it (`runRows`), for both runs, and
  each entry's stroke and window are found by one helper that matches that path to the drawn rows. The plan path is read
  only by the line's own drawing.
- **One owner:** `runPathOf(l)` in map/runRows.ts: `ownPathOf(l.runRows)` (folded like `backPathOf`, cached by `rr`) for a
  rail line with rows, else `l.path` (a bus or ferry, whose samples follow its drawn route; a line with no rows has no
  samples). Run 1 keeps `backPathOf`.
- **One helper,** `runEntries` in map/networkLines.ts, per entry of a run's path:
  1. the entry of that run's spine lining up with it. The first entry found on the spine sets the cursor (the first
     unfaded spine entry equal to it, else the first equal: `backOffset`'s rule). After that, an entry matches only at
     the cursor, and a miss syncs again by the same rule from the cursor;
  2. else the next unused turn row of that run on that piece and way, in row order (the old stretch in her case);
  3. else the first stroke on that piece (today's `onPiece`), with the service row's window.
  It returns, per entry, the first stroke, key, cuts and window (today's `entryOf` for 1 and 2). In steady state every
  entry takes rule 1 at the cursor, so the output is today's.
- Why nothing simpler works:
  - **Service path for every reader (`drawnRow`):** the spine is plan-numbered; bands and strokes break (the check).
  - **Spines from the service while owed (sim):** moves the same split to bands and strokes; the panels and stop editor
    need the plan at once.
  - **One version stamp on trips and samples:** trips, samples and phases already agree; the network disagrees with
    itself, so a stamp would match and still draw it.
  - **Hold the renderer's train tables until the trips come:** a second network pointer for every train reader (guard,
    cull, pick, follow, sounds, Marey), and strokes stay misaligned.
  - **Hide the line's trains until the trips come:** they blink out for the whole train work (seconds on big saves).
  - **No early network:** takes back T-6462, which she accepted.
- Track rules: adds 0 rows, removes 0 (drawing internals).

## Cousins (a frame mixing two versions)
- **The return run in the early network:** fixed by the same helper (rules 1-3 replace the whole-piece fallback).
- **A line edit that reroutes running trains** (panel stop edits, vias, platform picks): same early network, same fix.
- **The diagram graph between a state and its trips:** `stateSteps` (workers/clockMain.ts) posts the graph between them,
  and the page releases the held state on any message (clockClient.ts:1029), a task before its trips. Fix: post the graph
  after `sendTrips` (T-648's rule). The graph reads the world either way. The other `postDiagram` callers
  (clockFollowUp.ts:122, clock.worker.ts:1140/1146) run outside that window.
- **Deleting track under a running train:** while owed, `svc_geom` drops a stale service, so no rows and no samples: the
  trains are not drawn until the trips state, never off the track. `runPathOf` falls back to the plan with no samples.
- **HOLD_MS (not fixed here, weighed):** the page holds a state with trips at most 250 ms (`HOLD_MS`, clockClient.ts:232).
  The worker posts the trips right after it in the same task (`sendTrips`: trips, bays, boarding hour, fares). If that
  takes more than 250 ms, the page draws new tables with old trips until they land. It is not her bug: her Leeds save is
  small, and the glitch was the early network, which has no trips. The only timings in notes (T-6807-probe.md) put the
  boarding hour at 3-37 ms, and trips and boarding are kept by line (T-4456, T-4240), so they grow with the edit, not the
  save. Either fix is visible: dropping the cap delays the edit showing up on a slow save (goal P1); trips before the
  boarding hour delays the loads. Proposed follow-up, the orchestrator's call: time state post to trips post for a stop
  click and a track edit on the Asia stress save (the trips message's DEV `timing.sent`). Close it if under 250 ms,
  otherwise plan the fix. This task does not make L4 less true.

## Steps
1. **Confirm and measure (stop rules), on master.** Write `ownPathOf` (unused yet). Extend trainworld/checks/t4153-net.mjs
   (Test below) and run it on her Leeds save and on `nyc`.
   - The stop-click assert must fail on Line 3 (trains drawn off their line in the early network). If it passes, stop
     and report: the cause is not this; next is a frame probe on the page (`node trainworld/checks/play.mjs`).
   - The steady-state assert must pass on both saves. If any running line fails, stop and list the lines: the fix would
     change how their trains look today, which she didn't ask for.
2. `runPathOf`; `runEntries`; `rowStrokes` calls it for both runs (run 0 by `runPathOf`, run 1 by `backPathOf`).
3. Readers: `runSamples`, `rowTails` and `alikeSamples` for run 0 take `runPathOf(l)` and the helper's fields; the line
   cache check in `buildLines` compares both run paths by content (replacing `c.backAt`); `buildMarks`' path table run 0
   uses `runPathOf`; `buildSpeeds` and `lineTrainSpeeds` walk `runPathOf(l)` wherever they walk `l.path` (lengths,
   strokes, built, the kept-entry match, the fold onto pieces).
4. `stateSteps`: `postDiagram()` after `sendTrips`.
5. Run the check again on Leeds and NYC: both asserts pass.

## Readers, from a search (owner of a drawn train's path after: `runPathOf` / `backPathOf`, from the sim's `line_run_rows`; owner of the plan: `line_path`, Heavy.path)
- Move to `runPathOf` (run 0 train readers): networkLines.ts:1299 (`runSamples`), :1300 (`rowTails`), :1240
  (`alikeSamples`), :243-261 (`lineTrainSpeeds`), :1362-1440 (`buildSpeeds`, `winOf`, `runLen`, fold at :1440);
  networkMarks.ts:481 (path table) -> trainGuard.ts:268-1259, ui/inspector/mareyShare.ts:27-64, networkEval.ts:308.
- Rebuilt by `runEntries` (per run entry): networkLines.ts:1174-1183 (run 0, was per plan entry), :1185-1195 (run 1,
  `onPiece`), :180-195 (`backOffset`), :983-987 (`backAt`), :1222/:1225 (cache key `c.backAt`).
- Stay on the plan (line drawing): networkLines.ts:65, :112 (edges of a row), :1006-1007 (`bandIn` tracks), :1071-1120
  (`planOf`), :1201-1212 (`pieceStrokes`), :1225 (`c.path`); network.ts:318 (edge index; run pieces are covered by the
  rails rows at :321); networkMarks.ts:428 (one-way chevrons), :460 (`repeatedEdge`); terminalBays.ts:287, :294 (bays,
  via clockMain.ts:670, read only by `sendTrips`, which runs once nothing is owed); map/lineRows.ts:29 `runWindowsOf`
  (schematic cut.ts:105, graph.ts:286: windows only where rows follow the plan); map/clickMap.ts:58 via
  clockPatchLines.ts:90-106 (the tools' click world, never drawn).
- `backPathOf` (unchanged): networkLines.ts:986, :1002, :1132, :1220; networkMarks.ts:482; network.ts:319;
  clockClient.ts:848; clockPatchLines.ts:66, :73; clockSnapshot.ts:74, :117, :552; clockWordStations.ts:21;
  stateRows.ts:429, :438; checks/t4153-net.mjs:127.
- Held state: clockClient.ts:1029 (release on any message but older trips, cash, loadStep), :1091-1093 (hold, HOLD_MS);
  `postDiagram` callers clockMain.ts:1011, clockFollowUp.ts:122, clock.worker.ts:1140, :1146.

## Deletes
- `backOffset`, `backOffsets` and the `backAt` map (networkLines.ts); `LineEntry.backAt`.
- `rowStrokes`' two per-entry loops (plan entries, return entries with `onPiece`): both are `runEntries` now.

## What the player will see
Removing a stop from a line while one of its trains stands there (or any stop click or panel stop edit on a running
line) leaves the train where it is, on its track, until its new timetable comes in a moment later; then it moves on as
before. Trains on the line's way back stay on their track in that moment too, and the Speed view's colours no longer
jump. With the schematic open, trains no longer step for a frame after an edit. No new text. Changelog (map, --fix):
"Trains are no longer drawn off the track for a moment after a stop is removed from their line".

## Not asked for
Nothing.

## Edit time
- `ownPathOf` is cached by `rr` (WeakMap, as `backPathOf`); `runEntries` runs only where `rowStrokes` runs (a line built
  again), O(its entries and rows) with one map per piece. The cache check compares run paths only for a line whose row
  changed. No whole-world scan in a loop, no cache skipped, no whole-save work per edit or preview.

## Derived state
None stored. Run paths and per-entry strokes are worked out from the line's `runRows` and drawn rows on each build.

## Production files
- `trainworld/app/src/map/runRows.ts#ownPathOf#runPathOf`
- `trainworld/app/src/map/networkLines.ts#buildLines#runEntries#backOffset#LineEntry#buildSpeeds#lineTrainSpeeds`
- `trainworld/app/src/map/networkMarks.ts#buildMarks`
- `trainworld/app/src/workers/clockMain.ts#stateSteps`
- `trainworld/checks/t4153-net.mjs#state` (and its header comment), `trainworld/checks/INDEX.md` (its line)

## Test, done command, fixture
- **t4153-net.mjs** gains, per seed, a fixed first step: remove the first stop of a running line with 3+ stops by the op
  the stop tool sends (map/lineTool.ts), at a time one of its trains stands there (read off the line's trips).
  - Stop-click assert: after each network sent while services are owed, both ends of every train of that line, as
    `tripAt` draws them (networkEval.ts:308, bands on), lie within 1 mm of a drawn stroke of its own line on the piece
    its run rows put that end on.
  - Steady-state assert, once nothing is owed: for every running rail line, `ownPathOf(runRows)` equals `l.path`, and a
    return run with its own path lines up with its spine (today's `backOffset` finds an offset).
- Done: `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`
  (fails on master, passes after), the same with `nyc`, `npm run check --prefix trainworld/app`,
  `node trainworld/checks/gates.mjs --change fix`. One game run on her save (Line 3 in stop editing, Regent St removed
  with a train standing), one screenshot in artifacts/trainworld/scratch/t6974/.
- Budget: App logic. No benchmarks.

## Estimate and builder
About 80 min: a helper shared by both runs plus the switch in four readers, about 200 lines added and 60 removed
(T-6957 at 247/135 and T-6962 at 163/71 each landed in one run). The check is about 2 min a save. Builder: Astra
(app only; nothing in sim/).

VERDICT: simplest

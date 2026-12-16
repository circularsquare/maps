# T-6563 plan: the map redraws from the change set (edit speed, landing 8 of 12)

**Call made mid-build, 12-15 21:45 (orchestrator, to t6563):** The bench pair ran (b6563, tree then master, one session, 3 runs each). Her North America save, track piece, medians tree vs master: plans+slots 0.5 vs 11.8 ms, arrays 0.5 vs 0.7, sSamples 4.3 vs 36.2, pSame 3.0 vs 14.8, built 462 vs 525 (master's highest 3254; spread 2773 ms, wider than the laps, so judged on laps: met). Stop click: only one paired sample with a state lap (plans+slots 1487 vs 1530, sSamples 4.4 vs 21.0, pSame 65.5 vs 21.8 on one noisy 5.9 s click); can't tell. NYC track piece built 186 vs 197, all laps lower; one NYC remove-click sample slower (built 696 vs master's highest 476), the other 5 match or beat master. The orchestrator accepts it on the track-piece laps. Add these figures to notes/T-6563.md in place of 'speed unverified', change nothing else, and report with Fate: done.

Read only, 12-15, against master 485ff10b6 (T-6559, T-6561, T-6562 plan and T-6515 landed). App paths are under
`trainworld/app/src/`. Design: notes/edit-independent-of-save-size-2026-12-14.md section 4, row 8. Nothing was run.
**T-6515's app half has landed** (ARCHIVE.md, 2026-12-15, commit 253d00db7): the dependency is met.

## What is already by id, and what is not
Read against the code, most of the row-8 file list already works from the change set: the posted rows (clockPost.ts
`loggedDelta`, T-4291), the page's take (clockClient.ts `takeRows`/`laidRows`, T-4284), the world's edges, stations and
nodes (clockSnapshot.ts `laidEdges`/`laidStations`/`laidNodes`), the network's pieces, stations and per-line strokes
(network.ts `NetCache`, T-4153), the slots (ribbonSlots.ts `redo`, T-6077/T-6273). Nothing to change there.
What still runs over every line or every sample at **each** state, whatever the edit touched:
1. **networkLines.ts `buildLines`**: `planOf` for every line (a new `SlotStroke` per row, then `ribbonSlots` compares
   every line's list by value), and `backOffset` for every line (`backAt`). Only `bandIn` keeps a line's work, by its rule.
2. **clockMain.ts `buildState`**: the train samples' tables (`samples`, `sampleSide`, `sampleBend`, `bends`,
   `lineTable`) are laid out anew from every run, then **transferred** with the state (`render`, and `bufs` in
   `stateSteps`), so they must be laid out again next time; the post compares them byte by byte (`pSame`), and the page
   never reads the state's `render.samples` or `render.lineTable` (only `phases` and `meta`, clockClient.ts:900).
3. **The two lists** (ui/LinesTab.tsx, ui/StationsTab.tsx): every state (`listWorld`, a task after `world`) rebuilds
   the rows from every line and station, and the Lines list asks every running line's crowding again (`linesPeriods`
   keyed on `w.version`), even after a blueprint click that changed no line or station.

Known figures (master, edit_bench `--steps`, stop clicks; artifacts/trainworld/editbench/splits/70fb5122@...json on
boblovespi day 511, 6f329b64+changes@...json on NYC): network buffers 97-234 ms, of which `n.lines.slots` 65-159 (the
lines sharing ribbons with the edited one, which design section 5 keeps) and `n.lines.loop` 17-65; state 17-91;
`pSame` 3-17; the page's take 11-52. Her North America save: `track piece: built` 3,141 and 3,418 ms before T-6559
(edit-ledger runs 8de84b17, c295359c), no step split. So items 1 and 2 are a few to tens of ms on a big save; item 3 is
unmeasured. This is why the page is its own task (below).

## Simplest model and invariant
**I-8: a table or list made from every line is stored once and handed on as the same object while each line's part of
it was made from the same objects; the post and the page pass it by that identity. Nothing is rebuilt to be compared.**
This is the rule NetCache's edges, stations and strokes already follow; items 1 and 2 are its holdouts.
- **One kept rule per line** (`lineKept(l)`, inside `buildLines`): `diff` exists, the line's row is the one the last
  finished build drew (`cache.lineRows`), it is not `touched` (on a piece whose row came, went or changed), and its drawn
  rows are the same (`drawnRailsOf(...)?.key`). Today `bandIn` spells this out alone; `bandIn`, the plan and `backAt`
  all read the one predicate, so the three can't drift.
- **The run tables are one record** in clockMain.ts (`runTables`): the five arrays plus, per run in order, the objects
  they were laid from (`drawnLine`'s local array, its `lineMerc`, its bends; the same for a back run) and `lineTable`'s
  numbers. A state whose runs are the same objects, and whose `lineTable` is equal, gets the record's arrays.
  `drawnLine`/`drawnBack` already hand out a new array when a run is resampled or the anchor moves, so identity is
  exact; no flag says "changed".
- **Kept arrays are never transferred or written in place.** The posted state's `render` carries `phases` and `meta`
  only (the rest empty, as clock-worker-only fields are documented); the post sends a copy (`BY_REFERENCE`).
  `buildLines`' one in-place writer, `sampleSide` on split single track, copies first.
- **Why nothing simpler:** a "nothing changed" flag from the edit is a second source of truth that a missed case makes
  wrong quietly; comparing bytes is what costs today; keeping the tables per line slot and posting ranges is more than
  this needs while a stop click changes the layout anyway (`sameLayout`, as T-4153 stage 10 already does).

## Two landings
- **T-6563 (this plan): the map's state is built from the change set.** Items 1 and 2. Astra, about 70 min.
- **New task, after T-6563 (orchestrator files it): "The Lines and Stations lists redo their rows only when a line or
  station changed".** Line edit-speed, {goal:P1}, about 60 min with its own 30 min read-only plan, Astra. Context:
  "Split from T-6563. With a list open, every state rebuilds the list from all lines and stations, and the Lines list
  asks every line's crowding again, even after a blueprint click that changed neither. Its plan measures first: one
  game run on her North America save, a blueprint click with each list open and closed." Goal: "With the Lines or
  Stations list open, a blueprint click on her North America save makes no long task on the page that the same click
  with the list closed doesn't." The guard's page count (notes/edit-speed-guard-plan.md, "45 minutes inside landing 8")
  goes with it once T-6558 has landed. T-6567 `{after:T-6563}` may move to after the new task: the orchestrator's call.

## Changes (T-6563)
1. **map/networkLines.ts `buildLines`** (`LinesCacheView`, `LinesBuildResult`): the `lineKept` predicate; `bandIn`
   reads it; `plans` takes the kept line's list (new cache map `plans`, returned as `plansSeen` like `bandInSeen`;
   needed because `cache.slots` is written before the last piece) and `backAt` takes the kept line's
   `cache.lines.get(id).backAt` (`LineEntry.backAt` already holds it: no new map); the rest are made as today. A new
   lap `lines.plans` before `ribbonSlots`, so the bench separates it from `lines.slots`. **`sampleSide`**: the build
   never writes `r.sampleSide`. Where a split single track needs its values, it writes a copy made once per build and
   returns it as `LinesBuildResult.sampleSide`; network.ts posts `lb.sampleSide` (`r.sampleSide` when no copy was made).
   So the `?patch=check` scratch build (clockMain.ts `stateSteps`, which passes the same `r`) and the kept record both
   see the pristine table. `ribbonSlots` itself is unchanged: an identical list passes `sameStrokes` at its identity check.
2. **map/network.ts** `NetCache`, `newNetCache`, `networkStepsFrom` (written in the last piece, with `bandIn`),
   `shiftNetCache` (cleared on a shift, as `bandIn` is).
3. **workers/clockMain.ts** `buildState`: the `runTables` record and its reuse test; the whole layout as today
   otherwise. **Only a full state reads or writes the record**: with `rowsOnly` (`sendRows`), the five tables are
   empty as today and the record is left alone, so a rows state never replaces it with empty arrays. Under `?patch=check`, a reused record is also laid out whole and compared byte for byte, logging
   `T-6563 check: <table>`. `stateSteps`: the posted `render` and both transfer lists (service and full states) drop
   `samples` and `lineTable`. `forget` (or wherever `lineMerc` is cleared) drops the record too.
4. **workers/clockPost.ts** `BY_REFERENCE`: add `samples`, `lineTable`, `sampleBend`, `bends`, `sampleSide`.
5. **workers/protocolState.ts** `ClockRender`: the doc of `samples`/`lineTable` says they are empty in a posted state.

## Readers, from a search (owner of each)
```
lineKept rule   networkLines.ts:1020 (bandIn, today's only copy; becomes the owner)
planOf/plans    networkLines.ts:1096 (owner) 1121-1123 1224; ribbonSlots.ts:104-110 (compare) 157 (kept line)
backAt          networkLines.ts:1004-1008 (owner) 1022 1219 1222 1225; LineEntry.backAt :603
cache.bandIn    network.ts:102 153 (shift) 307; networkLines.ts:869 1020
cache.lineRows  network.ts:101 306; networkLines.ts:868 1020 1220 1228
run tables      clockMain.ts:626-661 (owner, buildState) 736-739 883 893 943; network.ts:324 393-395 407;
                networkLines.ts:936 938 962 967 974 1246 1256 1284-1287 (sampleSide written) 1298;
                networkMarks.ts:481 484; page: networkEval.ts:246, rendererTrains.ts:67 209, trainCull.ts:275
state render    page reads phases, meta only: clockClient.ts:900
BY_REFERENCE    clockPost.ts:225 (owner) 229 314; SAME_FIELDS :160
```

## Deletes
```
networkLines.ts  the per-build planOf and backOffset over every line (made only for lines not kept)
networkLines.ts  bandIn's own copy of the kept rule (reads lineKept)
clockMain.ts     render.samples/lineTable in every posted state, and their transfer
clockPost.ts     the byte copies of the five run tables (kept by reference now)
```

## What the player will see
On a big save, track drawn and stop clicks show their finished look a little sooner, since the worker no longer
rebuilds and compares every line's slot plan and the train samples' tables after each edit. Nothing on the map or in
the figures changes. No new text. Changelog only if the bench shows `track piece: built` on her North America save below
master's spread: area track, "Drawing track on big saves shows up faster" (`--note "T-6563"`).

## Not asked for
Nothing in the build. Ideas: the money record still goes whole in every state (T-6561's idea, unanswered); `rowTails`
walks every line at every build until T-6477 deletes it; `turnLimitsOf` and `fullTrackKept` read whole on the page
(under 1 ms, for the guard's list).

## Edit time and derived state
- Takes out per state: one plan object per drawn row of every line and its by-value compare, one `backOffset` per line,
  the samples layout over every run and its byte compare and copy. Adds an identity test per line and per run. No scan
  inside a loop over stops, pairs or lines; no cache skipped; no whole-save work per preview.
- Derived: `plans` in NetCache (`backAt` is read from the existing `LineEntry`), checked against their inputs every build like every NetCache entry (the T-1029
  and T-6077 checks compare with a build from scratch under `?patch=check`); `runTables`, checked by identity every
  state and against a whole layout under `?patch=check`.

## Production files
```
trainworld/app/src/map/networkLines.ts#buildLines#LinesCacheView#LinesBuildResult
trainworld/app/src/map/network.ts#NetCache#newNetCache#shiftNetCache#networkStepsFrom
trainworld/app/src/workers/clockMain.ts#buildState#stateSteps#forget
trainworld/app/src/workers/clockPost.ts#BY_REFERENCE
trainworld/app/src/workers/protocolState.ts#ClockRender
```
Read only: ribbonSlots.ts#ribbonSlots, clockSnapshot.ts#toWorld, clockClient.ts#takeStateNow#takeNet. Docs: none (no
doc names what a state posts). Overlap: t6544 edits one line inside `bandIn` (networkLines.ts:1023, `twoWay`) and
`ClockLine` in protocolState.ts: launch after it lands, or take the one-line rebase. t6176 edits `rowStrokes` in
networkLines.ts and t5900 clockMain.ts (old tree): compile risk only.

## Done command, game run, bench
- Budget row "Edit speed": typecheck, 1 game run, the bench below. No sim change: no Rust, no WASM build.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
- **Game run** (play.mjs, `T-007-real-nyc.save`, `?patch=check`): a blueprint piece in open ground, a stop click on the
  biggest line, its undo, and a pan far enough to move the anchor. Show: no `T-1029`, `T-6077`, `T-4153` or `T-6563
  check` line in the console, and the state after the blueprint piece posts none of the five run tables (`same`).
- **Bench** (the orchestrator's Sonnet builder, core hold, tree and master back to back in one session):
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --only track,stop --save nyc,C:/Users/anita/Downloads/trainsworld-north-america-day-640.save --runs 3 --steps --label T-6563"`,
  then master's run and `--compare`.
- **Stop rules, all from that pair, on her North America save** (one not met: stop and report which):
  - The tree's `n.lines.plans + n.lines.slots` below master's `n.lines.slots` (master has no `plans` lap; `planOf` runs
    inside its `slots`), and the tree's `n.lines.arrays` (where `backAt` runs) below master's, for the track piece and
    the stop click.
  - The tree's `sSamples` and `pSame` below master's for the **track piece** only. A stop click resamples the edited
    line, so `runTables` misses there by design: its `sSamples` and `pSame` only need to be no higher than master's
    highest of 3.
  - `track piece: built` and the stop click's `built` no higher than master's highest of its 3 runs; NYC's rows the same.
  - If master's 3 runs of `track piece: built` spread wider than the sum of the laps above, say the bench can't show the
    saving and judge on the laps.

## Builder and estimate
Astra: five TypeScript files, about 80 lines, no Rust. About 70 minutes launch to landing: T-6561 (7 app files, +104)
took 91 with two bench pairs, T-6273 (slots, +73) 27; coding about 25, the game run 10-15, the bench pair 20.

VERDICT: simplest, for the map half. The page half needs its own measured plan (filed above).
edit time ok
derived state: per-line plans in NetCache (back offsets from the existing LineEntry), and one run-tables record, each checked against its inputs every build and against a whole build under ?patch=check
visible: finished look after a click a little sooner on big saves; nothing else

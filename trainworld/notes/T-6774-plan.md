# T-6774 plan: a far pan keeps the network's layout, so edits after it don't wait 11 s

Written 12-17 against master aa9115ecf from notes/T-6766-diagnosis-2026-12-16.md, her diagnostics (30) and the code.
Read-only; nothing was run. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. One landing,
Astra (gpt-6.3-astra). No earlier plan or landing for this under another id (ARCHIVE.md, git log since 12-10: only T-6773,
which keeps pending stand-ins drawn across the move; T-1170 2026-10-27 made the shift; T-356 was folded into it).

## Does T-1170's shift path make it cheap in master? No
- T-1170 (notes/archive/t1000-1499/T-1170.md) measured about 0.3 s a move on Japan. Its `shiftNetCache` (map/network.ts)
  moves the edges', lines' and speeds' stroke pieces and remaps the bands' point identities (`shiftKept`, T-4103).
- Caches added since key on the build's `diff`, and the shift drops what `diff` needs. It sets `side`, `loop` (with the
  split state), `oneWay`, `stArr`, `turnStrokes` and `last` to null, and clears `bandIn` and `plans`.
- With `side` null, `networkStepsFrom` gets no `diff`. So the splits are worked out whole, every edge row is walked,
  `lineKept` is false for every line, and the bands get no `changed` set. Band rows, bands, plans and slots
  (`read.changed` null) all run whole, every line's strokes are laid again, and the station arrays are made again.
- The slots also compare each stroke's `drawn` points by bytes (ribbonSlots.ts `sameStrokes`). Points at a new anchor
  never match, so even a kept plan would be "moved".
- `rowsCanGo()` is false while a shift waits, so the whole state is one task, never split.
- Her file: the anchor task ran 51.51-62.2 s. Its rows took 0.62 s (build-state 51.51-52.13), so about 94% (10.1 of
  10.7 s) came after the rows: the network, its post and the trips. Which piece takes most of that is step 0's job.

## Simplest model and invariant
- **Invariant: an anchor move is a translation.** It changes no row, no mercator input (`edgeMerc`, `lineMerc`, `railMerc`,
  `LineRails.key`) and no layout decision. So the state after a move does the layout work of a state after no edit (none),
  and only moves positions.
- **Fail-safe by construction:** every kept cache that holds local units is either moved in `shiftNetCache` or dropped
  there. Nothing else learns about moves.
- **What this plan keeps across a move:**
  - `side`: rows and node ends, which hold no local units. `side.input.parts` and `.rails` are swapped for the arrays
    re-read at the new anchor, by edge id (`was` -> `given`, `railDrawn`), so `edgeDiff` finds no change.
  - `loop`: its `edgePts` become the given arrays and its `edgeDraw` rails the moved rails, as `cache.edges` already
    does. Its ramps move. The split state, `splitEdge` and `trackOrder` hold ids and metres, so they stay as they are.
  - `bandIn`: offsets in metres, kept as is.
  - `plans` and the slot state's strokes: each `drawn` is swapped for the same row's array at the new anchor. That is the
    line rail row (old -> new, from `lineLists`) or the edge's `lpts` (old -> new, the shift's `movedPts`). The slot state
    gets the same new stroke arrays, so `sameStrokes` passes on identity.
- **Why nothing simpler fits one landing:**
  - *Positions anchor-free through the whole build* (float64 mercator, local units made only at the post) would delete
    `shiftNetCache` and every move rule. It is the simpler model, but it rewrites network.ts, networkLines.ts,
    lineBands.ts, ribbonSlots.ts and the station builders: several landings.
  - *One build anchor, shifted on the GPU:* float32 positions 1,800 km out lie by about 0.12 m before any shift, and every
    page reader of local units would need a second anchor. Several landings, and no better than today's lie.
  - *Re-expressing kept arrays in place* (same identity, new values): every cache keyed on those arrays would keep
    derived positions it thinks are fresh, a quiet wrong drawing. Today's new-array rule fails safe, and this plan keeps it.
  - *Splitting the anchor state into pieces:* edits would be answered sooner, but they would still show up only after
    the whole rebuild, so the goal stays unmet.
- **Track rules:** 0 rows added, 0 removed. docs/track-rules.md says nothing on anchors.

## Step 0: a lap per state step on her save, before any change (gate)
- **Setup:** the worker's own tree and Vite (a DEV build, so states carry `timing`).
  `play.mjs start artifacts/trainworld/scratch/t6766/fetched/trainsworld-north-america-day-792.save --cores 4`, then
  `wait.final()`.
- **Temporary laps** (removed before landing):
  - the anchor handler starts `cs.timing` empty (today it carries the last edit's keys);
  - `shift` times `shiftNetCache` in `stateSteps`;
  - the trips' `timing` is logged.
- **Probe** (scratch, `play.mjs do --file`). It wraps `tw.client.arrive` the way edit_bench.mjs does (`kind === 'state'`
  -> `msg.timing`, `msg.state.ms`; `trips` -> `msg.timing`).
  1. At zoom 16, jump from New York to [-98.124, 38.432], as T-6773's probe did. Log the state whose anchor version
     changed: every `s*`, `shift`, `n.*`, `b.*`, `strokes`, `post` and `state`/`buffers`, plus its trips' timing.
  2. With no pan, draw one segment there. Log its state the same way, and the `edited` answer's `queued`.
  3. Jump back to New York and draw one segment at once. Log its `queued` and `behind:anchor`.
- **Table in notes/T-6774.md:** each piece, master's anchor state beside master's no-pan edit state.
- **Stop rule (master's figures, same run):** the plan removes the pieces that run whole only because the move drops
  `side`, `loop`, `plans` and `bandIn`: `n.pre.counts+splits`, `n.edges.loop`, `n.lines.*` (and the `b.*` under them),
  minus what the no-pan edit spends on each. If that sum is smaller than the largest anchor-state piece this plan doesn't
  touch (the rows `s*`, `strokes`+`post`, the trips, `n.stations.loop`), stop. Report the table and that piece as the
  task's next step; nothing is built.

## Changes
- **map/network.ts `shiftNetCache`:** keep `side`, `loop`, `bandIn` and `plans` as described above. It takes the line
  rows' old -> new map, and its `movedPts` also maps `lpts`. `shiftKept` gets the moved `edgePts` map as `last.pts`, so
  lineBands' `changed.pts === last.pts` holds. It still drops `oneWay`, `stArr`, `turnStrokes`, `bldBoxes` and `last`:
  they are cheap to make again, and `last` must go because every position moved and the post is whole.
- **map/ribbonSlots.ts `shiftSlots` (new, beside the state type):** swaps each kept stroke list in `SlotState.lines`
  for the moved list given (the same objects as the kept plans). The slot table and places hold metres and ids.
- **workers/clockMain.ts:**
  - `lineLists`: on an anchor change, before `lineRailsDrawn` is cleared, map each old row's `pts` to the new row's
    (same key, same row index). It goes in `mainState`, beside `shiftWas`.
  - `stateSteps`: passes that map to `shiftNetCache` and clears it with `shiftWas`. The check's scratch is built for
    shifted builds too, and goes to `checkShifted`.
- **workers/clock.worker.ts `MESSAGE_HANDLERS.anchor`:** under `?patch=check`, a move takes the shift path too. Today it
  lays every move exactly.
- **workers/clockPost.ts `checkShifted` (new, beside `checkNet`):** a moved build against a fresh `networkFromState` at
  the new anchor. Every array with no local units (sample tables, corridor, line ids and colours, stroke counts and
  flags) must have the same bytes. Stroke and edge positions must be within T-1170's 0.25 local units. Any difference is
  a console error naming the field, as the T-4291 and T-6563 checks do.
- **trainworld/docs/world.md** "What follows the anchor": the shift also keeps the edge side, the kept loop, band rows,
  line plans and slots, moving their points [T-6774].

## Readers, from a search (owner in bold)
- `shiftNetCache`, **network.ts**:155: called only at clockMain.ts:1008.
- `cache.side`, **network.ts**: dropped :197, read :242-243 (`edgeDiff`, networkEdges.ts:415-417 reads `input`), written
  :307-308. `side.leads` is read at networkStations.ts:383-388, compared by value, so it is made again after a move.
- `cache.loop` (`LoopKept`, networkEdges.ts:516), **network.ts**: dropped :198, read :242, :257-264, :313, written :312.
  Also read at networkEdges.ts:560, :713-728 (`edgePts`, `edgeDraw`, `ramps`, `trackOrder`), networkLines.ts:991
  (`changed.pts`), networkStations.ts:423-425 (`splits`).
- `cache.bandIn`, **network.ts**: :157 cleared, :305 written; read networkLines.ts:995.
- `cache.plans`, **network.ts**: :158 cleared, :306 written; read networkLines.ts:1107. `SlotStroke.drawn` is written at
  networkLines.ts:1089 (rail row) and :1099 (edge `lpts`), and read at ribbonSlots.ts:93, :478, :502.
- `cache.slots` (`SlotState`), **ribbonSlots.ts**: passed at networkLines.ts:1109 only.
- `shiftKept`, **lineBands.ts**:249: called at network.ts:202; `last.pts` checked at lineBands.ts:76-78.
- `lineRailsDrawn`/`lineRailsAt`, **clockMain.ts**:90-91: rebuilt at :554-556.
- `mainState.shiftFrom`/`shiftWas`, **clockMain.ts**:571-572: clock.worker.ts:1153-1158; clockFollowUp.ts:96, :195;
  clockMain.ts:171, :928, :997, :1007-1010.

## Deletes
- `cache.side = null`, `cache.loop = null`, `cache.bandIn.clear()` and `cache.plans.clear()` in `shiftNetCache`.
- The `postCfg.patchMode !== "check"` exclusion from the shift (clock.worker.ts) and the `!shifted` guard on the check's
  scratch (clockMain.ts `stateSteps`): check mode now checks moved builds instead of skipping them.
- Step 0's temporary laps. The empty `cs.timing` at a move stays: it is a correction.

## What the player will see
On a big save, track, stations and clicks placed right after a long pan show up about as fast as without the pan. Before,
they waited about 11 s on her North America save while the map was worked out again. Nothing else changes. No new player
text. Changelog, one item, area map, `--fix`: "Edits right after a long pan on a big map no longer wait for the whole map
to redraw".

## Not asked for
Nothing.

## Left after this landing (for the task's "left", not built here)
- Every 8th move (`SHIFTS_EXACT`) and any move over 2^22 local units (about 3,200 km, coast to coast) still lay
  everything exactly. That is the 11 s again, 1 time in 8. A follow-up could keep the layout there too and lay only the
  strokes again.
- The whole post of moved buffers, and the page's take of them (454 ms in her file), are the floor of a move.

## Edit time and derived state
- **Edit time ok.** No scan is added to any edit or preview. A move does linear work over kept arrays, which T-1170
  already does. Edits are untouched.
- **Derived state:** the kept caches' local-unit arrays come from the mercator store and the anchor. `shiftNetCache` is
  the one place they move, and anything it doesn't move it drops. `checkShifted` proves a moved build matches a fresh one.

## Goals
P1 ("The wait after an edit grows with what the edit touches, not with the size of the save") is made more true. No goal
is made less true, and nothing new is refused or rolled back.

## Production files
- trainworld/app/src/map/network.ts#shiftNetCache
- trainworld/app/src/map/ribbonSlots.ts#shiftSlots
- trainworld/app/src/workers/clockMain.ts#lineLists#stateSteps#mainState
- trainworld/app/src/workers/clock.worker.ts#MESSAGE_HANDLERS
- trainworld/app/src/workers/clockPost.ts#checkShifted
- trainworld/docs/world.md

## Done command and tests
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`; one changelog item.
- **Step 0 on master's code, then the same probe on the new build, in one session.**
  - Must show: each `n.*` piece of the new anchor state is no larger than the same piece of master's no-pan edit state.
  - Must show: the edit after the second pan has a `queued` no longer than master's no-pan edit's, give or take what is
    left (the `strokes`+`post` of the move, reported).
- **One load with `?patch=check`** on the same save, one move: no `checkShifted` error.
- Fixture: her save above (T-6773's). No hand-built save: speed is measured on real saves.
- Budget: "Edit speed" row. edit_bench has no anchor moves, so the probe stands in for it. The NYC edit_bench run is the
  orchestrator's call. Her save loads in minutes: one start, then `reload` after Vite restarts.

## Estimate
About +120 / -20 lines. Similar work:
- T-6773 (Astra, +61/-23, probe runs on this save; 6.5 min of code);
- T-6764 (Astra, Edit speed, +106/-42, 12.7 min of code).

**75-90 min**, about half of it her save's loads and the two probe runs. **About 25 min** if step 0 stops it.
Builder: **Astra (gpt-6.3-astra)**.

VERDICT: not simplest overall. Keeping positions anchor-free through the whole build (local units made only at the
post) would delete the shift code and every move rule, but that is several landings. This plan finishes T-1170's shift
in one.

# T-6321 plan: panel stop edits send their rows before the network

Written 12-12 against master dc80f7572. Read only; nothing was run. Source: notes/T-6311-survey.md fix A.

## Simplest model and invariant
- **Invariant: an edit that changes a line's stops answers with its rows, before its network, whoever sent it.**
  A stop click already does (the page asks with `early "rows"`, the worker's `msg.rows`, coalesced across clicks by
  `rowsSoon`). Every other sender gets it from the worker's one table of what each op is.
- **The rule lives in one place: `TRAITS` (workers/editTraits.ts).** It already has `rowsFirst` (T-4147: line
  settings, groups), read once by clockWordLines.ts#rowsFirst, which clock.worker.ts#handleEdit uses to send the rows,
  answer, then build the network (`renamed`, :758). That path builds the map patch, keeps the follow-up, and lets a
  next edit arriving mid-network stand aside and share one network (clockFollowUp.ts#standAside, `carry`).
- **The list of stop ops already exists once, in the wrong place:** world.ts `TURNBACK_OPS` (19 ops: the ones that
  run the line's turnbacks and may leave auto crossovers to finalize). It moves into `TRAITS` as one new trait,
  `lineStops: true`, and `rowsFirst(op)` becomes "`rowsFirst` or `lineStops`". world.ts reads the trait instead of its
  Set. So the stop-op list is held once, and rows first follows from it, not from a second hand-kept list.
- **The finalize stays by construction.** The page still sends panel edits with `early` false, so world.ts#edit's
  `wantFinalize` (`early !== "rows"`) is true for them as today; only its Set lookup changes to the trait.
- **Why nothing simpler:** marking only `dropStop`, `endLineAt`, `orderStops` with `rowsFirst` is three lines, but it
  is a second, partial copy of the stop-op list (why not Sort stops, Open loop, Remove waypoint, add passed stops,
  which sit in the same panels and wait the same way?). Having the panels send `early "rows"` instead would skip the
  finalize (world.ts:201), skip the map patch, and mark them as stop clicks (no map-click wait, `stopsOut`, held
  reads), which is the stop click's burst machinery, not the panel's.
- **Senders by the line tool are unchanged:** clock.worker.ts:758 requires `!msg.rows`, so a stop click keeps its own
  coalesced path even though its op now carries `lineStops`.

## Changes
- **app/src/workers/editTraits.ts**
  - `Traits`: new `lineStops?: true`, documented as: changes a line's stops or the path between them; the sim runs the
    line's turnbacks, which may leave auto crossovers that world.ts#edit finalizes outside Edit stops (T-5049); its
    panel and list entries are all in the rows, so they go before the network.
  - `TRAITS`: `lineStops: true` on exactly today's `TURNBACK_OPS` members: setStops, insertStop, toggleStop, oneWayStop,
    platformStop, dropExactStop, addExactStopAfter, dropStop, endLineAt, orderStops, sortStops, lineExact, lineVia,
    dropVia, dropCrossover, turnEnd, openLoop, stopPassed, stopPick. A small shared const beside `TRAINS` (as
    `LINE_ROWS` is) keeps each entry one spread. `lineExact` drops its `LINE_ROWS` (implied now).
- **app/src/workers/clockWordLines.ts#rowsFirst**: true for `rowsFirst` or `lineStops`; its doc comment says stop
  edits go rows first too.
- **app/src/game/world.ts**
  - `TURNBACK_OPS` goes; `CLEAR_BAD_OPS` keeps its four extra ops (moveVia, busHandStop, acceptCrossoverOffer,
    finalizeLineCrossovers) and takes the rest from the trait.
  - `edit`: `wantFinalize` reads `TRAITS[op.op].lineStops` in place of the Set. Nothing else in `edit` changes.
- **No change** to clock.worker.ts#handleEdit, clockClient.ts, pending.ts, the panels, or tools/edit_bench.mjs.

## Readers, from a search (git grep)
- `TURNBACK_OPS` (owner world.ts): world.ts:55 (the Set), :62 (`CLEAR_BAD_OPS`), :201 (`wantFinalize`). Nothing else.
- `rowsFirst` field (owner editTraits.ts): editTraits.ts:20, :48 (`LINE_ROWS`), :160 (`lineLook`); read only at
  clockWordLines.ts:16, whose function is read only at clock.worker.ts:758.
- `TRAITS` readers of other fields (unaffected by a new field): editCap.ts:133, pending.ts:341, :343, world.ts:257,
  clock.worker.ts:550, :595, :623, :773, clockDemand.ts:409, clockFollowUp.ts:182, clockFollowUpOrder.ts:156,
  clockPanic.ts:72; checks/t5495-clock-msg-table.mjs:231-240 (reads `ownState` only).
- Senders that change timing (early false, so rows first now): GroupInspector.tsx:286 (stopPassed), :307-308
  (endLineAt, dropStop, through `change` :59-63); LineInspector.tsx:636 (`sendStops`: orderStops :720, dropStop and
  endLineAt :840, setStops :642, openLoop :666/:920, sortStops :811, stopPick :914, dropVia :950/:1019, dropExactStop
  :1020, stopPassed :1026), :651 (insertStop, addGaps); lineActions.ts:205 (setStops, the G key); ExactStops.tsx:21
  (lineExact, already rows first).
- Senders unchanged (`early "rows"`): lineTool.ts:155, :172, :188, :208, :240, :298, :356.
- Other existing copies of the stop-op list, not folded here (named for the code health review): editCap.ts:95-114,
  buildSound.ts:33, clockWord.ts:28 `LINE_PATH_OPS`.
- What callers read after the answer: `keepDraft` (LineInspector.tsx:622-625) and lineActions.ts:206 read
  `world.save.lines`, which the rows state holds; `afterEdit` (buildSound.ts:94) plays a sound. None reads the network.

## Deletes
```
world.ts   TURNBACK_OPS (the Set; its members become TRAITS `lineStops`)
editTraits lineExact's ...LINE_ROWS (implied by lineStops)
```

## What the player will see
In the line panel while editing stops, and in the group panel, removing a stop, ending the line at a stop (Shift),
dragging a stop to a new place, Sort stops, opening a loop, removing a waypoint or an exact stop, and adding passed
stops update the stop list and the line's figures about 0.25 s after the click on New York, instead of 0.5-1.4 s,
and the next panel click can go sooner. The line on the map redraws when its network arrives, a few tens of ms later
than today (the rows are built first). Crossovers laid by a panel edit outside Edit stops are still built and charged
with their notice, now right after the panel updates. Clicking stops on the map is unchanged. No new text.

## Edit time
- Adds one rows build (clockMain.ts#sendRows, `buildState(true)`, the stop click's `rows` lap; guessed 50-100 ms on
  NYC) per panel stop edit, before its network. The same trade the stop click made (T-4114). No whole-world scan in
  a loop, no cache skipped; quick successive panel edits stand aside into one network (`carry`), so a burst builds
  fewer networks than today.

## Derived state
None. `rowsFirst(op)` is worked out from `TRAITS` each edit; the stop-op list is stored once.

## Production files
- trainworld/app/src/workers/editTraits.ts#Traits#TRAITS
- trainworld/app/src/workers/clockWordLines.ts#rowsFirst
- trainworld/app/src/game/world.ts#TURNBACK_OPS#CLEAR_BAD_OPS#edit
- Read only: clock.worker.ts#handleEdit, clockFollowUp.ts#later#standAside, clockMain.ts#sendRows, pending.ts.
- Docs: none (no doc states which edits go rows first; grep found none). notes/T-6311-survey.md fix A: mark done.

## Done command, fixture, budget
- Budget row: "Edit speed": typecheck, 1 game run, 1 `edit_bench` run on NYC, new build only.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- **Game run** (play.mjs, `T-007-real-nyc.save`, the bench's line: the save's biggest): open its line panel, Edit
  stops, drop a middle stop; then, outside Edit stops, drop a stop from its group panel. Show for each: the answer
  arrives with a rows state (`worldIsRows` true when the stop list changes) and before the network; for the group
  panel drop, a `finalizeLineCrossovers` edit is sent after the answer (as on master).
- **Bench** (the orchestrator's builder, in the tree): `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --only order,stop --steps"`
  (tree defaults: nyc, 1 run, diffed against master's baseline in the same output).
- **Stop rules**, all from that one run:
  - `stops: order changed, shows`, `group panel: drop an end stop, shows`, `group panel: drop a middle stop, shows`,
    `group panel: end line here, shows` each come before their own `, network` line in the run (today they equal it:
    nothing is drawn ahead since T-6075), and below master's baseline `shows` for that row in the run's diff.
    Reported against the Goal's "about 0.3 s" and the same run's `stop click, removed: panel rows`.
  - Each of those four `, network` lines rises over master's baseline by no more than that edit's own `rows` lap in
    the `--steps` log. More than that means something else moved: stop and report.
  - If a `shows` line equals its `network` line, the rows did not go first: stop and report (likely `sendRows`
    refused: `rowsCanGo`).
- Changelog: one item, area lines: "Removing, moving or ending a line at a stop from a line or group panel shows up
  faster." (`--note "T-6321"`).

## Overlap
- **T-6320** (tools/edit_bench.mjs): shares no function. This plan only runs edit_bench; if T-6320's burst mode or
  `--steps` split lands first, the run uses it as is.
- **T-6283** (sim runs.rs#autofill_in, wasm/lines.rs#sort_stops): shares no function; Rust is untouched. Sort stops
  goes rows first here, so its panel updates right after T-6283's faster apply; the two add up.
- **T-4451** (same idea for other ops): no shared function; its Rust single-commit step is separate.
- Open trees: only t5900 (0.4.7.x release) touches world.ts, in the headway helpers, not `TURNBACK_OPS` or `edit`.

## Builder and estimate
- **Builder: Astra.** Three small TS files, no Rust, no WASM build.
- **Estimate: about 30 min** for the build, typecheck and game run (T-6273's and T-6275's focused TS fixes took 11 and
  20 min with Opus; T-4147's stop-edit work was 87 min but drew paths ahead, which this does not), plus **about
  15 min** for the bench builder (T-6273's and T-6275's bench runs: 11 and 17 min). About 45 min in all.

VERDICT: simplest

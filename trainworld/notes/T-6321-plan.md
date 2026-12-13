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

## The finalize after a rows-first answer (settled after Neon's check, notes/T-6321-check.md)
- **The finding is real.** world.ts#edit sends `finalizeLineCrossovers` the moment the edit's answer comes (:244-247).
  Today a panel edit is answered after its full state (clock.worker.ts:780 in `rest`), so the finalize finds no
  follow-up. Rows first, the answer comes before the network, and the finalize lands mid-network: it is a plain edit,
  so `goesAheadRule` (clockFollowUpOrder.ts:151-157) lets it go ahead and clock.worker.ts:414 calls `standAside`,
  which drops the half-built state (`f.job`, `f.rows`, clockFollowUp.ts:197-199). On NYC the finalize is nearly
  always a no-op (clockEdits.ts:486); the no-op branch answers without `later` (clock.worker.ts:679-686), and the
  `carry` restart in clock.worker.ts:458-461 builds the whole state again from scratch. One wasted network per edit.
- **The same fault exists today** for leaving Edit stops right after a stop click: map/tools.ts:325 sends the
  finalize while that click's rows-first network is still being built, and a no-op finalize throws it away.
- **Invariant: an edit sent on another edit's answer to tidy up after it never goes ahead of a follow-up's state.**
  It waits on the existing path for edits that do not go ahead (clock.worker.ts:416-417, `guardedFollowUp`), which
  finishes the state already begun (`f.job ??=`, clockFollowUp.ts:250) and then applies the finalize. A no-op then
  costs one round trip; a finalize that builds crossovers gets its own network after, as today. No state is built
  twice in either case.
- **Where it lives:** one new trait, `afterState: true`, on `finalizeLineCrossovers` in `TRAITS`, read by
  `goesAheadRule`. Not a check on the op's name inside the rule, so the per-op table stays the one place that says
  what an op is. The other options were heavier: running the finalize inside the panel edit changes its charge,
  answer and notice paths; holding the finalize on the page until the network arrives needs a new "network as new
  as edit N" waiter in clockClient; keeping `f.job` through any edit that changed nothing needs every go-ahead
  message (a station name, too) to report whether it changed the model.
- **Cost:** a panel stop edit outside Edit stops still shows its rows first; its finalize (and so `world.edit`'s
  promise) resolves after the network, as today. Two quick panel edits outside Edit stops each get their own network,
  as today (the second click comes after the first's finalize). Inside Edit stops nothing is sent, so `carry` still
  joins quick edits into one network.

## Changes
- **app/src/workers/editTraits.ts**
  - `Traits`: new `lineStops?: true`, documented as: changes a line's stops or the path between them; the sim runs the
    line's turnbacks, which may leave auto crossovers that world.ts#edit finalizes outside Edit stops (T-5049); its
    panel and list entries are all in the rows, so they go before the network.
  - `TRAITS`: `lineStops: true` on exactly today's `TURNBACK_OPS` members: setStops, insertStop, toggleStop, oneWayStop,
    platformStop, dropExactStop, addExactStopAfter, dropStop, endLineAt, orderStops, sortStops, lineExact, lineVia,
    dropVia, dropCrossover, turnEnd, openLoop, stopPassed, stopPick. A small shared const beside `TRAINS` (as
    `LINE_ROWS` is) keeps each entry one spread. `lineExact` drops its `LINE_ROWS` (implied now).
  - `Traits`: new `afterState?: true`, documented as: sent on another edit's answer to tidy up after it (world.ts#edit
    and map/tools.ts send the crossover finalize); it never goes ahead of a follow-up's state, so one that changes
    nothing throws none of that state away (T-6321).
  - `TRAITS`: `finalizeLineCrossovers` gets `afterState: true` beside its `BUILD`.
- **app/src/workers/clockFollowUpOrder.ts#goesAheadRule**: an edit whose op has `afterState` does not go ahead.
- **checks/t5495-clock-msg-table.mjs** (its `goesAheadRule` loop over every op): the expected value becomes "not
  `ownState` and not `afterState`". It must show `finalizeLineCrossovers` never goes ahead and every other op is as
  before.
- **app/src/workers/clockWordLines.ts#rowsFirst**: true for `rowsFirst` or `lineStops`; its doc comment says stop
  edits go rows first too.
- **app/src/game/world.ts**
  - `TURNBACK_OPS` goes; `CLEAR_BAD_OPS` keeps its four extra ops (moveVia, busHandStop, acceptCrossoverOffer,
    finalizeLineCrossovers) and takes the rest from the trait.
  - `edit`: `wantFinalize` reads `TRAITS[op.op].lineStops` in place of the Set. Nothing else in `edit` changes.
- **No change** to clock.worker.ts#handleEdit, clockFollowUp.ts, clockClient.ts, pending.ts, the panels, or
  tools/edit_bench.mjs.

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
- `goesAheadRule` (owner clockFollowUpOrder.ts:151): read at clockFollowUp.ts:177 (`goesAhead`, read only at
  clock.worker.ts:414) and checks/t5495-clock-msg-table.mjs:223-251 (the per-op loop at :233-245).
- `finalizeLineCrossovers` senders (all now wait for a follow-up's state): world.ts:217 (after a crossover offer is
  answered), :246 (after an outside-Edit-stops stop edit); map/tools.ts:325 (leaving Edit stops);
  checks/t5419-tallinn-invariants.mjs:456, :494 (answer still comes, after the state). Readers of its answer:
  world.ts:230 (notice), map/buildSound.ts:65, tools/edit_bench.mjs:244 (a no-op's `noNet`), :789 (the leave row).
  The worker's own `finalizeBeforeSave` (clock.worker.ts:616) is not an edit message and is unaffected.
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
with their notice, once the line has redrawn, as today. Clicking stops on the map is unchanged; leaving Edit stops
right after a stop click no longer makes that click's line redraw over again, so it can redraw a little sooner.
No new text.

## Edit time
- Adds one rows build (clockMain.ts#sendRows, `buildState(true)`, the stop click's `rows` lap; guessed 50-100 ms on
  NYC) per panel stop edit, before its network. The same trade the stop click made (T-4114). No whole-world scan in
  a loop, no cache skipped. Inside Edit stops quick successive panel edits stand aside into one network (`carry`),
  so a burst builds fewer networks than today; outside Edit stops each edit's finalize lets that edit's network
  finish first (`afterState`), one network per edit as today, never one built twice.
- The finalize that waits runs the rest of the state begun in one block (`runFollowUp`), not a piece a task: a
  preview asked meanwhile waits for that rest, as it does behind any edit that does not go ahead (a train count).

## Derived state
None. `rowsFirst(op)` is worked out from `TRAITS` each edit; the stop-op list is stored once.

## Production files
- trainworld/app/src/workers/editTraits.ts#Traits#TRAITS
- trainworld/app/src/workers/clockWordLines.ts#rowsFirst
- trainworld/app/src/game/world.ts#TURNBACK_OPS#CLEAR_BAD_OPS#edit
- trainworld/app/src/workers/clockFollowUpOrder.ts#goesAheadRule
- trainworld/checks/t5495-clock-msg-table.mjs (the `goesAheadRule` per-op loop)
- Read only: clock.worker.ts#handleEdit, clockFollowUp.ts#later#standAside#runFollowUp, clockMain.ts#sendRows,
  clockEdits.ts (finalizeLineCrossovers), map/tools.ts, pending.ts.
- Docs: none (no doc states which edits go rows first; grep found none). notes/T-6311-survey.md fix A: mark done.

## Done command, fixture, budget
- Budget row: "Edit speed": typecheck, 1 game run, 1 `edit_bench` run on NYC, new build only.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/t5495-clock-msg-table.mjs`;
  `node trainworld/checks/gates.mjs --change fix`.
- **Game run** (play.mjs, `T-007-real-nyc.save`, the bench's line: the save's biggest): open its line panel, Edit
  stops, drop a middle stop; then, outside Edit stops, drop a stop from its group panel. Show for each: the answer
  arrives with a rows state (`worldIsRows` true when the stop list changes) and before the network; for the group
  panel drop, a `finalizeLineCrossovers` edit is sent after the answer (as on master), is answered after the edit's
  network state, and exactly one network state follows the drop when the finalize was a no-op.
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
  - In the `--steps` log each of the four group-panel and order rows shows one state build for its edit; a second
    one after a no-op finalize means the finalize still went ahead: stop and report.
- Changelog: one item, area lines: "Removing, moving or ending a line at a stop from a line or group panel shows up
  faster." (`--note "T-6321"`).

## Overlap
- **T-6320** (tools/edit_bench.mjs): shares no function. This plan only runs edit_bench; if T-6320's burst mode or
  `--steps` split lands first, the run uses it as is.
- **T-6283** (sim runs.rs#autofill_in, wasm/lines.rs#sort_stops): shares no function; Rust is untouched. Sort stops
  goes rows first here, so its panel updates right after T-6283's faster apply; the two add up.
- **T-4451** (same idea for other ops): no shared function; its Rust single-commit step is separate.
- Open trees: only t5900 (0.4.7.x release) touches world.ts, in the headway helpers, not `TURNBACK_OPS` or `edit`.
  No open task in TASKS.md names clockFollowUpOrder.ts or the t5495 check.

## Builder and estimate
- **Builder: Astra.** Four small TS files and one check's expected value, no Rust, no WASM build.
- **Estimate: about 35 min** for the build, typecheck, the t5495 check and game run (T-6273's and T-6275's focused TS
  fixes took 11 and 20 min with Opus; T-4147's stop-edit work was 87 min but drew paths ahead, which this does not;
  the `afterState` trait adds about 5), plus **about 15 min** for the bench builder (T-6273's and T-6275's bench runs:
  11 and 17 min). About 50 min in all.

VERDICT: simplest
edit time: ok (one rows build per panel stop edit before its network; a finalize waits for the state begun instead of
throwing it away, so no network is built twice; no whole-world scan in a loop, no cache skipped)
derived state: none (`rowsFirst` and `afterState` read from `TRAITS` per edit; the stop-op list stored once)
visible: as asked (panel stop list and figures sooner; map redraw and crossover notice when the network arrives, as
today)
limits: ok (stop rules compare with master's baseline and the same run's laps; no limit, penalty or test removed)
gaps: none (the outside-Edit-stops finalize is settled by `afterState`; it also fixes the same waste when leaving
Edit stops after a stop click)

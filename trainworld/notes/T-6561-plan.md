# T-6561 plan: panel stop edits show their rows first; per-edit checks read the change set (edit speed, landing 6 of 12)

One landing, Astra, about 45 minutes plus a 15-minute bench builder. Read only against master c295359c5, after T-6556 (done in its tree),
T-6557 (running) and T-6462 (landing). App paths are under `trainworld/app/src/`. Design: notes/edit-independent-of-save-size-2026-12-14.md
section 4, row 6. T-6321's plan and checks (notes/T-6321-plan.md, -check.md, -check2.md) are folded in.

**Plan check fixes (notes/T-6561-check.md, PASS WITH FIXES; these override the text below):**
1. `buildSnapshot()` also records `snapHasZones = !!cs.fares.zones`; `stationsMoved()` treats `!!cs.fares.zones !== snapHasZones`
   as moved (whole compare), so a fare-zones toggle followed by a non-station edit before `snapTimer` fires logs no false
   `T-6561 check:` error.
2. The stop rule compares against a master run made in the same bench session (`--compare` on a fresh master run), never the
   12-05 `artifacts/trainworld/editbench/baseline.json`, which predates T-6462.

## Measured first: the task as written gives a player almost nothing
Her North America save (9,974 nodes, 2,810 stations, 221 lines), master's WASM (main tree, 12-15 04:20) in Node, the worker's own
`StateRows` loaded the way checks/incremental-state-rows.mjs loads it, medians of 7 open-ground blueprint clicks. Scripts:
`C:\Users\anita\AppData\Local\Temp\claude\s\832833294248\scratchpad\t6561\rows.mjs` and `whole.mjs` (save path, WASM folder).

| Part of the rows state after a click | ms | Whose |
|---|---|---|
| the click itself (`add_route`) | 387 | landings 4, 7 |
| kept money brought up to date (inside `take_changed_lines`) | 153 | landing 2 (T-6557) |
| `StateRows.edges` (the 8 track tables) | 86 | landing 1 (T-6556) |
| `StateRows.begin` with the money already up to date | 1.0 | this task, as written |
| `StateRows.nodes` / `StateRows.lines` | 1.1 / 1.6 | this task, as written |
| `lines_info()` / `line_upkeep_periods` | 0.09 / 0.01 | this task, as written |
| `nodes_info()` for `stationsKey`, once per edit | 5.4 | kept here |
| `regionLines` (run twice per `settle`, which runs before every message while the clock runs) | 0.5 | kept here |
| crossings 1.9, station links and joins 1.3, guard conflicts 1.2 (buildState) | 4.4 | landing 8 or the guard |

So the line rows read by id, `lines_info` by id, the whole `lines_info` row in `line_stamp`, and patching `putBusTail` would take
about 3 ms off a 390 ms click (under 1%), and each needs the sim to name gone, new and flipped lines it does not name today (landing 1
plan's traps). **Dropped.** They stay whole and go on landing 3's guard list. What is left that a player feels is the T-6321
leftover, which T-6462 makes worth landing: after T-6462 a panel stop edit no longer waits for train work before its state, so what it
still waits for before its stop list changes is its network.

## Model and invariant
**Every stop edit answers with its rows before its train work and its network, whoever sent it.**
- One table says what an op is: `TRAITS` (workers/editTraits.ts). The 17 ops in world.ts `TURNBACK_OPS` move into it as one trait,
  `lineStops`. `rowsFirst(op)` becomes "`rowsFirst` or `lineStops`". world.ts reads the trait instead of its Set. The stop-op list is
  then held once (T-6321's design; `orderStops` and `sortStops` are gone since ff5c5ffdc, so 17, not T-6321's 19).
- A stop edit's map patch never settles owed train work: `handleEdit` gives `mapPatch` no settle for a `lineStops` op, so a line
  that needs the settle (its own return stops, a bus line, a broken flip) is a patch miss, as a stop click has no patch at all.
  The train work then runs in the follow-up after the rows, in T-6462's order. Same rule for both senders.
- The crossover finalize that world.ts#edit sends on a panel stop edit's answer (and map/tools.ts on leaving Edit stops) never goes
  ahead of a follow-up's state: new trait `tidyUp` on `finalizeLineCrossovers`, read by `goesAheadRule`. Without it, the earlier
  answer lands the finalize mid-follow-up, `standAside` drops the half-built state, and a no-op finalize builds it again (T-6321
  check, finding 1). This already happens after T-6462 once its no-trips state answers, so it is needed either way.
- **Also, same principle, read-only swaps:**
  - `stationsKey` (whether demand's snapshot must be taken again) is worked out whole only when the rows say a node that is or was a
    station changed since the snapshot. The answer equals today's whole compare.
  - `settle` reads `regionLines` once and hands its costs to `localGroups`.

**Why nothing simpler works.** Marking only `dropStop` and `endLineAt` `rowsFirst` is a second, partial copy of the stop-op list.
Panels sending `early "rows"` skips the finalize and the patch and turns on the stop click's burst handling. A key kept per station is
more stored state for the same answer: the rows' log (`changedSince`) already holds what changed, as `complexOfNodes` reads it.

## Changes
1. **workers/editTraits.ts#Traits#TRAITS**
   - New `lineStops?: true`: changes a line's stops or the path between them. The sim runs the line's turnbacks, which may leave
     auto crossovers that world.ts#edit finalizes outside Edit stops (T-5049). Its panel and list entries are in the rows, so they go
     before the network.
   - `lineStops` on exactly today's `TURNBACK_OPS`. One small shared const beside `TRAINS` keeps each entry one spread. `lineExact`
     drops its `LINE_ROWS`, since `lineStops` implies it.
   - New `tidyUp?: true`: sent on another edit's answer to tidy up after it, never goes ahead of a follow-up's state.
     `finalizeLineCrossovers` gets it beside `BUILD`. (Not `afterState`: clockFollowUp.ts already has a variable of that name.)
2. **workers/clockWordLines.ts#rowsFirst**: `rowsFirst` or `lineStops`; its doc comment says stop edits go rows first too.
3. **game/world.ts**: `TURNBACK_OPS` goes. `CLEAR_BAD_OPS` keeps its four extra ops and takes the rest from the trait. `edit`'s
   `wantFinalize` reads `TRAITS[op.op].lineStops`. Nothing else in `edit` changes.
4. **workers/clockFollowUpOrder.ts#goesAheadRule**: an edit whose op has `tidyUp` does not go ahead.
5. **workers/clock.worker.ts#handleEdit**: the `mapPatch` call passes no settle when the op has `lineStops`. Everything after it is
   as today. `settled` stays false for those ops, and the follow-up's owed pieces book the trains (T-6462).
6. **workers/clockDemand.ts#buildSnapshot#stationsKey**: beside `snapStations`, the snapshot keeps the read number it was taken at
   (`stateRows.lastRead`) and the ids of every node with a platform in its `ni`. A new `stationsMoved()` answers the rest's question:
   - whole compare (today's `stationsKey() !== snapStations`) when `stateRows.changedSince(read, 1)` is null, the rows are `behind`,
     or any changed id is in the snapshot's set or is a station now (`stateRows.nodeRow(id)?.platform > 0`);
   - else only `keep_connections()` against the snapshot's (connections are not node rows).
   - With `?patch=check`, the whole compare runs too and a difference logs `T-6561 check:` with the edit's op.
   - `rest` runs after the follow-up's full state (`followSteps` -> `stateSteps` -> `buildState()`, no focus), so the log covers
     every applied edit by then.
7. **workers/clock.worker.ts#handleEdit** (`rest`): `stationsMoved()` in place of `stationsKey() !== snapStations`.
8. **workers/clockMoney.ts#localGroups#settle**: `localGroups` takes the costs (default `regionLines().costs`, for `unsettleAfter`);
   `settle` passes `rl.costs`.
9. **checks/t5495-clock-msg-table.mjs**, the `goesAheadRule` loop over every op: expected becomes "not `ownState` and not `tidyUp`".
   It must show `finalizeLineCrossovers` never goes ahead and every other op is as before.

The kept T-6321 patch (artifacts/trainworld/scratch/orchestrator/t6321-rows-first.patch) is stale (19 ops, a guard in clockFollowUp.ts): reference only.

## Readers, from a search (one owner each)
```
TURNBACK_OPS            world.ts:55 (owner) 62 (CLEAR_BAD_OPS) 203 (wantFinalize)
rowsFirst (trait)       editTraits.ts:20 (owner) 49 (LINE_ROWS) 161 (lineLook); read at clockWordLines.ts:16 only
rowsFirst (function)    clockWordLines.ts:15 (owner); clock.worker.ts:32 806 (renamed -> sendRows, answer)
goesAheadRule           clockFollowUpOrder.ts:147 (owner); clockFollowUp.ts:182; checks/t5495-clock-msg-table.mjs:15 29 215-243
finalizeLineCrossovers  editTraits.ts:135 (traits owner); senders world.ts:219 248, map/tools.ts:329, checks/t5419-tallinn-invariants.mjs:456 494;
                        handled clockEdits.ts:478; answer read world.ts:232, map/buildSound.ts:65, tools/edit_bench.mjs:244 789
mapPatch settle arg     clockPatch.ts:35 46 (owner); clock.worker.ts:769 (the only caller passing one); :126 passes none
stationsKey/snapStations clockDemand.ts:861-862 (owner) 613 (buildSnapshot); clock.worker.ts:34 822
changedSince(…, 1)      stateRows.ts:199 (owner); clockDemand.ts:896 (complexOfNodes, the same pattern)
regionLines/localGroups clockMoney.ts:164 390 (owner) 246 (unsettleAfter) 393 447 (settle)
```
Senders whose timing changes (early false, so rows first now): GroupInspector.tsx and LineInspector.tsx stop edits, lineActions.ts
(the G key's setStops), ExactStops.tsx (lineExact, rows first already). Stop clicks (`early "rows"`, lineTool.ts) are unchanged:
clock.worker.ts:806 requires `!msg.rows`.

## Deletes
```
world.ts      TURNBACK_OPS (its members become TRAITS lineStops)
editTraits.ts lineExact's ...LINE_ROWS (implied by lineStops)
clockMoney.ts settle's second regionLines() (inside localGroups)
```
Not done, from the design's row 6: `lines_info_of`, the whole row in `line_stamp`, `begin`/`lines`/`putBusTail` by id, `movedPaths`'s
index. Measured above at about 3 ms on her biggest save.

## What the player will see
On a big save, removing a stop, ending a line at a stop, removing a waypoint or an exact stop, opening a loop, picking a stop's
platform and adding passed stops, from the line panel or the group panel, update the stop list and the line's figures as soon as the
rows are built, before the line redraws on the map and before its trains update. As after T-6462 for a stop click, the minutes beside
each stop are blank and the trains and round trip show the old figures until the train work ends. Crossovers a panel edit lays outside
Edit stops are still built and charged with their notice once the line has redrawn. Clicking stops on the map is unchanged. No new
text. Changelog, area lines: "Removing or ending a line at a stop from a line or group panel shows up faster." (`--note "T-6321"`).

## Not asked for
- Idea: the money record goes out whole in every state (each region's every day since the start, each line's 31 days), copied and
  diffed (`moneyState`, `moneyPost`). It grows with days played, not the network, so the guard's three sizes won't see it. Time it on
  her North America save?

## Edit time and derived state
- Adds one rows state before the network per panel stop edit (her North America save after landings 1 and 2: about 4 ms of rows reads
  plus about 5 of buildState's whole reads). A mid-follow-up finalize waits for the state begun, so no network is built twice. Takes out
  `nodes_info` and a string of every station on edits touching no station (5.4 ms) and one `regionLines` per message while the clock
  runs (0.5 ms). No scan in a loop over stops, pairs or lines; no cache skipped.
- Derived: the snapshot's read number and station ids, set and replaced where `snapStations` is (`buildSnapshot`), checked against the
  whole compare under `?patch=check`. `rowsFirst` and `tidyUp` are read from `TRAITS` per edit.

## Production files
```
trainworld/app/src/workers/editTraits.ts#Traits#TRAITS
trainworld/app/src/workers/clockWordLines.ts#rowsFirst
trainworld/app/src/game/world.ts#TURNBACK_OPS#CLEAR_BAD_OPS#edit
trainworld/app/src/workers/clockFollowUpOrder.ts#goesAheadRule
trainworld/app/src/workers/clock.worker.ts#handleEdit
trainworld/app/src/workers/clockDemand.ts#buildSnapshot#stationsKey#stationsMoved
trainworld/app/src/workers/clockMoney.ts#localGroups#settle
trainworld/checks/t5495-clock-msg-table.mjs
```
Read only: clockFollowUp.ts#followSteps#standAside, clockPatch.ts#mapPatch, clockPatchLines.ts#movedPaths, clockMain.ts#sendRows,
stateRows.ts#changedSince#nodeRow. Docs: none (no doc says which edits go rows first or what reschedules the snapshot).
Overlap: T-6462 edits clock.worker.ts#rowsOwed and clockFollowUp.ts, not these functions; launch after it lands. With the rows read by
id dropped, nothing here touches T-6556's or T-6557's files, so the `{after}` on them can go.

## Done command, fixture, budget
- Budget row "Edit speed": typecheck, 1 game run, 1 `edit_bench` run on NYC, new build only. No sim change: no Rust tests, no WASM
  build. Not on the load path, so no held-saves check; no track code, so the 274-row edit table does not apply.
- `npm run check --prefix trainworld/app`; `node trainworld/checks/t5495-clock-msg-table.mjs`; `node trainworld/checks/gates.mjs --change fix`.
- **Game run** (play.mjs, `T-007-real-nyc.save`, `?patch=check`, the line edit_bench picks: the save's biggest). Send the panel's edits
  as edit_bench's `doEdit` does (world.ts `edit`, early false), not through the Edit stops button: T-6321's run timed out on that
  button. Show: a `dropStop` outside Edit stops answers with a rows state (`rows: true`) before the network state; a
  `finalizeLineCrossovers` follows the answer, is answered after the follow-up's state, and exactly one network state follows a no-op
  finalize. Then blueprint track in open ground and a station placed: no `T-6561 check` error in the console.
- **Bench** (a Sonnet builder on this tree, with the core hold):
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --only order,stop --steps"`.
  Tree defaults: the tree's own `trainworld/T-007-real-nyc.save`, 1 run, diffed against master's stored lines
  (`artifacts/trainworld/editbench/baseline.json`; it is from 12-05, so the orchestrator may name a newer master run with `--compare`).
- **Stop rules, all from that run:**
  - Each `group panel: drop an end stop / drop a middle stop / end line here, shows` comes before its own `, network` line. Equal
    means the rows did not go first (likely `sendRows` refused, `rowsCanGo`): stop and report.
  - Each of those `shows` is below master's stored `shows` for the row. If none is, stop: the leftover still isn't worth landing.
  - Each `, network` rises over master's by no more than that edit's own `rows` lap in the `--steps` log; more means something else
    moved: stop and report.
  - The `--steps` log shows one state build per edit; a second after a no-op finalize means `tidyUp` didn't hold: stop and report.
  - `stop click, removed` and `added back` rows within noise of master's (they take no new path).

## Builder and estimate
Astra: seven small TS files and one check's expected value, no Rust, no WASM. About 45 minutes: T-6321's Astra coded the rows-first
part in 9 minutes and stopped at its game run; T-6273, a focused worker fix, took 27 minutes launch to landing; `stationsMoved` and the
settle change add about 10. Plus about 15 for the bench builder (T-6273's and T-6275's bench runs took 11 and 17).

Task text: title "Panel stop edits show their rows first"; Goal "on a big save a panel stop edit updates the stop list before the map
and trains"; Context: the rows read by id measured at about 3 ms of a 390 ms click and dropped (this note).

VERDICT: simplest, for what is worth landing. The design's row 6 as written is not: its line rows by id are about 3 ms of a 390 ms click.
edit time ok (one rows state before the network per panel stop edit; no state built twice; 5.4 ms and 0.5 ms of whole reads taken out)
derived state: the snapshot's read number and station ids, checked under ?patch=check
visible: panel stop lists update before the map and trains, as stop clicks do after T-6462

# T-6767 plan: the I5 check runs a line at a time, never the whole map at once

**Call made mid-build, 12-17 00:21 (orchestrator, to t6767):** Rerun after the Neon diagnosis (your tree's trainworld/notes/T-6767-diagnosis.md). The single core came from the runner forcing --cores 1; that is fixed on master (T-6776), so this resume's hosted game gets 3 cores. Steps: rebase your tree onto master first (node trainworld/checks/agent-tree.mjs rebase t6767). Then the North America day-792 run again: if line 178's sweep task stays under the same run's blueprint quote, no chunking; if it still trips the stop rule, add the per-line cursor the diagnosis describes (split a long line by entry range, changed lines first, every line once a lap) and rerun once. The I5 drawn-gap banner on this save is old (not from your change): leave it. Finish the station click and a 60 s idle lap, and report with Fate.

Written 12-16 against master 7bc4af6f9, from notes/T-6767.md (the measurements). Paths are under `trainworld/app/src/`
unless they start with `sim/`. Nothing here was run. Builder: Astra (app code, plus one Rust test helper).

## Simplest model and invariant
- **Invariant: every invariant task on the clock worker reads one tick's slice of lines, and runs only while the worker
  is quiet.** Every line gets I1, I2 and I5 once a lap. Lines whose drawn rows changed since the last check go first.
  A stand point is tested against its own line's routed rows on its own piece.
- Today I5 is the odd one out. I1 and I2 already go a few lines per 200 ms tick (`sweepSome`). I5 reads every line at
  once (`checkDrawn`: `line_polylines()`, `stop_stand_points()`, all drawn joins, all kept rows), 1.5 s after an edit
  and at every new lap. Making I5 one more per-line check removes the special case (`drawnDirty`), and with it the
  5-6 s task.
- **The stand test** is the other 58-61%. `i5Breaks` measures each stand against every point of its whole line, so a long
  line costs stops x points. A stand point is `x.rail.point(cs)` on the entry it stands on (`stop_stands_in`, its row's
  `piece` and `key` are that rail's). The routed row for that entry has the same piece (`LineRow::put` writes
  `rail.e`), and `check_i5` already asserts this for spine stands (polylines_tests.rs:323-325). So testing only the rows
  of (line, piece) is linear in the line's size and gives the same answer whenever the line is drawn where its train
  stands. A stand on a piece its line draws nothing on becomes a break even if another row passes within 2 m. That is
  the only sane reading of "drawn equals routed", so it adds no rule.
- **Why nothing simpler works.**
  - Lap-only I5 (drop the changed-first part) is about 6 lines shorter. But a break would show up to one lap (about
    45 s on her NA save) after the edit that caused it, so the pill would point at the wrong edit.
  - The per-line slice alone leaves one long trunk's stop-by-point loop (Asia line 112, 7,945 entries,
    notes/T-4442-later-clicks.md:24). Opening ticks of 50 lines would carry all of them.
  - Keeping the full check and only running it less often still leaves a 5 s block wherever it lands.
- **Track rules:** I5 has no row in docs/track-rules.md (it is the test column of R4, R37, R40 and E19). The plan
  adds 0 rows and removes 0.

## How late a real drawn gap shows on 8800
- **A line whose drawn rows changed** (an edit, undo or settle; `stateRows.changedSince(n, 2)`, the same set
  `lineLists` re-reads rows for): checked once the worker is quiet (`QUIET_MS`, 1.5 s after the last edit) and its rows
  are read (`keptLineRails` not null), one line per tick, changed lines first. An edit touching 1-5 lines: 1.7-2.5 s
  after the pause. A trunk edit rerouting 30 lines: at most about 7.5 s. Master today: 1.5 s plus the 5-6 s full check,
  so 6.5-7.5 s before any pill.
- **Any other line** (say a drawn join that moved because another line's band changed): within one lap, invariant lines /
  5 per second. That is about 45 s on her NA save, the same lap as today. Master catches these 6.5-7.5 s after the edit.
  This is the one trade.
- If the row log has lost track (`changedSince` null: a whole read, or more than 64 reads since), the lap starts over,
  so every line is checked within one lap.

## Changes
- **workers/clockInvariants.ts**
  - `tick`: also waits for `quiet()`. The sweep is named as a task (`lappedAsync`, clockState.ts), "invariants sweep",
    so edit waits and her diagnostics name it. Today nothing names it, which is why T-6767 had to profile to find it.
  - `sweepSome`:
    - A new lap queues the live lines (`invariant_lines`) plus any line the kept rows still hold, so a kept row
      for a line that no longer draws is still compared.
    - When the kept rows are current (`keptLineRails` not null), the lines changed since `drawnRead` go to the end of
      `queue` (taken first), and `drawnRead` becomes `stateRows.readNumber`. Null from `changedSince` starts the lap again.
    - Each tick's slice (`IDLE_LINES`, or `OPEN_LINES` on the opening lap, unchanged) gets `check_invariants_lines`
      as now, then `checkDrawn` for the same ids.
  - `checkDrawn(model, ids)`: reads `line_polylines_of(ids)` and `stop_stand_points_of(ids)`, then runs `i5Breaks`,
    `drawnJoinBreaks` over `ids` and `linesDiffer` over `ids`. Break text and the `opening` and `name` fields stay as they are.
  - `checkEditInvariants`: drops `drawnDirty = true`. Its immediate `check_invariants_edit` (I0, I1-I4 of the edit's
    lines) stays.
  - Header comment: the cadence as above.
- **workers/railPolylines.ts**
  - `i5Breaks`: rows grouped by line and piece. Each stand takes `distTo` over the routed rows of its (line, piece)
    only. With none, the distance is unknown and it is a break, with the same "stand off its line" text. Joins and the
    branch check are unchanged. Doc comment: "off their line's rows on their own piece".
  - `linesDiffer(kept, fresh, ids)`: compares only `ids`. Missing on both sides counts as the same, missing on one side
    as different.
- **map/drawnJoins.ts `drawnJoinBreaks(rails, entries, ids)`**: walks `ids` (looking each up in `rails`) instead of
  every line.
- **sim/src/track/wasm/polylines_tests.rs `i5_breaks`**: the same (line, piece) stand rule, so the twin stays "the same
  three checks as i5Breaks". Its readers (below) need no edit. The real-save test shows whether any real stand sits on
  a piece its line draws nothing on.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `i5Breaks` | workers/railPolylines.ts:205 | workers/clockInvariants.ts:41 |
| `linesDiffer` | workers/railPolylines.ts:131 | workers/clockInvariants.ts:46 |
| `drawnJoinBreaks` | map/drawnJoins.ts:42 | workers/clockInvariants.ts:45; game/runtimeInvariants.ts:25 (comment only) |
| `drawnDirty` | workers/clockInvariants.ts:23 | :59, :83, :84 (all go) |
| `keptLineRails` | workers/clockMain.ts:562 | workers/clockInvariants.ts:42 |
| `drawnLines()` | workers/clockMain.ts:895 | workers/clockInvariants.ts:44 (the `drawnLines(d)` in map/toolDelete.ts:490, trackStrokes.ts:632, :649, xoDrop.ts:82 is another function) |
| `stateRows.changedSince` | workers/stateRows.ts:205 | workers/clockDemand.ts:883, :917; workers/clockMain.ts:448, :523; new: clockInvariants.ts |
| `quiet` | workers/clockPanic.ts:129 | workers/clock.worker.ts:515; clockPanic.ts:134; clockInvariants.ts:83 |
| `line_polylines_of` / `stop_stand_points_of` | sim/src/track/wasm/polylines.rs:874, :885 | workers/clockMain.ts:539, :548; Rust tests (polylines_tests.rs, changed_tests.rs, others); new: clockInvariants.ts |
| Rust `i5_breaks` | sim/src/track/wasm/polylines_tests.rs:131 | polylines_tests.rs:302, :966; mend_tests.rs:1130, :1458, :1481; edit_table_tests.rs:81, :106; offset_tests.rs:2970 |

## Deletes
- `drawnDirty` and its three uses; the `newLap || (drawnDirty && quiet())` branch in `sweepSome`.
- `checkDrawn`'s whole-map reads (`line_polylines()`, `stop_stand_points()`) and its walk of every line's drawn joins
  and kept rows.
- The stand loop's `Math.min` over every row of the line.

## What the player will see
Nothing: players never run the check (`INVARIANTS_ON` is dev builds, port 8800 and `?invariants=1`). On 8800 Anita
stops meeting a 5-6 s wait on the first click after a pause, or on any click about every 45 s while idle. An I5 pill
for an edited line shows about 2 s after she pauses instead of about 7 s. A break on an untouched line can take up to a
lap (about 45 s). Her diagnostics name the sweep as "invariants sweep". No player text, no changelog item.

## Not asked for
Nothing needs her answer. Idea, not in the build: if the builder's run shows opening ticks of 50 lines longer than a
named edit task in the same run, a follow-up could lower `OPEN_LINES`. The builder reports the figure and does not
change it.

## Edit time and derived state
- **Edit time ok.** Nothing runs on a player's edit or preview. On 8800 the work per tick is linear in its slice's
  lines (`line_polylines_in` and `stop_stands_in` take only the ids' pieces). Before, every lap and every quiet
  moment after an edit scanned the whole world, quadratic in long lines. `changedSince` unions at most 64 reads'
  ids. `invariant_lines` stays once a lap, as now.
- **Derived state: one number, `drawnRead`** (clockInvariants.ts): the row read whose changed lines I5 last took. It
  replaces the `drawnDirty` boolean and follows `lineLists`' `lineRailsRead`. It is put right by the null path (lap
  restarts). The queue was already there.

## Production files
- trainworld/app/src/workers/clockInvariants.ts#tick#sweepSome#checkDrawn#checkEditInvariants#drawnDirty
- trainworld/app/src/workers/railPolylines.ts#i5Breaks#linesDiffer
- trainworld/app/src/map/drawnJoins.ts#drawnJoinBreaks
- trainworld/sim/src/track/wasm/polylines_tests.rs#i5_breaks
- trainworld/notes/T-6767.md (the after figures)
- Overlap: no open tree (t5900, t6366, t6726, t6732, t6754, t6758, t6770) touches these files.

## Done command, tests, fixture
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`.
  A new "stands ... off its line" there is either a real break or a wrong reading of the piece rule. Stop and report it
  with the line, stop and piece; don't loosen the check.
- No WASM change, so no `agent_cargo.py wasm`. No new unit test: the real-save run tests the stand rule, and the game
  run tests the cadence.
- **One game run** (budget row "App logic"), on her save `C:\Users\anita\Downloads\trainsworld-north-america-day-792.save`,
  your own Vite: `play.mjs start <save> --cores 4 --query 'invariants=1&diagnostics=1'`.
  - Steps: the T-6767 steps (3 track segments, 2 tracks, Queens near -73.8, 40.7; a 2 s pause; the station tool on
    segment 2), then about 60 s idle, so one lap passes.
  - Download diagnostics as checks/t3385-diagnostics.mjs does, then `node trainworld/tools/diag_report.mjs <file>`.
  - Must show:
    - the station click's `queued` has no part over 1 s left unnamed (master: 5.08 s queued, 4.5 s unnamed in her
      diagnostics);
    - the ms of every "invariants sweep" task after the opening lap, listed in notes/T-6767.md;
    - no new I5 banners against `knownInvariants` at start.
  - **Stop rule:** an "invariants sweep" task after the opening lap that runs longer than the same run's
    `question blueprintQuote` (706-899 ms in T-6767's run) means a slice is still heavy. Stop and report the line ids
    of that tick.
  - Also report the longest opening-lap tick.
- `node trainworld/checks/gates.mjs --change fix`

## Estimate
- Similar finished work: T-6763 (App logic, edit-speed, Astra) 21 min; T-6762 (Astra, 123 added and 52 removed, with
  Rust tests) 43 min (notes/agent-tokens.jsonl, landings.jsonl).
- This one is about 60-80 lines changed, plus a Rust suite run and one heavy-save game run (load about 1-2 min, plus a
  60 s lap wait): **40-50 min, Astra.**

VERDICT: simplest
edit time ok
derived state: drawnRead (replaces drawnDirty)
visible: nothing for players; on 8800 no 5-6 s wait, pills about 2 s after a pause for edited lines, up to a lap for others

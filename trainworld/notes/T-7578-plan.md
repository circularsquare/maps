# T-7578: a line's number is used once

This was planned by reading only: nothing was built, run or changed. I have no write tool here, so this reply is the plan and there is no plan file.

## Context

Delete a line, draw a new one, and the new line takes the deleted line's number. Anything still held under that number then belongs to the wrong line.

**Recommendation: do this and drop the held fix.** The rule is that a line's number is never given to another line until the game is reopened. It is mostly a deletion of code, in one landing. The held fix repairs map widths only and has to guess, by name, color and stops, whether a line came back through undo. It is the smaller diff but the worse trade.

## Are numbers reused today?

Yes, at once. `alloc_line` (`sim/src/track/net/store.rs:434`) takes the last deleted number first. A delete puts its number there (`net/edit.rs:635`). This covers rail, bus, ferry, copy and paste. The stop count matters only for whether old figures happen to fit the new line.

| Held by number | What goes wrong |
|---|---|
| Map width (`map/demandViews.ts:80`) | The new line has the old line's width |
| Page riders, hover, line panel, profit view (`demandView.lines`) | The old line's figures until trips are calculated |
| Clock worker fares, rides, shares, points (`clockMoney.ts:133`, `:311`) | They can be booked under the new line until then |
| 30-day money chart, `lineDays` (`clockMoney.ts:366`) | Cleared only at the end of a game hour. If the new line comes first, it keeps the old days, **and they are saved** |
| Fare multiple, shape, hidden state | Reset for new and copied lines (`clock.worker.ts:793`), **but not for pasted ones**, which can inherit them |
| Place in the Lines tab (`line_rank`) | The new line takes the old one's place (`docs/track-and-service.md:1923`) |

Trips kept on disk go by a line's place in the network, not its number (`demandCache.ts:248`), so they are safe.

No other unique id exists: `LineInput.id` is the same number as text. A second id would have to be added to every table above.

## What depends on small numbers

- **Save format: nothing.** Saves write live lines only, numbered 0 to n (`save/encode.rs:69`).
- **Fixed-width limits:**
  - Street stop ids hold 1,048,576 line numbers (`bus.rs:156`).
  - Train profile numbers travel as 32-bit floats, exact up to about 98,600 lines (170 profiles a line).
  - The profile texture holds about 24,600 lines on the weakest allowed graphics card (2,048 rows).
- **Memory:** many tables have a row per number. The largest is the train profile table (`wasm/kept.rs:1118`), at 2.7 KB a line per copy, with several copies. I estimate 11-15 KB per deleted line, so 1,000 deletions cost about 15 MB and 5,000 about 70 MB, until the game is reopened. Full updates also copy about 2.7 MB per 1,000.
- **Time:** the loops I found grow in step with the highest number and skip dead lines.

That works for thousands and is cheap for the tens or hundreds a real session deletes. I would not add compaction.

## Undo, saves and copies

- **Undo a delete, or redo an add:** the line returns at its own number through `claim_line`, so what is held for it is right.
- **Undo an add, then draw:** the new line gets a higher number, and redo cannot collide with it.
- **Reopening, old saves, copies of a game:** numbers restart at 0 to n, as now. The load replaces the worker's per-line records and the page forgets held widths (`numberedAt`). The next number does not need saving.

## Steps

1. **Sim.**
   - `alloc_line` always adds a row.
   - `claim_line` only grows the table up to the id.
   - Remove `line_free`, its push, and `spare_line_ids` (no callers).
2. **Crash copy (`clockPanic.ts`): the one real cost.** After a panic, recent track and stop edits are made again by number, which is allowed only while numbers have no gap. A deleted line would now leave a gap until reopening, so every later edit would take a whole copy (3-20 ms, sometimes 74-99 ms on her Asia save). The copy already stores old number to new number (`lineIds`), so:
   - Drop the lines part of `save_keeps_ids`. Nodes and edges stay.
   - In `rebuildModel`, translate `op.line` through `lineIds` before each replay. Only `toggleStop`, `toggleStops` and `dropStop` carry a line, and no replayed edit creates or deletes one.
   - Run `renumberLineRecords` right after the copy opens, before the replay, so nothing is translated twice.
   - If `lineIds` is null, do not use the journal.
3. **Remove the repairs.**
   - Delete `newLineFare`.
   - Cut `newLineShape` down to giving a copy its source's shape.
   - Delete the `madeSymbols.delete` at `clockEdits.ts:746`.
   - Keep `goneLineFares`, which undo needs.
4. **Docs.** State the rule once in `architecture.md` (the crash copy text near line 680), and correct `track-and-service.md:1923`.
5. **Held fix.** Drop `DeletedLines`, its calls, tests and doc text. Keep only its New York scenario, for the game run.

## What could go wrong with a save

- **Normal saving:** low risk, since the bytes and numbering rules do not change. Records of deleted lines are already left out (`byLoadedId`).
- **Crash recovery:** the real risk. A wrong translation would replay a stop click on another line, and autosave would keep it.
- **Already saved damage:** money days inherited before this fix stay in that save. They age out of the chart in about 30 game days.

## Proof

**One Rust test** in `wasm/tests/line_tests.rs`:
- Add three lines, delete the middle one, add another: its number is new.
- Undo both: the deleted line is back at its own number.
- Add again: the number is new again.
- Save and reopen: numbers are 0 to n, with the same lines in the same order.

**Then:**
- Run the Rust suite and the typecheck. I found no test that expects a reused number, but only the suite proves it.
- One game run with two parts:
  - Delete New York's line W and draw a line on the same stops. It should be plain, with no riders or money until trips are calculated.
  - Delete an early line, click a stop on a later one, and force a panic with `debugPanic("afterEdit")` on the next edit. The stop should be on the right line.
- Run the save checks, since `save_keeps_ids` changes. No benchmark.

Changelog, as a fix: "A new line no longer starts with a deleted line's riders, money or width."

## Production files
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/store.rs#new#alloc_line#spare_line_ids#claim_line
- trainworld/sim/src/track/net/edit.rs#write_line_with_service
- trainworld/sim/src/track/net/service.rs
- trainworld/sim/src/track/wasm/saves.rs#save_keeps_ids
- trainworld/app/src/workers/clockPanic.ts#keep#rebuildModel
- trainworld/app/src/workers/clockEdits.ts#newLineShape
- trainworld/app/src/workers/clockFares.ts#newLineFare#tidyLineFares
- trainworld/app/src/workers/clock.worker.ts#handleEdit

Benchmark runs: 0. Minutes of game checks: 0.

On the held fix: VERDICT: FAIL - redo simpler: a line's number is used once until the game is reopened, so nothing held by number can belong to another line.

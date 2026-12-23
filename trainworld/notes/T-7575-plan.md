# T-7575 plan: a stop click never pays for the click before it

Written 12-23 by a read-only planner. Nothing was built, run or timed. Seconds come from notes/T-7575.md and notes/T-7571.md; everything marked "est." is read off the code. Build it after 0.5.1 is out. Paths are under `trainworld/` until the Production files block.

## Context
Eight stop clicks 0.4 s apart on the big Asahikawa save took 0.25 to 6.1 s each. There are three separate causes:

| Clicks | Lost | Cause |
|---|---|---|
| 3 | 2.2-2.7 s each | the click's own answer read back 116-137 lines (`sTake`) |
| 2 | 5.6 and 1.7 s | the 5 s hold limit made the click finish the whole follow-up first (`forced:due`) |
| 3 | 0.4-0.8 s | the click landed inside one piece of train work that can't be interrupted |

Landing 1 removes the first cause and Landing 2 most of the second. The third stays: it fits in about a second.

## Why 116-137 lines change after one click
- **They really do change.** Lines sharing track with the clicked one get new rates, holds, round trips, stop times and run profiles. `line_stamp` (`sim/src/track/wasm/touched.rs:101-214`) already drops lines where nothing moved.
- **Nothing on screen needs them at once.** The train work doesn't change those lines' stops, path or drawn place. Their figures and train tables matter only when the new trips arrive, in the follow-up's last state.
- **Much of the reading is wasted.** The next click often puts half-finished train work back and starts it again, so those figures are about to be replaced.
- **A looser stamp is not the fix.** Trips and train tables must match exactly.

**Needed before the clicked line can be drawn:** its own row (stops, path, name), the track and stations the edit touched, and the money.

**Can wait:** every other line's figures and tables, the network drawing, trips and boarding.

## The simplest model
**Rule: while train work is owed, a rows-only state reads only the lines that edits themselves changed. Every other noted line stays noted, and the next full state reads it.**

Regions already follow this rule: a focused read does its own regions and leaves the rest dirty for the next read (`app/src/workers/stateRows.ts:19-20`). This extends it to lines. It adds no stage, timer or queue, and one short list.

| Model | Deletes | Verdict |
|---|---|---|
| **A. Read the edited lines, leave the rest noted** | about 130 line reads and posted rows per click | **Chosen** |
| B. A new click puts the old train work back before anything reads it | `put_back_run` | Rejected. It needs a capacity snapshot per run on every save, and still pays when the earlier work had finished but wasn't read. |
| C. Hold train work until the clicks rest | most rejoining of owed work | Rejected. It brings back the hold T-4463 removed, and goes against Anita's 12-16 decision (`DECISIONS.md:552`). |

## Landing 1: the click reads only its own lines

**Sim**
1. Keep a small list beside `Service.changed` (`sim/src/track/service.rs:919-969`) of lines changed by edits. Fill it in `TrackWorld::note_lines` (`world/history.rs:1866-1872`), the one place applied edits and undos note their own lines. Trials don't pass through it.
2. Don't use `Owed.der.lines` instead. An earlier station click may have split track under a line whose row is still unread, and its old path would name track that is gone.
3. Add a take for just those lines: stamp them, keep their stamps, and remove them from `changed` and the new list. The full take clears both.
4. Don't split `changed` itself: `touched_since` (`service/eras.rs:239-251`) reads it by position.
5. If everything is noted (a load, a repricing), or no train work is owed, read everything as today.

**Worker**
1. `StateRows.begin` (`stateRows.ts:315-437`) uses the new take only for rows-only states with work owed. States with phases always read everything, because `stateRowsPhases.ts:63` checks its tables against them.
2. A line left behind keeps its whole previous row. `lines()` (859-939) must skip its raw comparison, or the row would be half old and half new.
3. New lines, and lines whose ok, running or active flag flipped, are read now.
4. Remember the left lines, so the next full read makes their own calls even if their stamp is the same.
5. `checkRows` (`clockPost.ts:363`) skips left lines in a rows state, and still compares every line in a full one.
6. `movedPaths` (`clockPatchLines.ts:59-62`) calls `peek_changed_lines`, which stamps every noted line. It must stamp only the return-stop lines it asks about, or a station click after a stop click pays the same cost there.

**What a player sees:** quick stop clicks no longer stall for 2-3 s reading other lines. During a run of clicks, other lines' figures stay as they were until the follow-up finishes.

**Estimate:** 90-110 builder minutes. Nearest finished: T-7237, 71 minutes, sim only (+153/-79). This one adds the worker side.

## Landing 2: the hold limit
`due` (`clock.worker.ts:443-455`) makes a click finish the follow-up first. It has two reasons:
- **T-3803:** quick clicks for ever would never get their network. This is the flat 5 s, `HOLD_MS` in `clockFollowUp.ts:39`. **No longer worth its cost.** The follow-up now runs in pieces between clicks, and any pause finishes it.
- **T-4352:** the page holds trips only for this game hour and the next, so at a fast clock trains vanish. This is the half-game-hour limit in `holdLimitMs` (`clockFollowUpOrder.ts:116`). **Still needed.** The `EPOCH_OVERDUE_S` flush can't replace it, because it comes after the trips have run out.

**Change:** delete `HOLD_MS` and the `maxMs` parameter. The limit is then half a game hour.

| Clock | Now | After |
|---|---|---|
| Paused | 5 s | none |
| 1x | 5 s | 30 s |
| 4x | 5 s | 7.5 s |
| 16x | 1.9 s | 1.9 s |

**What a player sees:** at 1x and 4x, a normal burst of clicks no longer hits a 2-6 s stall. The cost is that during a long unbroken run of clicks, the redrawn network, new trips and autosave wait for a pause or this limit. Paused, they wait for a pause however long that is.

**Not fixed:** at 16x a click can still pay for the follow-up. The alternative there is trains vanishing.

**Estimate:** 30-40 builder minutes. Nearest finished: T-7335, 39 minutes, though a larger change. The landings are independent, but do Landing 1 first.

## What must stay right
- **Undo:** it notes its lines through `note_lines`, so they are read at once. An undo that takes the click back with nothing owed reads everything, as today.
- **A click on another line:** that line is noted by its own edit and read. The first line keeps the row it already got.
- **Two clicks before any rows are read:** both lines are on the list, so one rows state reads both.
- **Money:** cash comes from the model, and kept money has its own list (`kept_changed`). Neither changes.
- **Train counts:** a left line shows its last whole figures, never half-settled ones.
- **A save in the middle:** it is written from the model after `settleOwedNow`, not from rows. Autosave still waits for owed work (`clock.worker.ts:526`).
- **The clock's own trains:** trips still go only with the full state. Rows states carry no phases or trips.
- **Small saves:** when the click finishes all its train work itself, nothing is owed and the read is today's. Otherwise it reads the same lines or fewer. The only addition is a push to a short list.

## Proof, by counting work
1. **`checks/lib/edit-steps.mjs`, run by `edit-work.mjs`, on NYC.** Today's `busy-stop` case reads everything between clicks, so it can't see this problem. Add one: click, finish the train work without reading, click again, read rows only.
   - Count lines stamped, read and left. Expect the clicked line plus any flag flips; before the change it is every sharing line.
   - A full read afterwards must cover all the left lines.
   - No other case may show more work than master.
2. **`sim/src/track/wasm/changed_tests.rs`:** the short take returns only edited lines and leaves the rest noted. Cover undo, two edited lines, a station split before the click, and everything noted.
3. **`checks/incremental-state-rows.mjs`:** extend the focus case (327-338) to leave lines behind, then match a full read field for field. Include a left line whose stamp returns to its old value.
4. **`checks/t5495-clock-msg-table.mjs:184-247`:** new `holdLimitMs` values, and the pattern it expects on the `due` line.
5. **One game run per landing** with `artifacts/trainworld/scratch/t7575/clicks.js`, line 94, reading `client.editLog`. After Landing 1, `nLines` is about 1 per click. After Landing 2, there is no `forced:due` at 1x or 4x within the limit.

**Stop and ask if** a left line's row differs from a full read afterwards, or if anything outside the full state turns out to need a left line's new figures.

## What this does not fix
- **The unsplit piece ("settle: rates and departures").** A click landing in it waits 0.4-0.8 s plus its own 0.2-0.3 s, so about a second. Splitting it would add a stage for little gain.
- **The full state's own read of about 130 lines.** A click can land in that too, and nobody has measured it as one piece. If the game run shows clicks well over a second there, file it with the number.
- **Heavy lines.** Line 29's own edit costs 1.3-1.5 s and line 31's 0.7 s (T-7571), before any queueing. Line 29 stays above a second.

## Docs
- `docs/architecture.md:154-187`: the rows state leaves other lines for the full state (Landing 1). Replace "an edit 5 s after the follow-up's first" and the matching sentence at 169-170 (Landing 2).
- `DECISIONS.md`: one line for the hold limit, once Anita has answered.

## Production files
Landing 1
- C:\Users\anita\projects\maps\trainworld\sim\src\track\service.rs
- C:\Users\anita\projects\maps\trainworld\sim\src\track\world\history.rs
- C:\Users\anita\projects\maps\trainworld\sim\src\track\wasm\snapshot.rs
- C:\Users\anita\projects\maps\trainworld\sim\src\track\wasm\touched.rs
- C:\Users\anita\projects\maps\trainworld\app\src\workers\stateRows.ts
- C:\Users\anita\projects\maps\trainworld\app\src\workers\clockMain.ts
- C:\Users\anita\projects\maps\trainworld\app\src\workers\clockPatchLines.ts
- C:\Users\anita\projects\maps\trainworld\app\src\workers\clockPost.ts

Landing 2
- C:\Users\anita\projects\maps\trainworld\app\src\workers\clockFollowUpOrder.ts
- C:\Users\anita\projects\maps\trainworld\app\src\workers\clockFollowUp.ts
- C:\Users\anita\projects\maps\trainworld\app\src\workers\clock.worker.ts

## For Anita (to relay)
Questions
- During a long run of quick stop clicks, may the redrawn network, new trips and autosave wait for a pause, or up to 30 s at 1x and 7.5 s at 4x? Today they come every 5 s and stall a click for 2-6 s. I'd let them wait. Only Landing 2 needs this answer.

VERDICT: PASS - simplest: a click reads only the lines edits changed, and the rest wait for the full state

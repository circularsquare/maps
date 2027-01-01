# T-8294: a new line on a busy track shows at the click

After 0.6. Build on T-8637's tree (`line_fast_share`, `clockEdits.ts`). Line numbers are that tree's. Settled by reading; nothing was run for it. Its own two steps land apart, each whole.

**What a player sees.** On a big save, New line in the inspector of a track that trains run on does nothing for 5 to 7 s (26,785M instructions before the answer on the big save, 303M on typical, `artifacts/trainworld/scratch/t8292p/busy-*.json`).
The Lines tab's New line starts empty and is quick (808M). Almost all of the wait is the trains of every line sharing the track; the route itself is about 20M.

**The rule.** Making a line is a stop edit like any other: it answers at the click, and its trains are worked out and bought after. Everything the line starts with is part of that one edit, so nothing is refused alone.
Cash may go below zero for it (Anita 12-20, asks-log a-2026-12-20-23).

**In those seconds** the player has the line tool, the name box, the line in the list and, with step 1, the line on the map in its colour. The line's panel leaves its figures out (status "owed", `LineInspector.tsx:656`, as after any
stop click; it doesn't show a length of 0), and its bullet is dimmed. Then the trains and figures come in.

## Step 1: a line is drawn from its route while its trains are worked out (app only)
The path the click found is already in the line's row (`heavy.path`), but the map skips every row that isn't `ok`, and a line with no services yet isn't. The same happens today to an empty line's second stop, so this step helps alone.
- `clockPatchLines.ts`, beside `lineStatus`: `drawnLine(l)`: `l.ok`, or a rail line with a path whose status is "owed". Broken and stopless lines stay out.
- Use it for `l.ok` in `map/networkLines.ts:62, 129, 130, 996` and `map/networkMarks.ts:548`. Leave every other `ok` test alone: trips, money, schematic and bays wait for the trains.
- `strokeFlags` gets faded from `!l.running` (`networkLines.ts:989` and the row form). An owed line is faded only if a piece of its path isn't built, or it would be drawn as planned and then change.
- `stateRowsParts.ts:729`, `readHeavy`: the way back is read only when `ok`; read it for an owed line with a path too (`line_back_path` comes from the network).
**Tests:** `clockPatchLines.test.ts` for `drawnLine`; in `stateRows.test.ts`, beside "a line owed its timetable keeps its way back", a new line's second stop, owed: path and way back in the row. One game look: new line, two stops, big save.

## Step 2: New line answers first
**Cause.** `wasm/lines.rs:104`: a new id goes as `EditKind::Priced`, so through `commit` (`crossovers.rs:312`, `platforms.rs:1319`), which works out the trains first. After it the app sends up to three joined edits (type, weekend share,
default headways), each a whole edit that checks the cash and is dropped without a word when short.

**Sim.** Rename `set_line_with_trains` to `add_line` and give it what `copy_line` (`lines.rs:277`) already takes in one answered edit:
- `headways: Option<Vec<u32>>` and `weekend: Option<u32>`, set in the `LineData` as `copy_line` does (`placed_headways` over `game_periods()` rows, `auto` and `x.auto`, `weekend_share`), but keep `trains`. Only for a line with two stops or more:
  an empty line gets its headways at its first stops, as today. The weekend share goes on both.
- `auto_fast: bool` and `fast_headways`: where the network has high-speed track, run the same line in `self.dry(false, ..)`, read `line_fast_share` inside it, and over 0.5 make the line with `pick: HighSpeed` and `fast_headways`.
  Don't make it and take it back: a new line's inverse sets rates (`history.rs:144`), so `take_back` would finish and pay all the train work first.
- Kind: always `EditKind::Add`. Correct the comment on `EditKind` (`crossovers.rs:829`). The other Priced uses stay.

**App.** `clockEdits.ts`, `addLine`: one call, returning `{ r, line: id }` as `copyLine` does; the trains are booked when settled. `joinAfter` and the two joined edits go from this case, and `withKindHeadways` returns early for every op without a
line. `tram` picks the tram or train headways; high-speed ones go in `fast_headways` (`headwaysFor`). Buses and ferries keep their own way: they are paid for on Construct.
`editTraits.ts`: `addLine` also gets `lineStops: true`, as `lineOneWay` has, which sends its route before the trains (`clockFollowUp.ts:141`). An empty line must stay as quick as now: `answerAt` (`clockFollowUpOrder.ts:178`) tests `named`
before `lineStops`, and `stopsFirst` (`clock.worker.ts:784`) leaves named edits out.

**The tests' 600 calls stay as they are.** `wasm/tests/util.rs` already has an `impl TrackApi` for tests. Put `set_line_with_trains` there, same arguments: for a new id outside a dry run, `pay_owed()`, `add_line(..)` with no extras, `settle_owed()`, then
drop what that settle put in `trains_bought`, `bought_fleets` and `settled_running`, which the old way never filled. For an existing id or in a dry run, just `add_line`. So the tests also run the path players use.
By reading, left to change by hand:
- 2 tests in `stop_edit_tests.rs` (about 813 and 895) use a new line refused for money. Move both to an edit that still checks cash (`set_line_one_way`). These are the only changed expected results approved; report any other.
- 22 calls outside the Rust tests, in 10 files: `bin/edit_fuzz.rs`, `bin/frontier.rs`, `real_join.rs`, `real_finish.rs`, `checks/t4153-net.mjs`, `checks/incremental-state-rows.mjs`, `checks/lib/edit-steps.mjs`, `stateRows.test.ts`, `realJoin.test.ts`, and the app's own.
  Each settles after. `edit-steps` also runs older WASM: use `a.add_line ?? a.set_line_with_trains`, and count answer and settle together there or its new-line row stops comparing.

**New tests,** in `wasm/tests/answer_tests.rs` beside `t6567_line_delete_and_new_are_answered`: `add_line` with headways and weekend, answered then settled, against the same with `set_answer_first(false)`: same save, cash, fleet, one undo. Short of cash:
made, settings kept, cash below zero once settled. High-speed track: the type and `fast_headways`, and no ordinary cars bought. Undo while owed, then redo: same save as on the whole path. `answerAt` for an empty and a stopped new line.

**Undo while owed is right but not quick.** For the reason above it finishes the train work, then undoes, so it waits for the rest of the 5 to 7 s. (T-8294-check.md says it takes the line back at once: not so, `put_back.rs:107`.) Leave it.
**The next stop click waits too,** as today: `withAutoFast` settles what is owed before every click on a new line. Not in this task; it needs its own (reported 1-1).

**Other cases:** a tram track; ends that can't be joined (falls back to an empty line, as today); a planned track (no trains, faded); auto-crossovers on and off.
**Checks, each step:** module tests, `check`, WASM, gates. Step 2 also `edit-work.mjs <tree> --saves typical` once, `busy.mjs big` once (rename its call), and the game look again with a stop click and an undo straight after.
Docs, step 2: `track-and-service.md` about 2929 (making a line is never refused for money), `DECISIONS.md` (her 12-20 answer; Construct still checks cash), `architecture.md` "Order of answers". Changelog: one line, at step 2. Opus reviews both.
Construct is not in this task: only about a fifth of its 0.7 to 1.1 s on the busiest track is train work.

## Production files
Step 1 (after 0.6):
- trainworld/app/src/workers/clockPatchLines.ts, trainworld/app/src/workers/stateRowsParts.ts, trainworld/app/src/map/networkMarks.ts: small each
- trainworld/app/src/map/networkLines.ts: small

Step 2 (after 0.6):
- trainworld/sim/src/track/wasm/lines.rs: medium
- trainworld/sim/src/track/wasm/crossovers.rs: small (a comment)
- trainworld/sim/src/real_join.rs, trainworld/sim/src/real_finish.rs, trainworld/sim/src/bin/edit_fuzz.rs, trainworld/sim/src/bin/frontier.rs: small each (the call)
- trainworld/app/src/workers/clockEdits.ts: medium
- trainworld/app/src/workers/editTraits.ts, trainworld/app/src/workers/clockFollowUpOrder.ts, trainworld/app/src/workers/clock.worker.ts: small each

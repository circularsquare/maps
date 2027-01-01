# T-8294: a new line on a busy track shows at the click

After 0.6. Build on T-8637's tree (`line_fast_share`, `clockEdits.ts`). Line numbers are that tree's. Settled by reading, nothing run. Its two steps land apart, each whole.

**What a player sees.** On a big save, New line in the inspector of a track that trains run on does nothing for 5 to 7 s (26,785M instructions before the answer on the big save, 303M on typical, `artifacts/trainworld/scratch/t8292p/busy-*.json`).
The Lines tab's New line starts empty and is quick (808M). Almost all of the wait is the trains of every line sharing the track; the route itself is about 20M.

**The rule.** Making a line is a stop edit like any other: it answers at the click, and its trains are worked out and bought after. Everything the line starts with is part of that one edit, so nothing is refused alone. Cash may go below zero for it (Anita 12-20, asks-log a-2026-12-20-23).

**In those seconds** the player has the line tool, the name box, the line in the list and, with step 1, the line on the map in its colour. The line's panel leaves its figures out (status "owed", `LineInspector.tsx:656`, as after any
stop click; it doesn't show a length of 0), and its bullet is dimmed. Then the trains and figures come in.

## Step 1: a line is drawn from its route while its trains are worked out (app only)
The path the click found is already in the line's row (`heavy.path`), but the map skips every row that isn't `ok`, and a line with no services yet isn't. The same happens today to an empty line's second stop, so this step helps alone.
- `clockPatchLines.ts`, beside `lineStatus`: `drawnLine(l)`: `l.ok`, or a rail line with a path whose status is "owed". Use it for `l.ok` in `map/networkLines.ts:62, 129, 130, 996`. Every other `ok` test stays: trips, money, schematic, bays
  and the path table (`networkMarks.ts:548`, read only for trains) wait for the trains. So `readHeavy` needs no change either: a line is drawn from `path` alone until then.
- Fading is one value, worked out once per line: an `ok` line is faded when it isn't running, an owed one only when a piece of its path isn't built. `strokeFlags` gets it (`:989` and the row form), and the kept strokes (`:1005`, `:1011`) store and
  compare it in place of `running`. Otherwise an owed line that settles to "not running" keeps its solid look.
- Samples only for `l.ok` (`:1066-1074`: both `runSamples` and `rowWays`). `tablesForRuns` gives an owed line no entry, and a new line's id can be past the table's end, so today's code would store undefined there.
- `map/aheadShow.ts:15`: "owed" counts as running, so the strokes drawn ahead of the network don't fade and then turn solid.
**Can a line stay owed for ever?** By reading, no. Each way `rail_line` and `build_run` give up (no way back, runs that don't meet, a piece gone, stops or turns off the path) is also refused by `check_line`, which marks the line broken; a broken line
is not drawn, and its panel says so. So the app gets no case for it: a line with a route runs, is planned or is broken. Step 2 holds the sim to that.
**Tests:** `clockPatchLines.test.ts` for `drawnLine`; a network test: an owed new line past the line table is drawn solid with no samples, then fades when it settles to "not running"; in `stateRows.test.ts`, a new line's second stop, owed: its path is in the row. One game look: new line, two stops, big save.

## Step 2: New line answers first
**Cause.** `wasm/lines.rs:104`: a new id goes as `EditKind::Priced`, so through `commit` (`crossovers.rs:312`, `platforms.rs:1319`), which works out the trains first. After it the app sends up to three joined edits (type, weekend share,
default headways), each a whole edit that checks the cash and is dropped without a word when short.

**Sim.** Rename `set_line_with_trains` to `add_line` and give it what `copy_line` (`lines.rs:277`) already takes in one answered edit:
- `headways: Option<Vec<u32>>` and `weekend: Option<u32>`, set in the `LineData` as `copy_line` does (`placed_headways` over `game_periods()` rows, `auto` and `x.auto`, `weekend_share`), but keep `trains`. Only for a line with two stops or more:
  an empty line gets its headways at its first stops, as today. The weekend share goes on both.
- `auto_fast: bool` and `fast_headways`: where the network has high-speed track, run the same line in `self.dry(false, ..)`, read `line_fast_share` inside it, and over 0.5 make the line with `pick: HighSpeed` and `fast_headways`. Skip this when already in a dry run (`self.dry.is_some()`): trials don't nest (`edits.rs:1588`).
  Don't make it and take it back: a new line's inverse sets rates (`history.rs:144`), so `take_back` would finish and pay all the train work first.
- Kind: always `EditKind::Add`. Correct the comment on `EditKind` (`crossovers.rs:829`). The other Priced uses stay.
- `run_answered` with `answer_first` off (`edits.rs:188`, only tests turn it off) still refuses when short of cash, unlike the whole path a player can fall back to. Wrap it in `self.unrefused` too, so both ways of a comparison follow one rule.
- A line is broken or has a service: `test_lines_clean` (`invariants_tests.rs:44`) and the fuzzer's `reads` with nothing owed (`edit_fuzz.rs:494`) assert that a live rail line with a path and not broken is `ok`. If that fails, mend `check_line`.

**App.** `clockEdits.ts`, `addLine`: one call, returning `{ r, line: id }` as `copyLine` does; the trains are booked when settled. `joinAfter` and the two joined edits go from this case, and `withKindHeadways` returns early for every op without a
line. `tram` picks the tram or train headways; high-speed ones go in `fast_headways` (`headwaysFor`). Buses and ferries keep their own way: they are paid for on Construct.
`editTraits.ts`: `addLine` also gets `lineStops: true`, as `lineOneWay` has, which sends its route before the trains (`clockFollowUp.ts:141`). An empty line must stay as quick as now: `answerAt` (`clockFollowUpOrder.ts:178`) tests `named`
before `lineStops`, and `stopsFirst` (`clock.worker.ts:784`) leaves named edits out.

**The tests' 600 calls stay as they are.** `wasm/tests/util.rs` already has an `impl TrackApi` for tests. Put `set_line_with_trains` there, same arguments: for a new id outside a dry run, `pay_owed()`, `add_line(..)` with no extras, `settle_owed()`, then
drop what that settle put in `trains_bought`, `bought_fleets` and `settled_running`, which the old way never filled. For an existing id or in a dry run, just `add_line`. So the tests also run the path players use.
By reading, left to change by hand:
- 2 tests in `stop_edit_tests.rs` (about 813 and 895) use a new line refused for money. Move both to an edit that still checks cash (`set_line_one_way`). These are the only changed expected results approved; report any other.
- 22 calls outside the Rust tests, in 10 files. **Left unsettled, or they never see the new state:** `edit_fuzz.rs:381` (its loop reads while owed, settles, reads again), `incremental-state-rows.mjs:244` (its loop compares as it is) and `:431` (add a compare before its `settle()`),
  `edit-steps.mjs:366` (`syncState` patches first, then settles; it also runs older WASM, so `a.add_line ?? a.set_line_with_trains`), and a new `stateRows.test.ts` case: `add_line`, owed, `movedPaths` gives the line as new with its path.
  The rest settle after: `bin/frontier`, `real_join`, `real_finish`, `t4153-net`, `realJoin.test`, the older `stateRows.test` calls and `edit-steps.mjs:353`.

**New tests,** in `wasm/tests/answer_tests.rs` beside `t6567_line_delete_and_new_are_answered`: `add_line` with headways and weekend, answered then settled, against the same with `set_answer_first(false)`: same save, cash, fleet, one undo. Short of cash:
made, settings kept, cash below zero once settled. High-speed track: the type and `fast_headways`, and no ordinary cars bought. Undo while owed, then redo: same save as on the whole path. `answerAt` for an empty and a stopped new line.
A tram track; ends that can't be joined (falls back to an empty line, as today); a planned track (no trains, faded); auto-crossovers on and off.
**Undo while owed is right but not quick.** For the reason above it finishes the train work, then undoes, so it waits for the rest of the 5 to 7 s. Leave it. **Autosave:** trains bought at settling don't bring one on, as after any stop click today
(`clock.worker.ts:839`); a save made meanwhile settles first, so nothing is lost from it. **The next stop click waits too,** as today (`withAutoFast` settles first): its own task, reported 1-1.

**Checks, each step:** module tests, `check`, WASM, gates. Step 2 also `edit-work.mjs <tree> --saves typical` once, `busy.mjs big` once (rename its call), and the game look again with a stop click and an undo straight after.
Docs, step 2: `track-and-service.md` about 2929 (making a line is never refused for money), `DECISIONS.md` (her 12-20 answer; Construct still checks cash), `architecture.md` "Order of answers". Changelog: one line, at step 2. Opus reviews both. Construct is out: about a fifth of its wait is train work.

## Production files
Landing 1, step 1 (after 0.6):
- trainworld/app/src/map/networkLines.ts: small
- trainworld/app/src/workers/clockPatchLines.ts: small
- trainworld/app/src/map/aheadShow.ts: small

## What landing 2 touches (step 2, after 0.6; the list above becomes this one when landing 1 is in)
- trainworld/sim/src/track/wasm/lines.rs: medium
- trainworld/sim/src/track/wasm/crossovers.rs (a comment), trainworld/sim/src/track/wasm/edits.rs: small each
- trainworld/sim/src/real_join.rs, trainworld/sim/src/real_finish.rs, trainworld/sim/src/bin/edit_fuzz.rs, trainworld/sim/src/bin/frontier.rs: small each (the call)
- trainworld/app/src/workers/clockEdits.ts: medium
- trainworld/app/src/workers/editTraits.ts, trainworld/app/src/workers/clockFollowUpOrder.ts, trainworld/app/src/workers/clock.worker.ts: small each

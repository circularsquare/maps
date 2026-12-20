# T-7213 plan: a train move past midnight is refused

**Call made mid-build, 12-20 02:49 (orchestrator, to t7213):** Orchestrator call on your stop: the code is right (the move limit is the tightest of its bounds, so Close at 38 s before midnight correctly wins over Midnight there). The fixture is what's wrong for this test: day 3's first departure sits 93 s after midnight, closer than the line's occupancy gap. Change only the test's setup (headway or the line's first departure, or which departure you walk) so midnight is the binding bound for the train you move, keep the assertion that the refusal is Why::Midnight, and say in your report what you changed. Then run your full tests (agent_cargo.py test), npm run check, gates.mjs --change fix, and report. As always: ask before changing any expected result, loosening a check or changing a rule.

Written against master 3e9921a6c (T-7151 landed as a4676e7bf). Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing here was run. This does what she asked (her 12-19, a-2026-12-19-50: "sure we can juts
refuse for now"). No goal in GOALS.md is touched: Track 4 and Track 9 list refusals for drawing track and placing
stations, and a train move is neither.

## Simplest model and invariant
- **Invariant: a moved train leaves on the local day of its pattern departure.** Its move's total keeps
  `base + total` from that day's local midnight up to, not reaching, the next one.
- Why this is the stored-once model:
  - A move is already stored against one kind of day (`Move::row`, from `Lattice::row_at(dep)`, the local calendar day
    of the pattern departure), and `moves::secs` runs it only on that day's departures.
  - The bug is the run time leaving the day its move is stored under: Friday's list draws a train at 0:10 Saturday,
    and Saturday's own trains (and the gap pass, which works a day at a time) never see it.
  - One more limit in `move_range` makes the two agree. Nothing is derived and repaired.
- **It comes for free in three places**, since they already go through `move_range`:
  - timed partners (`group` takes the tightest range of the group);
  - stored moves (`clamp_moves` clamps to `raw_lo`/`raw_hi`, T-4547). So a move saved before this fix, or one that a
    later pattern edit pushes across midnight, runs up to the last moment before midnight. Its stored seconds stay as
    they are, as with any limit that changes;
  - Reset (`reset_moves_op`).
- **Why nothing simpler works:**
  - Checking only in `move_op` would miss stored moves and pattern edits.
  - The other fix, running the train on the next day and spacing that day's trains against it, needs the move keyed
    to the next day's kind and spacing across two days' lists. She said no to that for now.
- **Exact-mode lines** (`daily_of`) are out of scope and unchanged. A list time is a time of its own day: 23:45 plus
  25 min wraps to 0:10 on the same day's list, and never runs on the next day. See "Not asked for".
- **Track rules: 0 rows added, 0 removed.** This is a timetable rule. docs/track-rules.md has no timetable rows; the
  rule lives in docs/track-and-service.md "Moved trains".

## Changes
- **move_train.rs**
  - `Why`: a new unit variant, `Midnight`, documented as "the move would leave its own local day".
  - `move_range`:
    - Work out the local day of `me.dep` with `ls.shift`, the same floor that `Lattice::row_at` uses. The lattice's
      shift is `ls.shift` (lattice.rs `Service::lattice`).
    - After rule 2 and **before** `raw_lo`/`raw_hi` are taken, cap `hi` at the next midnight minus `MIN_STEP_S`, minus
      `base`. Raise `lo` to that day's midnight minus `base`. Each one sets its `Why::Midnight` only where it is
      tighter, as rules 1 and 2 do.
    - Putting it before `raw` is what lets `clamp_moves` hold the invariant through pattern edits and old saves.
  - Module doc: add "4. it stays on its own local day" under the list of rules.
- **wasm/schedule.rs `move_refusal`**: a `Why::Midnight` arm giving `("Midnight", "", "")`. The match is exhaustive,
  so the compiler names this place. Add `Midnight` to the doc comment's list of reasons.
- **trainworld/app/src/game/trainMove.ts**: add `"Midnight"` to the why list.
  - Refactor (welcome, no question): make the list one `as const` array and derive both `WHYS` and `MoveLimit["why"]`
    from it. Today it is two hand-synced copies.
- **trainworld/app/src/ui/inspector/TrainMove.tsx `limitText`**: a `"Midnight"` case returning `t("trainMove.midnight")`.
  The exhaustive switch makes the typecheck name it.
- **i18n**: add `trainMove.midnight` to messages/en.json, and a note for it to context.json. The other languages come
  in the usual translation batch.
- **Docs**
  - docs/track-and-service.md "Moved trains", the Range sentence: add "and stays on its own local day (never past the
    next midnight or before the last)". Add Midnight to the `Why` list.
  - docs/ui-panels.md, the timetable hover list:
    - add "Can't move past midnight";
    - fix the stale "30 min at most" to "12 h at most" (T-7151 changed the string, and this line was left behind).
  - wiki/scheduling.md "Moving one train": add the sentence "A train can't be moved past midnight." Then run
    `venv/Scripts/python.exe trainworld/tools/wiki_build.py` for wiki/read/.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Why` | move_train.rs:33 (def), :115-157, :256-267, :283; wasm/schedule.rs:196-207 (`move_refusal`, exhaustive); move_train/tests.rs:62-108, :410-467; gap_pass_tests.rs:114; wasm/move_tests.rs:66-79, :253-261 | move_train.rs |
| `Range` lo/hi/raw | move_train.rs:160-168 (made), :258-263 (`move_op` group), :337 (`reset_moves_op`, `.now`), :394 (`clamped`); wasm/schedule.rs:177 (`train_partners`); timing/tests.rs:528, :540; gap_pass_tests.rs:105, :110; wasm/move_tests.rs:247; daily.rs:661 | move_train.rs `move_range` |
| `TrainMove:<why>:...` string | wasm/schedule.rs:208 (made); app/src/workers/clockEdits.ts:557; app/src/game/trainMove.ts:19, :22, :24-28 (`moveLimitOf`), :59; app/src/ui/inspector/TrainMove.tsx:21-35 (`limitText`) | schedule.rs `move_refusal`, trainMove.ts on the app side |

None of the existing tests picks a train within reach of midnight: they pick 8:00-11:00, 4:00-20:00 and 6:00-14:00
windows. So their limits are unchanged.

## Deletes
- docs/ui-panels.md: the stale "30 min at most" in the hover list goes (replaced by "12 h at most").
- trainMove.ts: the second hand-kept copy of the why list goes (folded into one array).
- No code path, switch or probe goes. `Why::Far` and `MAX_MOVE_S` stay: a train at 0:30 could otherwise move about 23 h
  in its own day, and a move key matches round the clock, so 12 h is still the real cap.

## What the player will see
- In the schedule window, moving a train later stops just before midnight. Moving one earlier stops at midnight.
- The arrow knocks there, and its hover says "Can't move past midnight".
- A train that someone already moved past midnight in a saved game now runs just before midnight on its own day, and
  the next day's trains no longer meet it. Moving it back works as before.
- Nothing else changes.

## Player text
- `trainMove.midnight` (new): "Can't move past midnight". It is the arrow's hover at the limit, both ways.
- context.json note: "Hover on an arrow moving a train in the timetable, at its limit: a moved train stays on its own
  day, so it can't be moved across midnight either way."
- Changelog, one raw item (area schedule, `--fix`): "A train moved past midnight no longer runs on the next day: moves
  now stop at midnight."

## Not asked for
- The game's own shifts (the 90 s gap, and Space trains evenly) can still push a train up to 30 min across midnight.
  This is the same bug in a smaller form, in gap_pass.rs `Model::range`.
  - Should they get the same day limit? That changes trips on lines with trains near midnight, so it would be its own
    task.
  - It fits T-7212, which widens Space trains evenly to hours and makes crossing midnight likelier.
- Exact-mode lines: should a 23:45 moved 25 min later be refused too? Today it wraps to 0:10 on the same day's list.
  I'd keep the wrap, since typing "0:10" into an exact train's time is a real use.
- Idea for later: the other answer to her question. A move past midnight could run on the next day, stored under that
  day's kind, with that day's trains keeping clear of it. Only if refusing turns out to bother players.

## Edit time
No whole-world scan, cache skip or whole-save work. `move_range` gains a floor and two comparisons. `clamp_moves`
calls it once per stored move per edit, as today.

## Derived state
None. The limit is worked out from the pattern departure and the line's shift on each call.

## Production files
- trainworld/sim/src/track/move_train.rs#Why#move_range
- trainworld/sim/src/track/move_train/tests.rs#a_train_stops_at_midnight#a_stored_move_past_midnight_runs_before_it
- trainworld/sim/src/track/wasm/schedule.rs#move_refusal
- trainworld/app/src/game/trainMove.ts#MoveLimit#WHYS
- trainworld/app/src/ui/inspector/TrainMove.tsx#limitText
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md, trainworld/docs/ui-panels.md, trainworld/wiki/scheduling.md (and wiki/read/ by wiki_build.py)

## Tests and done
Fixture: `a_train_with_hours_of_slack_moves_hours`'s setup in move_train/tests.rs. That is `corridor(3)`, count line
`c` removed, and `set_headway(h, [0.25; 3])`, so trains leave every 4 h and leave service between trips.
- `a_train_stops_at_midnight`
  - Take run 0's last departure of local day 2, using the line's `ls.shift`.
  - Its `move_range` hi is `Why::Midnight`. `base + hi` falls in the same local day, within `MIN_STEP_S` of the next
    midnight.
  - Walking it later with `walk` ends refused with `Midnight`. The moved trip's `draw` is before midnight. `shape` is
    unchanged.
  - Day 3's first departure: lo is `Why::Midnight`, and `base + lo` is day 3's midnight.
  - If the fixture's neighbour (`Close`) binds before midnight on either end, stop and report the departures seen. Don't
    change the headway to force it.
- `a_stored_move_past_midnight_runs_before_it`
  - Apply `Op::MoveTrain` with a stored move on that last departure that reaches 30 min past midnight. This is how an
    old save holds one.
  - After the edit, the trip's `draw` is before the next midnight. `net.stored_moves` still holds the stored seconds.
- Existing tests pass unchanged. Their expected results are the stop rule.
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/i18n.mjs`
  - `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim": Rust tests only, no benchmarks, no screenshot (the hover is one string). The NYC
  figure run can be skipped unless the real save has a moved train within its range of midnight. held-saves.mjs is not
  needed: it checks routes, and this changes only when a train near midnight leaves.

## Overlap
- T-7214 edits `move_range` rule 1, in the same function. It is a small textual conflict: land one, then rebase the
  other.
- T-7211 (room on the hover) reads `Range` hi/lo. It gets the midnight limit for free.
- T-7212 (Space trains evenly) is where the first "Not asked for" item fits.

## Estimate
- About 30-40 min of one agent: about 40 lines of sim, 10 of app, two tests, one string, three doc lines.
- For scale, T-7151 touched the same function across six files, 111 added and 42 removed lines, and took 79 min from
  launch to landing (launches.jsonl:1750, landings.jsonl:1248).
- Builder: Gemini Neon. The app part is one string and two small TypeScript edits it can typecheck. Astra would do as
  well.

VERDICT: simplest

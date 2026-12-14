# T-6569 plan: the 90 s pass works on one fixed weekday and one fixed weekend day

**Build it with the one fix in item 5 of notes/T-6569-check.md (Neon, correct: yes, PASS WITH FIXES, 12-14):** both callers of `reach` in the pass, `line_window_as` and `build_row` itself, use the form without eras.

**In plain words.** When lines share track, the game shifts some trains so two lines' trains leave a platform at least 90 s apart. It works this out once for weekdays and once for weekends, and the same shifts then apply to every weekday or every weekend day. Today it looks at an unedited line on game day 10 and at a just-edited line on tomorrow's date. In an old game those are years apart: that eats the memory, and it also means the two lines aren't spaced against each other at all. After this, every line is looked at on the same Wednesday and the same Saturday, with the timetable it has now. It stays inexact in three places, all the same as today: a day that is a holiday for one line and a normal day for another (lines of two countries on one track), the first trip or so after an edit while old trains finish, and trains either side of midnight.

Line numbers are the tree t6569's, under `trainworld/sim/src/track/`. From reading; nothing was run.
## What the pass answers, and why a fixed day is the true model
- Its result is a list of moves: run, time of day, kind of day, seconds (moves.rs:28). **There is no date in it.** `moves::secs` applies a move to that time of day on every day of its kind, and the line's real calendar says which days those are (service.rs:942, `lat.row_at`).
- It applies to the line's current timetable only. Trains that left before an edit run their old pattern with their old moves (`Era::moves`, service.rs:929).
- So the question is "on a weekday, and on a weekend day, which trains of today's timetables leave too close?" A pattern repeats daily, so any one day of the kind gives the whole answer. Old patterns and the calendar are not inputs; reading them is the fault.
- The game already works this way elsewhere: each train's own timetable (`timing::weekday`, timing.rs:137), the pairs this pass moves together (timing.rs:344), `place_key` (service.rs:802), and the riders' account, one reference day per kind (`run_deps_as`, service.rs:889).
- **Invariant:** the pass's moves depend only on the lines' current timetables, the player's moves and the track. Never on the date, the calendar or who edited when.

| Case | What trains do against the model | What a player sees | Master today | After |
|---|---|---|---|---|
| Holiday, or a country's own weekend, same for all the lines | exact: they run the weekend's trains and moves | 90 s kept | right for unedited lines after about day 14; wrong if the day read is itself a holiday: an edited line late in a game, any line in days 2-14 (calendar sent: yesterday to 8 days ahead, clockState.ts:118) | right |
| Line with its own weekend trains | exact: Saturday's trains against Saturday's | 90 s kept | right, same exception | right |
| Lines of two countries on one track, only one on its weekend | inexact: weekday trains are never compared with weekend ones | some pairs under 90 s on those days | same | same |
| Just after an edit, old trains finishing | inexact: old trains against new are not compared | a close pair for up to about one trip | same, and the next edit also drops the spacing between edited and unedited lines until old patterns expire | same for old against new; the second fault goes |
| Either side of midnight, or lines in two time zones | inexact: a day is taken alone (gap_pass.rs:725 gives the next day's trains no stops) | a close pair around midnight | same | same |

An unedited line late in a game is read on days 10 and 13 by the plain week on master too, so its result is the same to the bit.
## Options, correctness first
1. **Shared day, mended.** Needs the calendar overridden, rounding wherever moves are compared (gap_pass.rs:477, eras.rs:261), and eras kept in the key. It then gives the fixed day's answer, since patterns repeat daily, with more code and a redo whenever an era comes or goes.
2. **Fixed day. Chosen.** Right wherever master is, plus the edited and holiday cases, and it deletes code.
3. **Work out each coming date by itself.** The only one that gets the two-country days right. Every move needs a date, the pass runs up to 8 times and again each game day, and the 7:32 would leave at different times on different weekdays. Worse to play with.
4. **Wrap the day at midnight.** A real gain on option 2 for the midnight case only, but it changes figures everywhere trains run at night. Not in a hotfix; the check below counts those pairs, so it can be judged.
- Smaller than 2: fix the day and drop only eras. It stops the crash but keeps the holiday fault in days 2-14. Two more lines mend that.

## Settled questions
- **Who reads the model** (grep `build_row`): the pass (gap_pass.rs:490), `gap_clash` (:609, :611), `check_whole` (:647), auto-space's reason (auto.rs:386, missing from the review), the size test (:831). None needs a real date. `gap_clash` takes the kind of day from the moved train's real day (move_train.rs:265), matches by time of day, and reports a time relative to that train.
- **Timed pairs** are found by time of day (`place_key`), weekdays only, as now. They were already timed on day 10, so pass and pairs now use the same day.
- **`check_whole`** builds all lines on one day; each group now uses that day too, so the review's third finding goes.
- **Cache key:** eras, shifts and the calendar leave it. The days are constants (10 and 13) for the whole game.
- **Unedited lines:** bit-identical whenever their group's inputs are. They still move when the edited line really gives them a reason. One leftover: `clamped` (move_train.rs:375) reads a moved train's room on a day that depends on eras, so a player's move held at its limit could shift. That is in the side task.

## Changes
- `params.rs`: one small function, the first day of a kind from a given day. `Service::ref_day_row` uses it in place of its loop.
- `service.rs`, plain reads only (`line_trips_plain` is their only door, and `build_row` its only caller): `line_window_as` takes no eras; `run_deps_with` takes no shifts and `Cal::NONE`; `reach` gets a form that is given the eras, so the window read doesn't widen with them either. Use `Cal::NONE`, not `Cal::all`: it keeps the Friday before the Saturday, as master has it.
- `gap_pass.rs`: `build_row` takes the fixed day of its row and filters trips by the plain week; `line_words` and `lat_words` lose the dropped inputs; header and key comments say so.
- `docs/track-and-service.md`, "The 90 s gap": the fixed days, and the three inexact cases added to its **Lie**.

## Deletes
- The shared-day line in `build_row`; the era and shift words in `line_words`; the calendar words in `lat_words`.

## Tests (gap_pass_tests.rs; `check_whole` stays on)
1. **Table size** (there now): still at most two days of minutes, and both lines 90 s apart on a day after the edit.
2. **Second edit:** on the two-corridor fixture of `an_edit_works_out_only_the_components_it_touches`, late in a game. Edit one line, then ten minutes later a line of the other corridor. The first corridor's unedited line has gap moves; they are bit-identical before and after the second edit, after the eras are pruned and one more retime, and it gains no era from the second. A retime after the first edit's era appears works nothing out again. Run it once before the code change: it must fail on the tree as it is.
3. **Calendar:** on the fixture of `weekend_gaps_are_worked_out_against_the_weekends_trains`, with one line edited late in a game, the moves are the same to the bit with no calendar, with the days after the edit all holidays, with days 10 and 13 swapped in kind, and with a Friday-Saturday weekend. Weekday moves are never empty.

## Check on real saves, before landing (a Sonnet builder, about 25 min)
- **Helpers:** `artifacts/trainworld/scratch/bzhc/peak.mjs` already opens a save in a given WASM build, sets the clock and edits. `line_trips`, `line_stops`, `stop_departures_in`, `set_line_rows` and `set_now` give the rest. Nothing counts pairs on a real day: `gap_pairs_left` is the pass's own count in its model, and on master it calls trains years apart clear. So a one-off script in scratch, not in checks/.
- **Count:** pairs of different lines leaving one stop for the same next stop under 90 s apart, as the trains really run, with pairs across midnight listed apart. Same script on master's WASM and the tree's.
- **Saves** (`artifacts/trainworld/perfbench/saves/`): T-007-real-nyc-converted, asianita-day568-converted, hongkong-tram-bus-day3-converted (young). bzhc.save on the tree's build only for the edited states, since master crashes.
- **Days:** an ordinary weekday, a Saturday, a weekday made a holiday for every line, one made a holiday for half of them; on the young save, day 10 as the holiday.
- **States:** as loaded; after two edits ten minutes apart (the three hours after, and the days above); and a game day later after one more edit.
- **Must show:** as loaded, late in a game and with no eras in the save, equal to master. After edits, never more than master. The days' counts after two edits equal those once the old patterns have expired, apart from what the third edit itself changes (use one that changes nothing, like setting the same train count). Any count above master's stops the landing until it is explained.
- **Memory:** peak.mjs's track and stop edits on bzhc.save finish, with the peak far below master's in the same run. Then delete bzhc.save.

## What the player will see
- Edits in old games no longer crash or stall. Trains of a just-edited line keep 90 s from unedited lines straight away.
- **Figures against master:** none on a late save with no recent edits. Small shifts where lines share track and one was just edited (dense interlined networks: Tokyo, Shenzhen), and in days 2-14 with a holiday or other weekend.
- No in-game text. Changelog, a fix: "fixed edits in very old games running out of memory".

## Cost and files
- **Edit time:** no new scans. Fewer redos: an era or a new day no longer empties the cache, and undo finds its kept pass. **Derived state:** none added.
- `trainworld/sim/src/track/gap_pass.rs#build_row#line_words#lat_words#comp_key`, `trainworld/sim/src/track/service.rs#ref_day_row#reach#run_deps_with#line_window_as#line_trips_plain`, `trainworld/sim/src/track/params.rs#row_of_day`, `trainworld/sim/src/track/gap_pass_tests.rs`, `trainworld/docs/track-and-service.md`.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `node trainworld/checks/gates.mjs --change fix`. A test that fails unexpectedly: stop and ask.
- **Builder:** Gemini Neon, one run in t6569, about 40 min (T-4820 took 46, T-6553 37), then the 25 min check.

VERDICT: simplest

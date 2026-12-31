# T-8484 plan: a line full track cut shows its old number and can be set back

**From landing 1's last review (Opus, 12-30 22:25: pass), for landing 3's tree:** (1) no Rust test covers the late repair of slow weekend headways on an old save (world/load.rs, after `retime_with`): add the assertion to the existing stale weekend test. (2) A line slow only in hours it shares with another row isn't repaired on opening (`settle.rs`, the skip of shared slots), though its trains are counted at the new size: compare those rows' own rates too if it costs a line or two.

**Call made mid-build, 12-30 17:19 (orchestrator, to t8484):** Opus's review of landing 1: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8484-T-8484-code-written-20261230171352084344-opus.md (FIX 1). Check it in the code first, then mend it: switching a line from headways to train counts can run a stale stored weekend count when weekend and weekday headways are the same, and the other way round leftover weekend headways can buy trains. The one op of the switch to counts stores weekend_places(l) as the manual weekend counts (the weekday trains when it is None) and clears the manual weekend headways, so that no train comes or goes at the switch; undo takes it back whole. Add the case the review names (matching headways, line extended, switch to counts, weekend trains equal weekday trains; it must fail without the fix), and the switch back to headways after the line grew on counts. If your mend needs a rule the plan doesn't have, ask first. The tree is rebased onto today's master and its gates pass: don't rebase. Then the filters t8484, t1071, t752 and the weekend tests, the compile check, WASM, typecheck, gates. No full suite, no edit-work, no held saves: the landing runs them. Claim cores with --min 2. Say in the report how a load finds a save with the fault and which notice the player gets, and end with Fate: left: landings 2 to 4.

**Call made mid-build, 12-30 17:30 (orchestrator, to t8484r):** Opus's review of landing 2: C:/Users/anita/projects/maps/artifacts/trainworld/review/t8484r-T-8484-final-20261230172802898659-opus.md (FIX 1). Check it in the code, then mend it: while the weekend answer is still pending, weekend rows borrow the weekday limit and can go red (ui/inspector/schedule.tsx, the defaults restLimits = limits and restCaps = caps). An unknown limit is unknown: default to NO_LIMITS and [], as weekday rows have before their answer. First check every caller that passes no weekend limits on purpose, so that none loses a limit it needs. Its last note (a count row at the 1,000 ceiling) stays as it is. The tree is rebased onto today's master with your work committed as WIP: don't rebase. Then typecheck, app tests and gates; a test if the rule can be tested without the game. No game run, no player text. End the report with Fate: left: landings 3 and 4.

**Call made mid-build, 12-30 17:33 (orchestrator, to t8484):** Your claim 't8484' has held 2 cores for 13 minutes without a pid while others wait. If nothing of yours is running on it, release it now: venv\Scripts\python.exe cores.py release t8484. Claim again when you start the next run.

**Call made mid-build, 12-30 17:57 (orchestrator, to t8484r):** Your claim 't8484r' has held a core for 15 minutes without a pid. If nothing of yours runs on it, release it: venv\Scripts\python.exe cores.py release t8484r. Your mend is small: typecheck and gates are enough, no new game run unless the mend can't be seen otherwise. Then report.

**Call made mid-build, 12-30 20:27 (orchestrator, to t8484):** The landing's count over all players' saves found one fault in landing 1. A stopped line with weekend headways set by hand loses its weekend trains: a Melbourne save's Mernda Line read 4, 6, 6, 4, 2 weekend trains before and 0 in every row after opening, headways kept. Cause as the landing agent read it, check it first: a stopped line's round trip is 0, so weekend_places (sim/src/track/world/settle.rs, the fleet_for closure) gives 0 trains for its headway; the weekend settle then stores those counts as the line's own (own_hand), and weekend_places_by (net/service.rs) skips a row whose count is 0, so the service would stay at zero after the line is repaired. State the general rule first (a line with no round trip has no answer from its headway, so what is stored stays) and look for every place that turns a headway into trains with a round trip of 0, weekdays too; mend it once, where the answer is made. Likely: None there instead of 0. One test, seen failing first: a line with weekend headways set by hand is stopped, weekends settle, the line is repaired, and its weekend trains and headways are what they were; also after save and load while stopped. Only landing 1; nothing of landings 2 to 4. Compile checks, the weekend and headway filters in one call, gates, report. Do NOT rebuild this tree's WASM and don't rebase: a recount may be reading it. No full suite, the landing runs it; cores are tight.

**Call made mid-build, 12-30 20:32 (orchestrator, to t8484):** A second fault in landing 1, from the same count, same saves opened with your own build against seven others that all agree. (1) It changes WEEKDAY trains on opening. New York day 489 (1): 1X runs 7.17 trains/h on weekdays where it ran 7.5, line 1 19.92 where it ran 20. The comment on settle_weekend (world/settle.rs) promises the weekdays' figures and service stay as they were to the bit. Find by reading how the load's weekend repair reaches the weekdays (the shared service or holds left on the weekend's rates, the counts written back, or the order of the two settles), and make that promise true again at its source. (2) In the same save line 1's weekend trains fall from 42 to 29 in the first row: say why from the code. If its headway really needs only 29 that is right, if not it is part of the same fault. (3) Hokkaido day 324: 135 lines move on weekdays, at most 1.5%, seen only in the joint tree, so check it with yours once the cause is known. Proof: open the New York save once before and once after with your build (that save only, then Hokkaido), weekday figures equal to the bit. The landing's recount is finished, so you may build this tree's WASM now. Report both faults together; if the weekday change turns out to be right for a reason, stop and ask with the reason.

**Call made mid-build, 12-30 20:49 (orchestrator, answering t8484's question 1):** Yes: the repair is for weekend rows with a headway set by hand only. The plan's diagnosis names just that case, and a weekend that follows a percent never had the bug. Keep every full-track check for every row as before, and share the missing-trip estimate as you describe. One hole left to close: an old save with a hand-set weekend row could still reach the weekdays the same way, by losing the shared weekday pattern before retime_with. Read whether it can. If it can, have the retiming time those lines together as it did before the repair (or run the repair after it for those rows only), whichever is less code. Proof: New York 489 and Hokkaido 324 weekdays equal to the bit, line 1's weekend back at 42, Mernda's weekend trains kept, and weekdays equal to the bit on two old saves (level under 122) that do have a hand-set weekend row, picked from the landing's 72 lines. If one of those can't be made equal cheaply, report it with the line and the figures and don't build more. Question: "NY 489 (1) reproduced. Level 80 precedes end gaps 122. Lines 1 and 1X both follow 100%, no manual headways. New stale detection re-solves slow percent weekends, line 1 shares its weekday pattern and 1X does not, so timing.rs stations_of no longer times their passes together. retime_with recomputes end waits and settles weekdays. Line 1 loses 2160s of waits, 42 to 29 follows that wrong trip. May I narrow the new non-full slow-headway repair to manual weekend rows only, retaining all previous full-track checks for every row? I prefer that over deferring the repair until after old-save retiming s"

**Call made mid-build, 12-30 20:52 (orchestrator, answering t8484's question 2):** From the landing agent. Weekend count, all in C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8484-count/: table.txt (10 saves, 72 lines; two example lines a save), week-base.json and week-new.json (every line, before and after: w = percent, set by hand 0 or 1, then trains per row, then headway per row; tph = weekday trains per hour). Scripts there: weekend.mjs (WASM=<track WASM dir> node weekend.mjs out.json), weekcmp.mjs (node weekcmp.mjs before.json after.json). week-new.json was made with a build of the whole round, week-base.json with master before it. Mernda Line, line id 2, stopped (0 trains per hour), save level 90: C:/Users/anita/projects/maps/artifacts/trainworld/feedback/discord/bug-reports/1581374730730999848-1-trainsworld-melbourne-sandbox-day-336.save . Weekday change (1X, line 1), level 80: C:/Users/anita/projects/maps/artifacts/trainworld/held-saves/saves/trainsworld-new-york-boblovespi-day-489 (1).save . Old saves with weekend headways set by hand: 14 of those counted, all under level 122, not two. The two I would use: the Melbourne one above (8 such lines) and C:/Users/anita/projects/maps/artifacts/trainworld/held-saves/saves/trainsworld-sao-paulo-day-925.save (level 90, 23 such lines). Others: Boston day 1287 (level 105, 20 lines) and Boston-2 day 1103 (level 110, 10 lines) in feedback/discord/bug-reports, Sao Paulo day 1546 (level 93, 24 lines) there too; New York day 489 (1) has one, Bergenfield LRT. Question: "Where is the landing list of 72 lines and the exact Mernda save? I will pick two pre-122 saves from it and compare against master as I did for NY. I found the held saves folder but no table identifying the affected lines."

**Call made mid-build, 12-30 21:23 (orchestrator, to t8484):** Opus's review of your mend, FIX 1, 2, 3; the rest came back right: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8484-T-8484-final-20261230211744033708-opus.md. Check each in the code, then build: (1) one rule in place of the after_timing list: until an old save's end waits are timed (under level 122), manual weekend rows read their stored counts, decided where rows are sized, so a neighbor's repair or matching headways can't size them early; after retime_with they are checked once. (2) After a weekend settle, write the count back for every manual headway line in scope, also one whose weekend headways match its weekday ones, so a line stopped later shows and keeps the right count, also when switched to train counts. (3) A manual row on a line in an inactive city keeps its stored count, so opening a save never charges for it; the manual branch only. Three tests, seen failing first: a stale neighbor on shared track, matching headways on an old save, a matching line that is then stopped. Then the weekend and headway filters in one call, compile check, WASM, the four saves again (New York 489, Hokkaido 324, Melbourne 336, Sao Paulo 925: weekdays equal to the bit), gates, report. The tree is rebased already. If this needs more than about 80 lines beyond what it replaces, stop and say so: then the repair on opening goes and only the rule for new edits stays.

Written 12-30 from the code on master. Nothing was built, tested or run. First come, first served stays (Anita, 12-30).
**Differs from her words**: "Was 6 min" is the hover of a small clock button, not text in the row (her later message, 12-30). There is no "set all back" button.
## Diagnosis
**A set number is lowered in one place only: `snap_once` in `world/settle.rs`.** It needs the row to run less than it is set to, and the line to be at a limit (full track, junction, platform or line end, or the shortest headway its train type allows). What can lead there without the player pressing that box:

| Path | Needs full track | Verdict |
|---|---|---|
| Edit elsewhere (track, platform, stops, exact trains) that takes room | yes | as designed |
| The line's own stop edits, one click at a time: a passing state cuts for good | yes | as designed, the memory below gives it back |
| Trips calculating | yes | writes nothing itself, see player 1 |
| Opening a save, a city or period change that reloads | yes | older saves are cut once; a second load changes nothing |
| Undo, redo | no | puts numbers back exactly |
| Copying a line | yes | starts at the default headway for new lines, may be cut; a quick second click makes the cut stick (T-8306) |
| Headway/trains switch, period count | no | number is converted, no train bought; joined rows take the most trains |
| Weekends that follow a percent | yes | one cut turns the percent into numbers set by hand, so raising weekdays later leaves weekends behind |
| "Apply to all lines" | no | sets every line and all later lines to that percent. Its question says so |
| **Weekend headway set by hand, then the line gets longer** | **no** | **bug, landing 1** |

- **Player 1** (headway up, trains down while calculating): the rule as designed. Track edits are drawn at once and trains are worked out after, so the cut appears a moment later, while the game says it is calculating. Read: the order. Guessed: that this is what they saw. **Players 2 and 3**: the rule as designed.
- **Player 4** (60 min became 240, weekend only): the bug fits best. A weekend headway set by hand also stores a fixed number of trains. Weekdays get more trains when the round trip grows, weekends don't, so one train on a 4 h round trip runs every 240 min while the box still says 60. Read: the mechanism. Guessed: that it is this player's case. Two designed paths fit too: a weekend cut on full track, and 25% "on all lines" (60 min becomes exactly 240).
## Model and invariant
**A row's box is what runs. If the game lowered it, the line also remembers the number it had, until the player sets that row or it gets there again.** Nothing goes up by itself (DECISIONS 12-25 stays).
Simpler ways that don't work: remembering in the page is lost on reload; storing the asked number for every line is the old model T-7517 took out. T-7739 (25a8e83e4) already had this memory and its undo handling: reuse those parts, never its `raise_waiting` or its pricing. No track rule rows added or removed. No goal is made less true.
- **What**: per cut line, 5 weekday places and 5 weekend places in the line's own unit (seconds or trains), plus the weekend percent if it followed one. Only cut lines have an entry (`Network::line_lost`).
- **Written** in `snap_once`, for a row it lowers whose number this edit didn't change. New, copied and constructed lines count as not changed by the player. Typing 4 and getting 7:50 is not remembered, it goes red. A second cut keeps the first number.
- **Cleared per row** when the player sets it to any other number (0 too) or it runs the old number again. **Cleared for the line** on a headway/trains switch, a period count change, exact timetables, or deletion. An edit that sends exactly the remembered number, as the button does, keeps it until reached.
- **Undo, redo, quick clicks**: carried in `LineAsk`, boxed. Track split under a line leaves its memory alone. Deleting a line and undoing must bring it back: `collect_set_rates` only reads lines that exist, so the builder checks that path first and tests it.
- **Saves**: the block `LWT1` is written again with its old 17 numbers, the percent in its flag's place (0 none; 1, from 12-25 builds, read as none). **No new level**: the block is counted already, builds since then read and drop it, and dropping it only loses the button. Saves without it have no memory. Numbers already lost stay lost; cuts made while opening an older save are remembered.
- **T-8306 is covered**: the copy's asked headway is remembered, so the button gives it back (a copy has none of the source's memory). Close it with landing 3. `put_back_run` stays as it is.
## What the player will see
- **Red**: the number is red when the row is at its limit, so asking for more does nothing: weekdays and weekends, headways and trains. Only the box with - and + goes red; the row's other cell keeps its usual color. The button for more (- for headway, + for trains) is dimmed too, so it isn't color alone. It keeps its hover ("Turning at West is full") and still shakes. A row with no trains and no room is red in its box by the same rule. The brief red when a raise costs more than the player has stays as it is, in both cells. A line alone at the shortest headway its end allows is red all the time: that is what she asked for.
- **Clock button**: a small square button beside the box, icon `Icon.history` (a clock with a turning arrow, in the game's icons and unused). Hover "Was 6 min" or "Was 12 trains". Only there when the row has an old number and isn't at its limit. So a row is red or has the button, never both.
- **Pressing it** is an ordinary schedule edit: one undo step, same cost check. If only part fits, it goes that far, turns red, and the button goes until there is more room. **Cut, no room yet**: the red number's hover has a second line, "Was 6 min".
- **Weekend percent lost to a cut**: one button beside the percent box, hover "Was 50% of weekdays". It puts the percent back, so weekends follow weekdays again. Shown when some weekend row isn't at its limit and the percent would give it more. With no room, the percent box's hover says it. **Several lines cut in one place**: each has its own button and the first pressed takes the room. No button for all: the game would have to choose who gets it.
- **Issues list** (lower right of the map): one row per line running less than it was set to, near the bottom of the list, its figure in the list's grey. The button with the count is orange whatever is listed (`--warn`; it has no red and no levels), so these rows only raise the count. Click selects the line. Chosen because it already lists every line's troubles; the line panel shows one line, and the lines table has no such column.
## Headway and train count modes
Today they differ in: which value has the limit in its hover, and which button does. After: same red box, dimmed button, clock button, "Was" text and hovers.
Stay different, with reason: the button for more is - or + (a shorter headway is more trains); trains stop at whole trains and headways at 5 seconds (what each can hold); loops count trains in twos.
Red before: a held line was red in T-3165 and T-6449 (11-11, 12-13); T-7137 (12-19) took it away for headways; T-7517 (12-23) left only "none", because boxes began to show what runs. The old fault was red on a lone line that wasn't full (T-3201). The new red reads the limit itself.
## Steps
**Landing 1, weekend headway bug (sim only, needs nothing else here)**
1. `weekend_places_by`, by-hand branch: a row with a stored headway takes `headway_trains(slots, headway)`, as percent rows do. Only on a headway line (`auto_of(l).is_some()`, as `weekend_auto`), so a count line with leftover headways stays a count. A row with no headway or no trains, or where the closure gives none, keeps its stored count.
2. `stale_weekend_lines`, headway branch: running slower than the box makes it stale when `on_full(lev) || !kept.contains(..)`. Skip lines whose service is `inactive()`, as `snap_once` does: nothing settles them, so they would be stale at every load.
3. **Money**: extending a line can now buy weekend trains, priced as weekday ones. A load that mends a weekend buys cars only if the mended weekend needs more than the line's weekdays do and the player has too few spare. Then `buy_missing` (T-8016) charges the usual price, below zero if short, with the notice "More trains bought for ...". Free in a sandbox, a real start or a game only looked at. No special case.
4. Test in `wasm/t1071_tests.rs`, `t8484_a_weekend_headway_set_by_hand_keeps_its_headway_when_the_line_grows`: weekends every 10 min by hand on a short line, then its stops extended to 18 km as `long_line` does. Weekends run every 10 min with more trains; a count row keeps its count; a count line with leftover headways too. Put the slow rate back by hand, save, load: mended, and a second load changes nothing. All other tests keep their expected results.
5. Docs: `track-and-service.md` "Weekends" (by-hand headways take the trains they need). Files: `net/service.rs`, `world/settle.rs`, `t1071_tests.rs`, that doc, the changelog item.
**Landing 2, red and dimmed (app)**
6. `rowLimit` gives `red: full && limit != null` in place of `none`. `ScheduleCells` puts it on the `Stepper`'s cell only, in both modes. `Stepper` gets `spent?: "down" | "up"`: that button is muted, `aria-disabled`, still hoverable. The number in the box has `lim.tip` as its hover in both modes.
**Landing 3, memory and button**
7. `LostRows` and `line_lost` from 25a8e83e4's `AskRows` and `line_set`; carried by `ask_of`/`put_ask`; written in `snap_once` and `settle_weekend_with` (percent); cleared by one function after the settle that compares each row before and after the edit.
8. `write_lwt1` back, `read_lwt1` fills `line_lost` in place of dropping it.
9. `line_rows_lost(id)` to the page as `rows.was`, sent only for lines that have it. `line_stamp` (touched.rs) hashes it and the `extra` numbers in `stateRows.ts` include it, or a change of the memory alone (typing the number that runs, an undo) never reaches the page.
10. Button in `ScheduleCells` and on the Weekends row. One new `setRowBack` in `world.ts` sends the exact old number through `setRowHeadway`, `changeRow` or `sendRowWeekend` (a percent through `setRowWeekendShare`), so no new edit kind. It can't use the typing setters: they cut the number to the limit before sending, and the memory would be cleared.
**Landing 4, Issues list (app)**
11. One row per line with `rows.was`, tier 6 (no stations becomes 7). A line cut only on weekends opens its timetable window, since the line panel has weekdays only.
## Derived state and readers
No new derived state. "There is room now" is the row's limit, which the open panel already asks for (`line_row_held`, `line_row_limits_rest`) and the page compares. Closed panels cost nothing. The Issues list reads rows already sent and doesn't claim there is room. Work per edit: one map lookup per line settled. T-7739's whole version cost +1% on a new line and up to +4% on copies, much of it the automatic return. Readers (grep again in the tree): `weekend_places_by` by the weekend settle, `stale_weekend_lines`, cars needed and the panel's weekend reads; `rowLimit` and `ScheduleCells` by the line panel and the timetable window; `Stepper` by many panels (`spent` is optional); `LineAsk` by undo, redo, rollback and quick clicks.
## Strings
| Key | Where | Old -> new |
|---|---|---|
| `schedule.was` | clock button hover and label; second line of a red number's hover | new: "Was {value}", as "Was 6 min", "Was 12 trains" |
| `schedule.wasShare` | same, beside the weekend percent | new: "Was {pct} of weekdays" |
| `troubleList.below` | Issues list row | new: "{name} running less often than set" |
| `troubleList.belowRow` | its hover, one line per row | new: "{period}: {now}, was {was}", as "High: 8 min, was 6 min" |

Reused unchanged: `schedule.limit`, `schedule.limitCable` (hover of a red number), `clockClient.trainsBought` (landing 1's load). Changelog (area scheduling): landing 1 "Fixed weekend trains running less often than their set headway after a line gets longer". Landing 2 "Headways and train counts are red when the track can't fit more trains". Landing 3 "If a line lost trains to full track, a button sets its old headway or train count back once there's room". Landing 4 "The issues list has lines running less often than you set".
## Tests and done
Landing 1's are in its steps. Landing 3's in `wasm/t1071_tests.rs`, with `long_line`, `second_line`, `station_midway`. All `t7517_*` tests stay as they are.
- L3 `t8484_a_cut_row_remembers_and_goes_back`: a headway line and a count line lose a terminal, then get it back. Old numbers kept, nothing moves by itself, setting back restores both, undo and redo exact, also before trains are worked out.
- L3 `t8484_part_of_the_room`: half the room back: goes that far, memory stays. Another number typed: memory gone.
- L3 `t8484_a_cut_weekend_gets_its_percent_back`; `t8484_the_memory_through_save_copy_and_delete` (two loads the same; copy has none of the source's; delete and undo keeps it; a copy cut on full track remembers its own).
- **Changed expected result, approved here**: the T-7852 part of the older-save test (t1071_tests.rs:1237-1248). Its `LWT1` numbers are now kept, so the last line expects the block in the new save. What runs stays the same.
- Game run, landing 3, by `checks/play.mjs` on the paused New York sandbox of `notes/T-7739.md` (Local constructed on the full Express route): red and dimmed; run Express less often; clock button appears; press; undo. Both modes, one screenshot each. If it doesn't reproduce in 2 runs, stop and report the shape needed. Landings 2 and 4: one screenshot each.
- Docs: `track-and-service.md` "Full track is first come, first served" and "The boxes hold what runs"; `ui-inspectors.md` "Schedule and trains"; `ui-panels.md` "Trouble list". Wiki `line-capacity.md` "When it fills up": add that the panel offers the old number once there's room. For the orchestrator: DECISIONS.md:290's "no red row" is replaced.
Budget rows: L1 Trip figures, sim (`agent_cargo.py test --full`, one `edit-work.mjs`, one `held-saves.mjs`). L2, L4 UI. L3 Edit speed (`edit-work.mjs --saves typical`, then `--saves big`) plus Rust tests and one run of `checks/t1826-saves.mjs` (the changed save writer). `checks/held-saves.mjs` runs by itself at L3's landing (it touches `save/`). L1 changes what a load gives but none of the files that start that check, so its builder runs it once with the tree's WASM (`--new`). Neither check was run for this plan, so their result on master is not known; one that fails gets master's result beside it. Estimates, Astra: L1 30 min, L2 25 min, L3 80 min, L4 25 min. L1 and L2 can run side by side. L3 needs both, L4 needs L3.
Shared with trees now open: `docs/track-and-service.md` (t6660, t8418, t8468, t8479); `en.json`, `context.json` (t6660, t8418, t8482); `docs/ui-panels.md` (t8482); `net.rs`, `clockSnapshot.ts`, `protocolState.ts`, `stateRowsParts.ts`, `types.ts` (t6660, landing 3 only). Landing 1 shares only the doc. None with t8476.
## Settled after the check (`T-8484-check.md`, section 6), each read in the code
- **A load can charge**: true (`clockSaveOpen.ts` calls `buy_missing`). By the existing rule with its notice, the orchestrator's call. Step 3; "expected: nothing" is gone.
- **Two guards in landing 1**: both right, steps 1 and 2. `on_full || !kept` also keeps `t7517_a_saved_weekend_asking_more_than_runs_loads_at_what_ran` true.
- **`touched.rs` and `stateRows.ts`**: both needed, step 9.
- **Red cell with no hover**: gone, since only the box goes red (orchestrator's call, step 6).
- **Issues rows**: landing 4 stays, last. The badge is always orange, so there is no milder level to pick.
- **Save checks and the 2-run stop**: named under "Tests and done".
## Files of landings 2 to 4
They become the Production files when landing 1 is in.
- `trainworld/sim/src/track/net/service.rs#weekend_places_by#ask_of#put_ask`
- `trainworld/sim/src/track/world/settle.rs#stale_weekend_lines#snap_once#settle_weekend_with`
- `trainworld/sim/src/track/world/ops.rs#collect_set_rates`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/save.rs`
- `trainworld/sim/src/track/save/blocks/late.rs#read_lwt1#write_lwt1`
- `trainworld/sim/src/track/wasm/schedule.rs#line_rows_lost`
- `trainworld/sim/src/track/wasm/touched.rs#line_stamp`
- `trainworld/sim/src/track/wasm/t1071_tests.rs`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/stateRowsParts.ts#periodsOf`
- `trainworld/app/src/workers/stateRows.ts`
- `trainworld/app/src/workers/clockSnapshot.ts`
- `trainworld/app/src/game/types.ts`
- `trainworld/app/src/game/world.ts#setRowBack`
- `trainworld/app/src/ui/widgets.tsx#Stepper`
- `trainworld/app/src/ui/inspector/schedule.tsx#rowLimit#ScheduleCells`
- `trainworld/app/src/ui/style-inspector.css`
- `trainworld/app/src/ui/TroubleList.tsx#itemsOf`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/docs/ui-panels.md`
- `trainworld/wiki/line-capacity.md`
- `trainworld/wiki/read/line-capacity.md`

## Production files
Landing 3 only (landings 1 and 2 are on master: 3485290ce, 35f6c9db9). Landing 4 adds TroubleList.tsx and docs/ui-panels.md.
- `trainworld/sim/src/track/net/service.rs#weekend_places_by#ask_of#put_ask`
- `trainworld/sim/src/track/world/settle.rs#stale_weekend_lines#snap_once#settle_weekend_with`
- `trainworld/sim/src/track/world/ops.rs#collect_set_rates`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/save.rs`
- `trainworld/sim/src/track/save/blocks/late.rs#read_lwt1#write_lwt1`
- `trainworld/sim/src/track/wasm/schedule.rs#line_rows_lost`
- `trainworld/sim/src/track/wasm/touched.rs#line_stamp`
- `trainworld/sim/src/track/wasm/t1071_tests.rs`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/stateRowsParts.ts#periodsOf`
- `trainworld/app/src/workers/stateRows.ts`
- `trainworld/app/src/workers/clockSnapshot.ts`
- `trainworld/app/src/game/types.ts`
- `trainworld/app/src/game/world.ts#setRowBack`
- `trainworld/app/src/ui/inspector/schedule.tsx#rowLimit#ScheduleCells`
- `trainworld/app/src/ui/style-inspector.css`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/wiki/line-capacity.md`

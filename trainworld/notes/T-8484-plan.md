# T-8484 plan: a line full track cut shows its old number and can be set back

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
Simpler ways that don't work: remembering in the page is lost on reload; storing the asked number for every line is the old model T-7517 took out. T-7739 (25a8e83e4) already had this memory and its undo handling: reuse those parts, never its `raise_waiting` or its pricing.
No track rule rows added or removed. No goal is made less true.
- **What**: per cut line, 5 weekday places and 5 weekend places in the line's own unit (seconds or trains), plus the weekend percent if it followed one. Only cut lines have an entry (`Network::line_lost`).
- **Written** in `snap_once`, for a row it lowers whose number this edit didn't change. New, copied and constructed lines count as not changed by the player. Typing 4 and getting 7:50 is not remembered, it goes red. A second cut keeps the first number.
- **Cleared per row** when the player sets it to any other number (0 too) or it runs the old number again. **Cleared for the line** on a headway/trains switch, a period count change, exact timetables, or deletion. An edit that sends exactly the remembered number, as the button does, keeps it until reached.
- **Undo, redo, quick clicks**: carried in `LineAsk`, boxed. Deleting a line and undoing must bring it back: `collect_set_rates` only reads lines that exist, so the builder checks that path first and tests it.
- **Copy**: none of the source's memory. **Track split under a line**: same line, memory stays.
- **Saves**: the block `LWT1` is written again with its old 17 numbers, the percent in its flag's place (0 none; 1, from 12-25 builds, read as none). **No new level**: the block is counted already, builds since then read and drop it, and dropping it only loses the button. Saves without it have no memory. Numbers already lost stay lost; cuts made while opening an older save are remembered.
- **T-8306 is covered**: the copy's asked headway is remembered, so the button gives it back. Close it with landing 3. `put_back_run` stays as it is.

## What the player will see
- **Red**: the number is red when the row is at its limit, so asking for more does nothing. Both cells, weekdays and weekends, headways and trains. The button for more (- for headway, + for trains) is dimmed too, so it isn't color alone. It keeps its hover ("Turning at West is full") and still shakes. A row with no trains and no room stays red with "none". A line alone at the shortest headway its end allows is red all the time: that is what she asked for.
- **Clock button**: a small square button beside the box, icon `Icon.history` (a clock with a turning arrow, in the game's icons and unused). Hover "Was 6 min" or "Was 12 trains". Only there when the row has an old number and isn't at its limit. So a row is red or has the button, never both.
- **Pressing it** is an ordinary schedule edit: one undo step, same cost check. If only part fits, it goes that far, turns red, and the button goes until there is more room.
- **Cut, no room yet**: red, and the number's hover has a second line, "Was 6 min".
- **Weekend percent lost to a cut**: one button beside the percent box, hover "Was 50% of weekdays". It puts the percent back, so weekends follow weekdays again. Shown when some weekend row isn't at its limit and the percent would give it more. With no room, the percent box's hover says it.
- **Several lines cut in one place**: each has its own button and the first pressed takes the room. No button for all: the game would have to choose who gets it.
- **Issues list** (lower right of the map): one row per line running less than it was set to, near the bottom of the list. Click selects the line. Chosen because it already lists every line's troubles; the line panel shows one line, and the lines table has no such column.

## Headway and train count modes
Today they differ in: which value has the limit in its hover, and which button does. After: same red, dimmed button, clock button, "Was" text and hovers.
Stay different, with reason: the button for more is - or + (a shorter headway is more trains); trains stop at whole trains and headways at 5 seconds (what each can hold); loops count trains in twos.
Red before: a held line was red in T-3165 and T-6449 (11-11, 12-13); T-7137 (12-19) took it away for headways; T-7517 (12-23) left only "none", because boxes began to show what runs. The old fault was red on a lone line that wasn't full (T-3201). The new red reads the limit itself.

## Steps
**Landing 1, weekend headway bug (sim)**
1. `weekend_places_by`: a by-hand row with a stored headway takes the trains that headway needs (`headway_trains`), as percent rows do. A row with no headway stays a count.
2. `stale_weekend_lines`: a headway row running slower than its box is stale off full track too, unless in `settle_kept_rest`. Existing saves are then mended on load, once. Cars for the extra trains go the way a longer weekday round trip's do; the builder says in the report what a load charges (expected: nothing).
**Landing 2, red and dimmed (app)**
3. `rowLimit` gives `red: full && limit != null`, which `ScheduleCells` uses in both modes. `Stepper` gets `spent?: "down" | "up"`: that button is muted, `aria-disabled`, still hoverable. The value's hover gives `lim.tip` in both modes.
**Landing 3, memory and button**
4. `LostRows` and `line_lost` from 25a8e83e4's `AskRows` and `line_set`; carried by `ask_of`/`put_ask`; written in `snap_once` and `settle_weekend_with` (percent); cleared by one function after the settle that compares each row before and after the edit.
5. `write_lwt1` back, `read_lwt1` fills `line_lost`.
6. `line_rows_lost(id)` to the page as `rows.was`, sent only for lines that have it.
7. Button in `ScheduleCells` and on the Weekends row. One new `setRowBack` in `world.ts` sends the exact old number through `setRowHeadway`, `changeRow` or `sendRowWeekend` (a percent through `setRowWeekendShare`), so no new edit kind. It can't use the typing setters: they cut the number to the limit before sending, and the memory would be cleared.
**Landing 4, Issues list (app)**
8. One row per line with `rows.was`, tier 6 (no stations becomes 7). A line cut only on weekends opens its timetable window, since the line panel has weekdays only.

## Derived state and readers
No new derived state. "There is room now" is the row's limit, which the open panel already asks for (`line_row_held`, `line_row_limits_rest`) and the page compares. Closed panels cost nothing. The Issues list reads rows already sent and doesn't claim there is room. Work per edit: one map lookup per line settled. T-7739's whole version cost +1% on a new line and up to +4% on copies, much of it the automatic return.
 Readers (grep again in the tree): `weekend_places_by` by the weekend settle, `stale_weekend_lines`, cars needed and the panel's weekend reads; `rowLimit` and `ScheduleCells` by the line panel and the timetable window; `Stepper` by many panels (`spent` is optional); `LineAsk` by undo, redo, rollback and quick clicks.

## Strings
| Key | Where | Old -> new |
|---|---|---|
| `schedule.was` | clock button hover and label; second line of a red number's hover | new: "Was {value}", as "Was 6 min", "Was 12 trains" |
| `schedule.wasShare` | same, beside the weekend percent | new: "Was {pct} of weekdays" |
| `troubleList.below` | Issues list row | new: "{name} running less often than set" |
| `troubleList.belowRow` | its hover, one line per row | new: "{period}: {now}, was {was}", as "High: 8 min, was 6 min" |
| `schedule.limit`, `schedule.limitCable` | hover of a red number | reused, unchanged |

Changelog (area scheduling): landing 1 "Fixed weekend trains running less often than their set headway after a line gets longer". Landing 2 "Headways and train counts are red when the track can't fit more trains". Landing 3 "If a line lost trains to full track, a button sets its old headway or train count back once there's room". Landing 4 "The issues list has lines running less often than you set".
Deletes: `lim.none` as its own red rule, and the read-and-drop body of `read_lwt1`.

## Tests and done
In `wasm/t1071_tests.rs`, with `long_line`, `second_line`, `station_midway`. All `t7517_*` tests stay as they are.
- L1 `t8484_a_weekend_headway_set_by_hand_keeps_its_headway_when_the_line_grows`: weekend 60 min by hand, line extended past a 60 min round trip: weekends run every 60 min with more trains; a count row keeps its count; a save made before the fix loads mended, and a second load changes nothing.
- L3 `t8484_a_cut_row_remembers_and_goes_back`: a headway line and a count line lose a terminal, then get it back. Old numbers kept, nothing moves by itself, setting back restores both, undo and redo exact, also before trains are worked out.
- L3 `t8484_part_of_the_room`: half the room back: goes that far, memory stays. Another number typed: memory gone.
- L3 `t8484_a_cut_weekend_gets_its_percent_back`; `t8484_the_memory_through_save_copy_and_delete` (two loads the same; copy has none of the source's; delete and undo keeps it; a copy cut on full track remembers its own).
- **Changed expected result, approved here**: the T-7852 part of the older-save test (t1071_tests.rs:1237-1248). Its `LWT1` numbers are now kept, so the last line expects the block in the new save. What runs stays the same.
- Game run, landing 3, by `checks/play.mjs` on the paused New York sandbox of `notes/T-7739.md` (Local constructed on the full Express route): red and dimmed; run Express less often; clock button appears; press; undo. Both modes, one screenshot each. Landings 2 and 4: one screenshot each.
- Docs: `track-and-service.md` "Full track is first come, first served", "The boxes hold what runs" and "Weekends"; `ui-inspectors.md` "Schedule and trains"; `ui-panels.md` "Trouble list". Wiki `line-capacity.md` "When it fills up": add that the panel offers the old number once there's room. For the orchestrator: DECISIONS.md:290's "no red row" is replaced.
Budget rows: L1 Trip figures, sim (`agent_cargo.py test --full`, one `edit-work.mjs`). L2, L4 UI. L3 Edit speed (`edit-work.mjs --saves typical`, then `--saves big`) plus Rust tests and the save checks.
Estimates, Astra: L1 30 min, L2 25 min, L3 80 min, L4 25 min. L1 and L2 can run side by side. L3 needs both, L4 needs L3.
Shared with trees now open: `docs/track-and-service.md` (t6660, t8418, t8468, t8479); `en.json`, `context.json` (t6660, t8418, t8482); `docs/ui-panels.md` (t8482); `net.rs`, `clockSnapshot.ts`, `protocolState.ts`, `stateRowsParts.ts`, `types.ts` (t6660, landing 3 only). None with t8476.

## Production files
- `trainworld/sim/src/track/net/service.rs#weekend_places_by#ask_of#put_ask`
- `trainworld/sim/src/track/world/settle.rs#stale_weekend_lines#snap_once#settle_weekend_with`
- `trainworld/sim/src/track/world/ops.rs#collect_set_rates`
- `trainworld/sim/src/track/net.rs`
- `trainworld/sim/src/track/save.rs`
- `trainworld/sim/src/track/save/blocks/late.rs#read_lwt1#write_lwt1`
- `trainworld/sim/src/track/wasm/schedule.rs#line_rows_lost`
- `trainworld/sim/src/track/wasm/t1071_tests.rs`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/stateRowsParts.ts#periodsOf`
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

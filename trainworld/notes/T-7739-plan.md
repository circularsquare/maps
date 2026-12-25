# T-7739 plan: trains come back when full track gets room again

**Call made mid-build, 12-25 12:15 (orchestrator, to t7739):** The review: the model is right, four fixes. (1) A percent weekend's target is worked out from what the weekday was set to, not from the cut weekday; one place owns that sum. (2) came_back keeps the first count of an edit when several steps replay (entry().or_insert). (3) Add the planned case: undo and redo while still calculating (answer_first, undo before settle_owed), in the test you have. (4) line_row_set checks line_ok like its neighbours, and the notes hold the exact English template of the hover. Review: artifacts/trainworld/review/t7739-T-7739-code-written-20261225120742019461-neon.md. Then rebase onto master (T-7738 landing 1 changes how an edit is priced, commit_edit and kept.rs; if it hasn't landed when you get there, go on and expect one more rebase), agent_cargo.py test --full, wasm, typecheck, gates, the save checks the plan names, edit-work.mjs --saves typical then big: a step above master when no line waits is a stop. en.json, changelog and the hover's screenshot come last, when I say the text file is free. Report 'Ready but for texts'.

**Call made mid-build, 12-25 13:18 (orchestrator, to t7739):** Good. (1) The copied bytes: up to 2% with the same instructions is accepted, it doesn't hold the landing. One look only: if it comes from the new optional rows sitting inline in every line's undo record, box them so a line that waits for nothing copies a pointer; if it is anything else, leave it. (2) Texts may go in now; t7681 and t7815 also change en.json in other places, so the later landing rebases. The hover, new wording, checked: 'Goes back to {value} when there is room on the track' with values like '4 min' and '12 trains' (this replaces 'when track space is freed' everywhere, notes too). A changelog item, lowercase, area lines: 'trains cut because the track was full come back when there is room again'. (3) Then edit-work --saves big, typecheck, gates, and a game run: a line cut by full track, the hover, then the track freed and the trains back, with the money before and after; screenshots of the hover, light and dark. In the report: what the player pays and sees when the trains come back at the same click as a construction (your t7334 case: quote 48, paid 58): is the 10 told to the player anywhere, and what happens when they can afford the 48 and not the 58? Fate: done if all is in.

**Call made mid-build, 12-25 13:19 (orchestrator, answering t7739's question 1):** scheduling, yes, but without --fix: it is something new the game does. Question: "changelog.py add rejects --area lines as an invalid choice. Available areas include scheduling and track. I would use scheduling with --fix for the approved wording because train counts and headways are in the schedule. Which area should I use?"

**12-25: texts last.** `app/src/i18n/messages/en.json` and the changelog wait until the orchestrator says so (tree t7681 holds the file); the plan's texts are unchanged.

From reading master on 12-24; nothing was run. Track rule rows: 0 added, 0 removed. Goals: none further away, no new refusal.
**Differs from what Anita was told in one case.** She was told "the line that was there first goes first". Lines that are running do always keep
their trains. But if one edit both makes room and adds or changes a line there, that line gets its room first and the waiting lines get the rest.
The other order would let a waiting line take a busy line's trains whenever you add a stop to the busy one, since a line whose stops change starts over.
## Today, and why
Since T-7517 the boxes in the line panel hold what runs, and that is the only number stored. `snap_once` overwrites it when track is full. A line cut on
its own route keeps at least one train. A line goes to 0 when it is new, or when the edit changed its route, since it then only gets the room left. That
fits the player's report, but the save wasn't checked. Undo already puts everything back, except after Construct, which can't be undone.

| Earlier decision | After this |
|---|---|
| T-7517's plan: "Lines also don't speed up by themselves when track frees up" (docs; test `t7517_freed_room_goes_to_who_asks_for_it`) | Reversed only for lines the game lowered. That sentence was not in the question she answered (a-2026-12-22-41) |
| a-2026-12-22-39, "i dont think we should change anything from what we have now... if its first come first serve, use that" | Kept |
| a-2026-12-22-34, "you shouldn't be able to set a headway lower than what is possible to run. it should just snap" | Kept: a box never shows a number that isn't running |
| 12-13 (T-6430), "i dont think its good to silently lower other lines' train counts, thats very confusing" | Kept. New: a waiting line's trains can rise in another line's edit |
## The model
**Invariant: the boxes hold what runs. Where the game lowered a row, the line also keeps the number it had, and when an edit gives it room it goes back toward that
number as far as the panel would let the player click.**
- **Two numbers, the second only on a waiting line** (`set`, none on all others). One number, with what runs worked out from it, was the model before
  T-7517. Every reader of trains (cars, demand, drawn trains, the panel) wants what runs, so it needs two tables as well, on every line.
- **What is remembered:** a row that a settle lowers in an edit that didn't set that row. Typing 1 min and getting 4 is a snap: 4 is the number.
- **What forgets it:** the player sets that row (0 included), switches between trains and headways, changes how many periods
  the line has, or turns on Exact. Also a row that is back at its number.
- **Coming back** (`raise_waiting`, new, after the edit's settle): take the lines that were waiting before this edit, share track with it and run (an inactive
  city's don't). Where this edit raised a row's limit, the one the panel's minus and plus stop at (`count_caps`, `shown_headway`), and it is now better than the box, put the line's boxes to `set` and settle once more, with
  what every line runs now as its place. No line loses trains to it. Several waiting lines share the room by the same percent of what they lost, as they were cut.
- **Money:** cars stay in the depot when a line is cut, so coming back is usually free. Missing ones are bought after the edit, as when a station is
  placed (cash may go below zero, notice "More trains bought for $7.5M."). They never raise an edit's price and never get it refused.
## What the player will see
| They do | They see |
|---|---|
| Turn a terminal back into a plain station; two lines go from every 4 min to 8 | Both boxes say 8 min. The box's hover, and minus's, say what is full and "Goes back to 4 min when track space is freed" |
| Build the terminal again, now or a month later, also after saving | Both say 4 min again. Half the room gives both about 6 |
| Reroute a line onto full track: it says "none" in red. Then make room | Its trains come back by themselves |
| Construct a new line set to 4 min where there is no room | "none" now, 4 min once there is room |
| Set a waiting line to 0 or any other number, or type 1 min where 4 is the least | It stays at what the box then shows, for good. (A box already at "none" can't be set to none: set it once it is back) |
| Run line A less often while line B waits on the same track | B speeds up and takes that room (question 2). A line C raised there still says "Turning at West is full" |
| Undo; lines on Exact | Undo puts everything back exactly, waiting numbers too. Exact lines are never cut and never raised |
| Deactivate a city | Its lines keep their numbers. That happens at a reload, so no waiting line grows into its room by itself; the player can still click plus |
| Open a save made in 0.5.1 or later | No change. It holds only the lower number, so lines cut before this must be set once by hand |
| Open a 0.4 save | Same trains as today after converting. Lines the conversion cut go back up as the player mends the track. Opening any save never raises a line, so loading twice changes and costs nothing |
## The smaller choices, and why not
- **Only when mended in the same session, or by undo:** needs the same memory and saves only the save block. The line comes back today and not tomorrow, and nothing says why.
- **A button that restores them:** no line moves by itself and question 2 disappears. But it needs the same memory plus a new control, and the player must find every cut line, which the report complained about.
- **I would build the automatic one**: "I broke my terminal, I fixed it, my trains are back" needs no explaining. The button is the fallback: the same code, with `raise_waiting` called by the button.
## What changes in the code
1. `LineAsk` becomes the rows that run plus `set: Option<AskRows>`, stored in `Network::line_set`. Undo, redo, rollback and quick clicks already carry `LineAsk`, so they need no code of their own.
2. **Forgetting has one place:** `forget_set` (new) in `services_begin`, beside the T-4239 block that already compares each line's boxes before and after the edit. It runs before the settle, `snap_once`,
   `raise_waiting` and the reload a change of periods makes, so no command clears anything itself. It compares each running line's rows with `snap`: a row the edit changed forgets its number; a line switched
   between trains and headways, to Exact, or to another number of periods forgets all. On a headway line only headways count, since its trains are derived. An undo's `put_ask` comes after it and wins.
3. **Two lists, kept apart.** `FirstCome.set` stays as it is: the lines that may be cut, on a load every line. `forget_set` also leaves `TrackWorld::asked_rows` (new): the rows this edit set, empty on a load
   (`rebuild_service` empties it) and after the edit. `snap_once`, the only place boxes are lowered, writes `set` for every row it lowers that isn't in `asked_rows`. So a 0.4 save's cuts are remembered.
4. `services_settle` calls `raise_waiting` after both of its branches (all trains, weekends alone), not on an undo, redo or load. It skips lines `snap_once` skips (`inactive()`). What it moves joins the lines sent to demand.
5. **Cars.** `raise_waiting` notes in `TrackWorld::came_back` (new) how many trains each raised line needed just before (`trains_needed`, moved there from money.rs). The list is emptied at the start of every commit, undo and
   preview, before `commit_edit` works out `prior`. `cars_asked` (new) is `cars_needed` with those lines at the lower of before and now; `trains_to_buy` and `batch_quote` use it, so price, quote and refusal leave them out.
   `TrackApi::settle` then does, in this order: take the edit's price; set the fleet from `cars_asked`; put the fleet back where an off-history edit bought nothing (`restore_fleet`, moved in here from `commit`); last,
   buy what raised lines lack: per kind, the shortage on `cars_needed` minus the shortage on `cars_asked`, cash down and fleet up by the same cars, noted in `trains_bought`. An older shortage stays as it was, uncharged.
   Undo and Rebuild go through `settle` too. `pay_owed_step` stays: it already buys everything after the answer.
6. Save block `LWT1` (free by grep), only for waiting lines, with its level file. A save without it has none waiting.
7. `line_row_set` sends the waiting rows, weekdays and weekends. The panel adds one line to the limit hover, in `rowLimit`, for all four kinds of box.
## Readers and owners
| Thing | Read or written at | Owner after |
|---|---|---|
| `LineAsk` | net/service.rs:75,118,128,136; world.rs:143,233,303; world/history.rs:894,1181,1207; world/ops.rs:154-161 | `ask_of` / `put_ask` |
| `line_set` (new) | line delete and new line (net/edit.rs, net/store.rs), `LineTables` (net/service.rs), save | dropped by `forget_set`, written by `snap_once`, cleared by `raise_waiting` when met, put back by `put_ask` |
| `FirstCome` (unchanged) | world/history.rs:895,1707,1780; world/load.rs:322,355; world/settle.rs | `services_settle` |
| `trains_to_buy`, `cars_needed` | wasm/edits.rs:117-119,218,378,1214; wasm/money.rs:512,533,584; wasm/kept.rs:675,773; wasm/rebuild.rs:1940 | wasm/money.rs. kept.rs and pay_owed keep `cars_needed`; edits.rs:378 takes `cars_asked` |

**Derived state:** none; `set` can't be worked out from anything else. `asked_rows` and `came_back` live for one edit.
**Edit time:** nothing where no line waits. Otherwise `services_begin` reads the waiting lines' limits before the rebuild, where it reads `was_sharing` (the old track, `snap`'s rates, kept in `Begun` across quick clicks), and
`raise_waiting` reads them again after the settle, both for the waiting lines sharing track with the edit only (`each_limit_of`, given the day; not `weekend_limits`, a pass over every line). **A line is tried only if this edit
raised its limit past full track's tolerance (`FULL_RHO`) and the limit beats its box.** So a line whose extra train lengthens its trip and is snapped back is not tried again until an edit gives it more room, and a box rounded up to
5 s doesn't settle twice at every edit. Nothing is stored for this, so undo and previews can't leave it wrong. A line with no limit read before the edit (it was broken or inactive) counts as given room.
## Deletes
No code: this adds to T-7517's sharing and replaces nothing. The docs and wiki lose the rule that a cut line stays cut.
## Tests (t1071_tests.rs, with `long_line`, `second_line`, `station_midway`; heading "Capacity limits in the clock worker")
1. A terminal lost and rebuilt under two lines, one by headway and one by count: both back at their numbers. Half the room: the same percent of each. Undo and redo exact at each step, also while still calculating.
2. A blueprint constructed on full track, and a line rerouted onto it, start once there is room. A row set by the player, to 0 too, never moves again, and the line's other rows still come back. A typed number that snapped is not remembered.
3. Weekends: a percent that didn't fit comes back as the percent.
4. Save and load while waiting, twice: nothing moves. The room then comes, and so do the trains.
5. Cash and fleet, with no spare cars and no cash: the edit that makes room goes through at its own price, and cash then falls by exactly the price of the cars the fleet gains. The same with an off-history edit
   (`set_line_row_headways_with_edit` running the other line less often), and with a shortage from before, which stays uncharged.
6. A 0.4-style save asking more than fits loads at what fits and remembers; a waiting line that isn't running is not raised; an edit nearby that gives no room settles once (`SETTLE_UPDATES` the same as with no line waiting).

All `t7517_*` tests must pass unchanged, `t7517_freed_room_goes_to_who_asks_for_it` too, as its second line's number is the player's. If one doesn't, stop and ask.
Done: `agent_cargo.py test --full`, typecheck, one `edit-work.mjs`, one game run of test 1 with the hover. If the run doesn't show it in 2 tries, stop and report the shape needed.
## Production files
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/service.rs#LineAsk#AskRows (new)#ask_of#put_ask#line_tables#line_moved
- trainworld/sim/src/track/net/store.rs#new
- trainworld/sim/src/track/net/edit.rs#write_line_with_service
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/world/settle.rs#snap_once#raise_waiting (new)#trains_needed (moved here)
- trainworld/sim/src/track/world/history.rs#services_begin#forget_set (new)#services_settle#services_time#commit_edit#step_paid#trial_with_bill
- trainworld/sim/src/track/world/load.rs#rebuild_service
- trainworld/sim/src/track/capacity/limits.rs#each_limit_of
- trainworld/sim/src/track/save.rs#BLOCKS
- trainworld/sim/src/track/save/blocks/late.rs#write_lwt1 (new)#read_lwt1 (new)
- trainworld/sim/save-levels/T-7739.level (new)
- trainworld/sim/src/track/wasm/money.rs#trains_to_buy#batch_quote#cars_asked (new)#trains_needed
- trainworld/sim/src/track/wasm/edits.rs#settle#commit
- trainworld/sim/src/track/wasm/schedule.rs#line_row_set (new)#set_line_daily_mode
- trainworld/sim/src/track/wasm/touched.rs#line_stamp
- trainworld/sim/src/track/wasm/t1071_tests.rs
- trainworld/app/src/workers/protocolState.ts#ClockLine
- trainworld/app/src/workers/stateRowsParts.ts
- trainworld/app/src/workers/clockSnapshot.ts#rowFigsOf
- trainworld/app/src/game/types.ts#RowFigs
- trainworld/app/src/ui/inspector/schedule.tsx#rowLimit#LevelCells#WeekendCells
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-inspectors.md
- trainworld/wiki/line-capacity.md
**Order:** after T-7661, which is being built and shares the load, history and save files. Before T-7655, which edits `LineRates`, the save blocks and the same tests, and waits for a yes. Its waits lengthen
count lines' round trips, so its lines can then wait and come back too. DECISIONS.md has no entry for T-7517; the orchestrator should add one with this.
**Size:** about 90 min, Opus, since a wrong share would pass quietly. If it runs over, land the code first and the hover second.
## Not asked for (not in the build)
After an edit that cuts lines, a note naming how many now run less often. It would warn at the moment things get messed up, which the hover doesn't.
## For Anita
Ask Anita: new hover text on a line's headway or train count, under the text that says what is full. Old: none. New: "Goes back to 4 min when track space is freed" (or "Goes back to 12 trains when track space is freed"). OK?
Ask Anita: you break a terminal, so lines A and B both drop from every 4 min to every 8. Later you run A less often to make room for a new line C. B takes that room first, because it is still going back to 4 min. To give the room to C, you'd set B to 8 min yourself, and then it stays there. OK, or should lines only go back up when you click a button on them? I'd say OK.
VERDICT: simplest

# T-8640 plan: a new line's stop click and its train type are one edit

January 1, by reading only; nothing was run. Read on t8637 (`line_fast_share`) and t8294 as if landed. Build after both. One landing. Third version, after notes/T-8640-check.md.

**Worth building, for two waits.** (1) The one in the task. (2) One that T-8637 brings: on high-speed track the second stop now changes the type, and `withAutoFast` then takes the click back, sets the type and clicks again as a joined edit. `run_answered` sends joined edits the whole way (`edits.rs:185`), so that click answers only after all its train work. T-8294's 4.1 to 0.4 s was measured on just such a click (1810 to 1576, over HSR1), without T-8637; with both landed it is about 4 s again.

## Rule
**A stop click on a new line carries its train type: one edit, one undo, answered at the click. Trains are bought once, when the train work of all the clicks owed is done, for the types the lines have then.** What taking a first try back buys is put back: cash, cars and the ledger's rows together. Nothing simpler works: only deleting `settleOwedNow()` fixes the first wait, but keeps the second, and the cash put back could then undo a purchase for an earlier click. Track rule rows: 0 added, 0 removed.

## 1. What is finished early today, and why
`withAutoFast` is used by `setStops`, `toggleStop`, `toggleStops`, `oneWayStop` and `platformStop`, only with `autoFast`. It settles so that the cash and cars it notes include what earlier clicks owe. If the click were answered first and the rest left as it is:

| | What would go wrong today | After this plan |
|---|---|---|
| cash, cars | type change: earlier clicks' trains are paid in between (`set_line_type` pays first), then the old cash and cars are put back: trains in the ledger, none in the fleet | all three are put back, and only what the tries bought |
| train type | nothing: T-8637 reads the route, not the service | same |
| undo | nothing: two joined edits | one edit |
| a loop's other way | nothing: `line_fast_share` adds `back_path`, there at the click | same |
| buses, ferries | never here: share 0, and their stops have their own edits | same |

So only a type change needed the settle. For every other click it is pure waiting: the click first calls off the running settle (`signForEdit`), then `settleOwedNow` starts it again and runs it whole.

## 2. The change
**Sim.** `set_auto_type(on)`, a switch beside `join_edit`. `typed(id, edit)` in `wasm/edits.rs` takes the switch (so an entry point called inside another is plain); off, it is just `edit`. On:
1. `edit` for real. Refused, no route, broken, or the type fits `line_fast_share`: done, at no extra cost.
2. Else note `cash`, `fleet`, `trains_bought` and `bought_fleets`, and `unrefused(take_back)`, so that too little cash can't refuse it. The click is the newest owed one, so it leaves at once (`take_back_local`): no train work, nothing bought. (A loop click: below.)
3. `with_type(id, new, edit)`: the same click with the new type set. Refused: `edit` as the line is, as today.
4. Put the four noted values back. The last try is answered and still owes its trains, and `fill_fleet` buys by what all lines need in the end, so an earlier click's trains are bought then, once, if they are still needed. Assert `owes()`.

- **What the app must still read.** Each try overwrites `last`, and with it any settle it took in. `keep_last()` merges `last`'s dirty into `owed_pending`, which the next edit's result takes in. Call it before `take_back` (the free way never reads `owed_pending`) and after it (the whole way takes it into its own result).
- **Clicks that change the loop.** Closing or opening a loop, or turning it one way, changes the line's service, so `takes_back` refuses and `take_back` finishes all owed train work first. Step 4 keeps the money right without a second rule: no question before the try, no old way kept for these clicks. They wait as today (4 to 5 s on big), but only when the same click also changes the type: the closing stretch has to tip the line over half high-speed track. An open line has no loop kind, so adding stops never waits. I expect most lines never to meet it, and at most one click each time a loop is closed or opened. A loop click that leaves the type alone is answered at once.
- **Why step 1 is no trial.** Step 1 is the click itself: a trial skips `quickest_runs`, so it could judge the type on another order of stops than the click makes, and it would cost every click that changes nothing.

**`with_type`, the scope** (a closure, like `unrefused`; a drop guard would hold `self`). New field `trying: Option<(line, TrainType)>`, the type the line really has while `net.line_pick` holds the one tried. It swaps them in, runs `edit`, and always writes back what `trying` holds. Every `LineData` and every search in between then has the new type.
**`as_stored(f)`** takes `trying`, swaps the real type in, runs `f`, and swaps back with whatever the type is then. Used round the body of `run_answered` after its dry check, and round `take_back` outside a trial. So `pay_owed`, the snapshot, the inverse (`set_line_with_service`) and the rates see the old type, and `Op::Line` brings the new one. What can happen in between:
- **Refused, paused (`HOVER_PAUSED`), called off, or an early return:** nothing was committed, so the old type is written back. `with_type` then also clears `stop_memo` and `hover`: their keys have no type in them.
- **More than one commit in a click:** a refused try then another (`finish_line_edit`, crossovers then bare), or a removal committed without a route, taken back and tried again (`platforms.rs:1416`, `1452`). Putting the type back once "just before the commit" would leave the later tries on the old type; the swap back keeps it. Taking back a commit that changed the type finishes the train work first (T-6567): a wait as today, only for such a removal; step 4 puts back what it bought.
- **Sketches and trials inside:** each inverse holds the type tried and puts that back. Cars don't change: neither type has `new_cars`.
- **`row_back`:** off while `trying` is set, as it is for a joined edit today.
- **A panic:** the app reopens the crash copy, so a type half set is never saved.
- **Another commit point:** `commit` gets a `debug_assert!(self.trying.is_none())` after its dry check. Stop clicks reach it only through `run_answered` (`Priced` is for lines not yet there).

Call `typed` in `set_stops`, `toggle_stop`, `toggle_stops`, `one_way_stop` and `platform_stop`, round the whole body, so the hover's answer and the click's tier work as now. The edit can run three times, so it is a `Fn`.
**App** (`clockEdits.ts`): `apply` sets the switch from `op.autoFast` and clears it in its `finally`, beside `join_edit(false)`. The cases call their edit plainly. `clockPanic.ts`: only the comment on `replayable` changes; its `autoFast` exclusion stays.
`addLine` keeps its own type step: it works on unused track, buys no trains (a new line starts at none) and takes 0.26 to 0.83 s (T-8294.md in the t8294 tree).

## 3. What the player sees, in time order (big save)
- **Three stops, quickly.** Each stop and the line show within about a second of its click, the line solid in its colour. Trains and figures come once, about 4 s after the last click. Cars are bought then, once.
- **The type changes** (either way). The type and route show at the click, the cars after. If ordinary trains were still owed from the click before, they are never bought. If they were already bought, they stay as spares, as today.
- **Undo in between.** A click that left the type alone leaves the owed work at once, and nothing is bought for it. Undoing a click that changed the type finishes the train work first (`takes_back`, T-6567), as today: cars of that type are then bought and stay as spares. So does clicking the same stop off again at once (`row_back`), as on every line.
- **Not enough cash.** The click goes ahead and cash goes below zero when the trains are bought, as for every stop click (Anita 11-25, and 12-20 for new lines, a-2026-12-20-23). Today a type change is refused alone and the line stays ordinary on high-speed track; that refusal goes.
- **A player with default headways for new lines:** a click that changes the type also changes the headways, and that joined edit still works out all trains before the answer (`applyModeDefault`). No worse, not fixed.
- At worst a click waits for one round of the settle (2.3 of 34 G instructions on big, notes/T-7966.md) or, once the timing has begun, for its rest (up to 5.6 G, about 1 s).

## 4. Waypoints, moved and deleted stops
Unchanged: they never go through `withAutoFast`, so they answer at once already, and they don't set the type. A waypoint that takes a new line onto high-speed track changes it at the next stop click.

## 5. Saves and figures
No format change; a save settles first, so it never holds an owed click. Quick clicks are worked out as one edit, as on any other line since T-4442. Held saves and the landing's figure check make no stop clicks with the switch on, so both must come out unchanged.

## 6. Proof
Rust: cases called from `t6567_line_delete_and_new_are_answered` (R102), so the number of tests stays. Fixture: `one_stop_line` (`runrows_tests.rs`), with more stations. The twin runs with `set_answer_first(false)` and the switch off; its type is picked by hand just before the click:
1. **Order of events.** Stop 2 on high-speed track: type high-speed, route there, still owed, cash, cars and `take_trains_bought` untouched. Stop 3 before any settle: same owed run. Settle: only high-speed cars rose, cash fell by their price, once. After one click, save, cash and cars equal the twin's.
2. Ordinary stop 2, high-speed stop 3, no settle between: no ordinary car is bought. And the reverse.
3. Undo and redo of each click, owed and settled: one step each; undo brings the old type back.
4. Too little cash: made, high-speed, cash below zero after the settle.
5. **The scope.** `with_type` round a click that is refused, and round one that returns early: type and save as before, `stop_memo` empty. Round a removal that is taken back and tried again: the twin's save.
6. **A loop click that changes the type** (bug 1), with another line's click still owed and too little cash: closing the loop leaves cash, cars and `take_trains_bought` as before it. After the settle the cars that rose are this line's high-speed ones and the other line's own, each paid once. Apart from cash and cars the save equals the twin's (the twin also bought trains for the open line). Undo opens the loop again with the old type.
7. **The result** (bug 2): another line's click, its work finished by a quote (`line_types_cars`, which leaves it in `owed_pending`), then a click that changes the type: `dirty_lines` names the other line. The same in case 6 for what its take-back settled.
8. Switch off, or a type that fits: the plain click's save. `STOP_SPLIT` comes back as it is. A platform click that changes the type keeps its tier. Auto-build crossovers on and off.

Counts: `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step above master's (none uses the switch). It can't show the gain, so one scratch script (copy `scratch/t8292p/busy.mjs`) counts on big, old call order against new: a third stop with the second's work owed, and a second stop over HSR1. Done when the new answers hold no `services_begin` and no `settle_counts`. Look: big save, new line over HSR1, three quick stops, one undo; type, cash and cars before and after.

**Gain, estimated** from T-8294.md (answer 0.4 s, trains in at 3.8 to 4.7 s), big save: a third stop a second after the second, about 4 to 5 s today, then 0.5 to 1 s (80 to 90% of that click's wait). A second stop on high-speed track, about 4 s with T-8637, then 0.6 to 0.9 s, as the click is made twice (about 80%). Typical save: under 0.1 s.

Risk: a commit that misses `as_stored` would store the new type as the old one, and undo would keep it; the assert and tests 3 and 5 are for that. After a loop click that changed the type, the ledger may book the trains to no line (`by_rise` compares with the line as settled); the sum is right. No cache, no scan in a loop. Deletes `withAutoFast` whole.
Docs: `docs/ui-building.md` "Markers and clicks" ("The type is set before the stops and both undo together" becomes one edit). Changelog: one line, big saves. Strings: none. T-8639 stands unchanged.
75 minutes, one worker (Gemini Neon), Opus review for the money and the scope. Done: `agent_cargo.py test --full`, typecheck, WASM, gates, the counts and the look above.

## Production files
- trainworld/sim/src/track/wasm.rs
- trainworld/sim/src/track/wasm/edits.rs
- trainworld/sim/src/track/wasm/platforms.rs
- trainworld/sim/src/track/wasm/lines.rs
- trainworld/sim/src/track/wasm/tests/answer_tests.rs
- trainworld/sim/src/track/wasm/runrows_tests.rs
- trainworld/app/src/workers/clockEdits.ts
- trainworld/app/src/workers/clockPanic.ts
- trainworld/docs/ui-building.md
- trainworld/changelog/next.json

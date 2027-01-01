# T-8640 plan: a new line's stop click and its train type are one edit

January 1, by reading only; nothing was run. Read on t8637 (`line_fast_share`) and t8294 as if landed. Build after both. One landing.

**Worth building, for two waits.** (1) The one in the task. (2) One that T-8637 brings: on high-speed track the second stop now changes the type, and `withAutoFast` then takes the click back, sets the type and clicks again as a joined edit. `run_answered` sends joined edits the whole way (`edits.rs:185`), so that click answers only after all its train work. T-8294's 4.1 to 0.4 s was measured on just such a click (1810 to 1576, over HSR1), without T-8637; with both landed it is about 4 s again.

## Rule
**A stop click on a new line carries its train type: one edit, one undo, answered at the click. Trains are bought once, when the train work of all the clicks owed is done, for the types the lines have then.** No click is taken back, so no cash or cars are put back.
Nothing simpler works: only deleting `settleOwedNow()` fixes the first wait, but keeps the second, and the cash put back could then undo a purchase for an earlier click. Track rule rows: 0 added, 0 removed.

## 1. What is finished early today, and why
`withAutoFast` is used by `setStops`, `toggleStop`, `toggleStops`, `oneWayStop` and `platformStop`, only with `autoFast`. It settles so that the cash and cars it notes include what earlier clicks owe. If the click were answered first and the rest left as it is:

| | What would go wrong today | After this plan |
|---|---|---|
| cash, cars | type change: earlier clicks' trains are paid in between (`set_line_type` pays first), then the old cash and cars are put back: free trains in the ledger, none in the fleet | nothing is put back |
| train type | nothing: T-8637 reads the route, not the service | same |
| undo | nothing: two joined edits | one edit |
| a loop's other way | nothing: `line_fast_share` adds `back_path`, there at the click | same |
| buses, ferries | never here: share 0, and their stops have their own edits | same |

So only a type change needed the settle. For every other click it is pure waiting. It is worse than it looks: the click first calls off the running settle (`signForEdit`), then `settleOwedNow` starts it again and runs it whole.

## 2. The change
**Sim** (`wasm/edits.rs`): `set_auto_type(on)`, a switch beside `join_edit`, and a helper `typed(id, edit)`:
1. Switch off, in a dry run, not a rail line, or an ordinary line on a network without high-speed track (one pass over piece kinds, ends at the first): just `edit`.
2. Else `edit` in `self.dry(false, ..)`, and read there the line's type and `line_fast_share`. Refused, no route, broken, or the type already right: `edit` for real. It reuses what the trial worked out (`stop_memo.outcome`) for an added stop.
3. Else a second dry run: `set_line_type`, then `edit`, so the route is searched for the new type, as today. Keep the ops after the type's own, the crossovers placed (`DryRun.ops`) and the click's tier. The click's `LineData` already has the new type, so the type needs no op of its own. Commit them as one op as the memo's replay does (`platforms.rs`, `CommitOutcome::Accepted`: `with_detour_offer`, `commit_turnback_op`, `note_placed_turnbacks`), then set `last_click_tier`. If the second trial is refused: `edit` as the line is, as today.

Call it in `record_stop_click` (`add_stop`, `one_way_stop`), `take_stop`, `platform_stop`, `set_stops` and the group part of `toggle_stops`; the edit runs up to three times, so it is a `Fn`. Not in `exact_edit` or `commit_stop_edit`, which other edits and `set_line_with_trains` use. Trials don't nest: step 1 sees to it.

**App** (`clockEdits.ts`): `apply` sets the switch from `op.autoFast` and clears it in its `finally`, beside `join_edit(false)`. The four cases call their edit plainly. `clockPanic.ts`: only the comment on `replayable` changes (the click no longer settles anything); its `autoFast` exclusion stays.
`addLine` keeps its own type step: it works on unused track, buys no trains (a new line starts at none) and takes 0.26 to 0.83 s (notes/T-8294.md).

## 3. What the player sees, in time order (big save)
- **Three stops, quickly.** Each stop and the line show within about a second of its click, the line solid in its colour. Trains and figures come once, about 4 s after the last click. Cars are bought then, once.
- **The type changes** (either way). The type and route show at the click, the cars after. If ordinary trains were still owed from the click before, they are never bought. If they were already bought, they stay as spares, as today.
- **Undo in between.** A click that left the type alone leaves the owed work at once, and nothing is bought for it. Undoing a click that changed the type finishes the train work first (`takes_back` refuses it, T-6567), as today: cars of that type are then bought and stay as spares. Left as it is.
- **The same stop clicked off again at once** finishes the work first (`row_back`), as on every line. Left. Clicks still queued together cancel out already (`toggle_stops`).
- **Not enough cash.** The click goes ahead and cash goes below zero when the trains are bought, as for every stop click (Anita 11-25, and 12-20 for new lines, a-2026-12-20-23). Today a type change is refused alone and the line stays ordinary on high-speed track; that refusal goes.
- **A player with default headways for new lines:** a click that changes the type also changes the headways, and that joined edit still works out all trains before the answer (`applyModeDefault`). It buys high-speed cars at the old headway first, as today. No worse, not fixed: a follow-up only if someone meets it.
- At worst a click waits for one round of the settle (2.3 of 34 G instructions on big, notes/T-7966.md) or, once the timing has begun, for its rest (up to 5.6 G, about 1 s).

## 4. Waypoints, moved and deleted stops
They never go through `withAutoFast`, so they answer at once already. They don't set the type either: a waypoint that takes a new line onto high-speed track changes it at the next stop click. Unchanged; see "Not asked for".

## 5. Saves and figures
No format change; a save settles first, so it never holds an owed click. Opening a save asks for no type. Figures after one click are the same as on the whole path (test 1). Quick clicks are worked out as one edit, as on any other line since T-4442. Held saves and the landing's figure check make no stop clicks with the switch on, so both must come out unchanged.

## 6. Proof
Rust: cases called from `t6567_line_delete_and_new_are_answered` (R102), so the number of tests stays. Fixture: `one_stop_line` (`runrows_tests.rs`), which has set train counts, with more stations. Each against a twin with `set_answer_first(false)` and the same switch:
1. **Order of events.** Stop 2 on high-speed track: type high-speed, route there, still owed, cash, cars and `take_trains_bought` untouched. Stop 3 before any settle: same owed run. Settle: only high-speed cars rose, cash fell by their price, once. Save, cash and cars equal the twin's after one click; the save also equals one where the type was picked by hand first.
2. Ordinary stop 2, high-speed stop 3, no settle between: no ordinary car is bought. And the reverse.
3. Undo and redo of each click, owed and settled: one step each, save equal to the twin's.
4. Too little cash: made, high-speed, cash below zero after the settle.
5. Switch off, or a type that fits: the same save as the plain click. A refused click and `STOP_SPLIT` come back as they are. A platform click that changes the type keeps its tier. Auto-build crossovers on and off.

Counts: `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step above master's (none uses the switch). It can't show the gain, so one scratch script (copy `scratch/t8292p/busy.mjs`) counts on big, old call order against new in the same run: a third stop with the second's work owed, and a second stop over HSR1. Done when the new answers hold no `services_begin` and no `settle_counts`.
Look: big save, new line over HSR1, three quick stops, one undo; type, cash and cars before and after.

**Gain, estimated** from notes/T-8294.md (answer 0.4 s, trains in at 3.8 to 4.7 s), big save:
- third stop a second after the second: about 4 to 5 s today, 0.5 to 1 s after: 80 to 90% of that click's wait, 3 to 4 s. All trains in after about 5.5 s instead of 9.
- second stop on high-speed track: about 4 s (with T-8637), then 0.4 to 0.6 s: about 85%.
- typical save: under 0.1 s, not noticeable. Cost: the trial adds up to one more click's own work (about 0.15 G, 0.04 s) on networks with high-speed track.

## Edit time and risk
No scan in a loop, no cache; derived state: none. The risk is the replay of a trial's ops (crossover ids, offer, tier), which the memo already does for one op. If test 1 or 3 differs from the twin in 2 runs, stop and report; the fallback is to delete the settle and the put-back and settle only on a type change, which gives the first gain alone.

## Deletes
`withAutoFast` whole: the settle, the cash and cars put back, the take-back, the joined second edit, the summed charges. Nothing old is kept beside the new way.

## Not asked for
Should a waypoint or a stop removed in the panel set a new line's type too, as a stop click does? Cheap with the switch (an `autoFast` on those edits). I'd leave it.

Docs: `docs/ui-building.md` "Markers and clicks" ("The type is set before the stops and both undo together" becomes one edit). Changelog: one line, big saves. Strings: none. After this T-8639 stands unchanged.
75 minutes, one worker (Gemini Neon), Opus review for the money. Done: `agent_cargo.py test --full`, typecheck, WASM, gates, the counts and the look above.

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

VERDICT: simplest

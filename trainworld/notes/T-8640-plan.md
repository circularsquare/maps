# T-8640 plan: a new line's train type is worked out where its route is stored

January 1, by reading only (t8637, with t8294 as if landed); nothing was run. Replaces the earlier plan (a scope round each commit). T-8639 is folded in. Start once t8637 and t8294 are on master. One landing. Neon checks this once.

**Two waits on a big save.** A stop clicked right after another on a new line waits for all train work of the first (`withAutoFast` settles first). And on high-speed track the second stop changes the type, which is made today by taking the click back and making it again as a joined edit, the whole way: about 4 s.

## Rule
**While a line is being drawn, its type follows its route, in the same edit that stores the route: more than half its km on high-speed track gives high-speed trains, else a high-speed line becomes ordinary.** One edit, one undo, answered at the click; its cars are bought once, when the owed train work is done.
`store_type` (`net/edit.rs:219`) already makes a line a tram line this way. Track rule rows: 0 added, 0 removed.

## How the sim knows
- **Being drawn** is the page's `newLine`, as now: from New line until Edit stops closes. Only then does a stop click carry `autoFast`. `apply` passes the line to the sim (`auto_type(line)`, stored as `net.auto_type: Option<u32>`) and clears it in its `finally`, beside `join_edit(false)`. No save field.
- **An existing line** sends no `autoFast`, so `store_type` does for it exactly what it does now. Other lines moved by the same edit have another id, so they aren't touched either.
- **Picked by hand:** the train buttons in the line's panel clear `newLine` for that line as they send the pick (`LineInspector.tsx`), so a click made before the answer comes keeps the pick too. Today the page guesses a hand pick by comparing the type with the one it last noted, which is what T-8639 trips over. Two small differences: undoing the pick, or a refused pick, no longer brings the automatic type back.
- **Undo and redo (T-8639):** both put the line back word for word (`put_line_with_service`), type included, without `store_type`. With nothing noted on the page, the next stop on high-speed track gives high-speed trains again.

## The change
- **`store_type`:** after the type it works out now, if `auto_type` is this line, the type is no tram, and the route goes both ways (`d.path` not empty, and `d.back` unless `line_runs_once`): `fast_share(d) > 0.5` and not high speed: `HighSpeed`; not, and high speed: `Train`. Metro and intercity stay on ordinary track, as today. It runs before the edit compares old and new service, so schedules, owed work and the inverse follow by themselves.
- **`fast_share(d)`** in `net/edit.rs`: T-8637's sum over both runs, with the stretch really run (`travelled`), on the line data in hand, as the line isn't stored yet.
- **The search is not run again** with the new type. Track is timed by its own limit, not the train's; the type only changes stands (30 or 60 s) and acceleration where a train reverses or stands on the way. The next click searches with the new type. This is the one approximation.

## Deleted
| Where | What |
|---|---|
| `clockEdits.ts` | `withAutoFast` whole: the settle, the cash and cars put back, the take-back, the joined second edit, the summed charges; the `set` closures of five cases; `addLine`'s own `set_line_type` step (it passes its new id instead) |
| `wasm/runrows.rs` | `line_fast_share`, T-8637's second look; its sum moves to `fast_share` and its tests call that |
| `lineTool.ts`, `tools.ts` | `noteFast` and its call, the type compare in `autoFast`; the `type` field of `newLine` (`ui.ts`, `lineActions.ts`) |
| `clockPanic.ts` | the `autoFast` exception in `replayable`: the click is one plain edit now, made again through `apply` |

## Every kind of click
All end in `Op::Line`, which is stored through `store_type`.
- **Add, platform, one-way stop, a group of clicks, set stops:** one edit with the type in it.
- **Closing or opening a loop:** the same. Nothing is taken back to judge the type, so it doesn't wait.
- **Removal:** the type follows what is left. With under two stops or no route the type stays, so a try that ends without a route and is taken back costs no train work.
- **Crossovers laid by the click:** the batch stores the line again after them, and lines moved later in the edit are `Op::Line` too (`reroute.rs:454`, `495`). Each time the type is worked out again; the last route counts. Trials and sketches during the click see the same rule.
- **Trams:** decided first, left alone. **Buses, ferries:** never reach `store_type`.
- **Waypoints and stops removed in the panel:** no `autoFast`, so unchanged; the next stop click sets the type.

## What the player sees when a click changes the type (big save)
1. At the click, about 0.4 s: the stop, the route and the train button, all at once. Cash and cars haven't moved.
2. About 4 s after the last click: trains and figures. Cash falls once, for the new type's cars. Ordinary trains still owed from an earlier click are never bought; ones already bought stay as spares, as today.
3. Too little cash: cash goes below zero at step 2, as for every stop click (Anita 11-25 and 12-20, a-2026-12-20-23). Today the type change alone is refused.
4. Undo of that click: the old route and type; it finishes the owed train work first, so the cars are bought and stay as spares (T-6567), as today.
5. Still slow: a player with own default headways waits about 4 s on a click that changes the type (`withKindHeadways` joins a second edit). Not fixed here.

## Proof
1. **First, failing:** `auto_type` in place but ignored by `store_type`. Fixture `one_stop_line(true, None)`; stop 2 by `set_stops`, not settled. Expected: high speed, work owed, cash, cars and `take_trains_bought` untouched. Then settle: only high-speed cars rose, paid once.
2. Two stops, undo, click again: high speed again (T-8639). Redo: high speed. One undo takes back stop and type.
3. Ordinary stop 2, high-speed stop 3, no settle between: no ordinary car bought. And the reverse.
4. `auto_type` off, or naming another line: the type and the save are the plain click's.
5. A click that lays crossovers, a closed loop, a removal that leaves no route, a tram line: type as the rules above, before any settle.
Cases go into `t6567_line_delete_and_new_are_answered` (R102), so the number of tests stays.

Counts on the big save: `edit-work.mjs` on typical, then big: no step above master's. One scratch script counts a third stop with the second's work owed, and a second stop over HSR1, before and after: the new answers hold no `services_begin` and no `settle_counts`. Look: big save, new line over HSR1, three quick stops, one undo, one more stop, then a type picked by hand and a last stop, which keeps it; button, cash and cars each time.
**Gain, estimated:** third quick stop from 4 to 5 s to 0.5 to 1 s; second stop on high-speed track from about 4 s to about 0.4 s. Typical save: under 0.1 s.
Done: `agent_cargo.py test --full`, typecheck, WASM, gates, the counts and the look. Docs: `ui-building.md` "Markers and clicks" (one edit), `architecture.md` (the `autoFast` exception). Changelog: one line. Strings: none.

## Production files
- trainworld/sim/src/track/net.rs
- trainworld/sim/src/track/net/edit.rs
- trainworld/sim/src/track/net/store.rs
- trainworld/sim/src/track/net/append.rs
- trainworld/sim/src/track/net/service.rs
- trainworld/sim/src/track/wasm/edits.rs
- trainworld/sim/src/track/wasm/runrows.rs
- trainworld/sim/src/track/wasm/runrows_tests.rs
- trainworld/sim/src/track/wasm/turns_tests.rs
- trainworld/sim/src/track/wasm/tests/answer_tests.rs
- trainworld/app/src/workers/clockEdits.ts
- trainworld/app/src/workers/clockPanic.ts
- trainworld/app/src/map/lineTool.ts
- trainworld/app/src/map/tools.ts
- trainworld/app/src/game/ui.ts
- trainworld/app/src/game/lineActions.ts
- trainworld/app/src/ui/inspector/LineInspector.tsx
- trainworld/docs/ui-building.md
- trainworld/docs/architecture.md
- trainworld/changelog/next.json

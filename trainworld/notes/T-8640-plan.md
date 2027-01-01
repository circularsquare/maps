# T-8640 plan: a new line's train type is worked out at the end of the edit that routes it

January 1, by reading only (t8637, with t8294 as if landed); nothing was run. Replaces the earlier plan (a scope round each commit). T-8639 is folded in. Start once t8637 and t8294 are on master. One landing. Second version, after notes/T-8640-check.md: the type is set once the track's lengths are final, not in `store_type`.

**Two waits on a big save.** A stop clicked right after another on a new line waits for all train work of the first (`withAutoFast` settles first). And on high-speed track the second stop changes the type, which is made today by taking the click back and making it again as a joined edit, the whole way: about 4 s.

## Rule
**While a line is being drawn, its type follows its route, in the same edit that routes it: more than half its km on high-speed track gives high-speed trains, else a high-speed line becomes ordinary.** One edit, one undo, answered at the click; its cars are bought once, when the owed train work is done.
Lines are already routed again and sorted onto passing tracks this way, as follow-ups of the edit. Track rule rows: 0 added, 0 removed.

## How the sim knows
- **Being drawn** is the page's `newLine`, as now: from New line until Edit stops closes. Only then does a stop click carry `autoFast`. `apply` passes the line to the sim (`auto_type(line)`, stored as `auto_type: Option<u32>` on `TrackWorld`) and clears it in its `finally`, beside `join_edit(false)`. No save field.
- **An existing line** sends no `autoFast`, so nothing changes for it. Other lines moved by the same edit have another id, so they aren't touched either.
- **Picked by hand:** the train buttons in the line's panel clear `newLine` for that line as they send the pick (`LineInspector.tsx`), so a click made before the answer comes keeps the pick too. Today the page guesses a hand pick by comparing the type with the one it last noted, which is what T-8639 trips over. Two small differences: undoing the pick, or a refused pick, no longer brings the automatic type back.
- **Undo and redo (T-8639):** both put the line back word for word (`put_line_with_service`), type included, and run no follow-ups. With nothing noted on the page, the next stop on high-speed track gives high-speed trains again.

## The change
- **Where:** in `apply_rerouted_inner` (`world/reroute.rs`), after the follow-up that routes the lines again (line 296) and before `passing_stations_touched` (line 300). All track is laid and measured by then. Not at the very end (line 382): a line's pace there includes its type, so a line just made high-speed would not be sorted onto the passing tracks until a later edit.
- **What:** only for a real edit (`Apply::Edit`), when `auto_type` is a live line that isn't broken, has a route, and runs ordinary or high-speed trains (not all of `is_picked()`, which also holds Metro and Intercity: those are only ever the player's pick). If `line_fast_share > 0.5` and it isn't high speed, or the other way round, one `follow_up` with `Op::Line` and the new type. Metro and intercity stay on ordinary track, as today.
- **`line_fast_share`** stays as T-8637 wrote it, but moves from `TrackApi` to `Network` (`net/paths.rs`), where the sim can read it. One copy. It reads the line as stored, so an empty way back counts nothing.
- **The same edit:** `follow_up` puts its inverse into the edit's own and its touched lines into the edit's own, so it is one undo, one redo and one owed piece of work. After a crash the click is made again through `apply`, which names the line again.
- **Only clicks that stand change the type.** Every take-back inside a click is of a try that ended broken or without a route (`crossovers.rs:314`, `platforms.rs:1413`, `1449`), and those keep the type. So the type never makes `sets_rates` true for them, and taking them back costs what it does on any line. A refused edit is undone before anything is owed. Previews and `row_back` aren't `Apply::Edit`.
- **The search is not run again** with the new type. Track is timed by its own limit, not the train's; the type only changes stands (30 or 60 s) and acceleration where a train reverses or stands on the way. For a player: the line can take a way with a reversal that high-speed trains would avoid, and the next stop click may then move that stretch, as after picking the type by hand today.

## Deleted
| Where | What |
|---|---|
| `clockEdits.ts` | `withAutoFast` whole: the settle, the cash and cars put back, the take-back, the joined second edit, the summed charges; the `set` closures of five cases; `addLine`'s own `set_line_type` step (it passes its new id instead) |
| `wasm/runrows.rs` | `TrackApi::line_fast_share`, T-8637's second look from the page; the function moves to `Network` and its tests call it there |
| `lineTool.ts`, `tools.ts` | `noteFast` and its call, the type compare in `autoFast`; the `type` field of `newLine` (`ui.ts`, `lineActions.ts`) |
| `clockPanic.ts` | the `autoFast` exception in `replayable`: the click is one plain edit now, made again through `apply` |

## Every kind of click
- All are routed in `apply_rerouted_inner`. **Add, platform, one-way stop, a group of clicks, set stops:** one edit with the type in it.
- **Closing or opening a loop:** the same. Nothing is taken back to judge the type, so it doesn't wait.
- **Removal:** the type follows what is left. With under two stops or no route the type stays.
- **Crossovers laid by the click:** part of the same batch, so they are laid, and the pieces they cut measured, before the share is read.
- **Trams, buses, ferries, monorail, cable cars, maglev:** not a type the player picks (`is_picked()`), left alone.
- **Waypoints and stops removed in the panel:** no `autoFast`, so unchanged; the next stop click sets the type.

## What the player sees when a click changes the type (big save)
1. At the click, about 0.4 s: the stop, the route and the train button, all at once. Cash and cars haven't moved.
2. About 4 s after the last click: trains and figures. Cash falls once, for the new type's cars, if the line can run then. Crossovers a click lays are blueprints until Edit stops closes, so a line that needs them buys its cars only after that. Ordinary trains still owed from an earlier click are never bought; ones already bought stay as spares, as today.
3. Too little cash: cash goes below zero at step 2, as for every stop click (Anita 11-25 and 12-20, a-2026-12-20-23). A track's New line, which starts with both stops, does the same. Today the type change alone is refused.
4. Undo of that click: the old route and type; it finishes the owed train work first, so the cars are bought and stay as spares (T-6567), as today.
5. Still slow: a player with own default headways waits about 4 s on a click that changes the type (`withKindHeadways` joins a second edit). Not fixed here.

## Proof
1. **First, failing:** `auto_type` in place but not used yet. Fixture `one_stop_line(true, None)`; stop 2 by `set_stops`, not settled. Expected: high speed, work owed, cash, cars and `take_trains_bought` untouched. Then settle: only high-speed cars rose, paid once.
2. Two stops, undo, click again: high speed again (T-8639). Redo: high speed. One undo takes back stop and type.
3. Ordinary stop 2, high-speed stop 3, no settle between: no ordinary car bought. And the reverse.
4. `auto_type` off, or naming another line: the type and the save are the plain click's.
5. **Crossovers:** a click that lays some on half high-speed track, sized so that lengths from before the cut would give the other type: the type right at the click, and the same after the settle.
6. **A try taken back:** a removal that first ends without a route, with another line's click owed: still owed afterwards, cash and cars untouched, type unchanged.
7. A closed loop, and a tram line: type as above, before any settle. A passing station on the route is sorted as after picking the type by hand.
Cases go into `t6567_line_delete_and_new_are_answered` (R102), so the number of tests stays.

Counts on the big save: `edit-work.mjs` on typical, then big: no step above master's. One scratch script counts a third stop with the second's work owed, and a second stop over HSR1, before and after: the new answers hold no `services_begin` and no `settle_counts`. Look: big save, new line over HSR1, three quick stops, one undo, one more stop, then a type picked by hand and a last stop, which keeps it; button, cash and cars each time. **Gain, estimated:** third quick stop from 4 to 5 s to 0.5 to 1 s; second stop on high-speed track from about 4 s to about 0.4 s. Typical save: under 0.1 s. Done: `agent_cargo.py test --full`, typecheck, WASM, gates, the counts and the look. Docs: `ui-building.md` "Markers and clicks" (one edit), `architecture.md` (the `autoFast` exception). Changelog: one line. Strings: none.

**From the last check (01-01, "simplest"):** guard with `!net.is_bus(id) && !net.is_ferry(id)` beside `is_picked()`, as money.rs does; the fourth take-back is crossovers.rs:1071, and it is safe for the same reason as the other three. Moving onto another platform track after line 300 can only flip a share within a hair of one half: leave it.

## Production files
- trainworld/sim/src/track/world.rs
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/track/world/reroute.rs
- trainworld/sim/src/track/net/paths.rs
- trainworld/sim/src/track/wasm/edits.rs
- trainworld/sim/src/track/wasm/runrows.rs
- trainworld/sim/src/track/wasm/runrows_tests.rs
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

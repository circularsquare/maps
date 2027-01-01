# T-8713 plan: a picked platform stays picked when Exact stops goes on and off

**Anita's answer (01-01, 13:38): yes, platforms clicked while Exact stops is on stay picked after it is turned off.** It replaces the call of 2026-12-03 in DECISIONS.md; the landing rewrites that line.

Plan, 2027-01-01, read on master 94ddf5989 and tree `linemarks` (T-8689, lands first). Nothing was run. [R] = read in the code, [E] = estimate.
T-8689 changes only `edit_stop_only` in `wasm/lines.rs`, so nothing here overlaps it; only the save level number comes after its own.

**Say first.** This changes a recorded call. DECISIONS.md 2026-12-03 (Anita, T-5416): "turning Exact off converts stops to Auto". Goal Track 6 (hers, 12-14) is newer: "Anything you pick (a platform, a track, a station's size and side, a waypoint) stays as you picked it through later edits." The plan follows the goal. Platforms clicked **while** Exact is on are the one part to ask her about ("Not asked for"). Build after her answer.

## The finding, checked
True, and wider than the review says [R]. `set_line_exact` off sets every stop's `pin` to Auto. At a Terminal with one sign picked, the list of one (`lit`) stays, so the sign stays lit, but `turns_here` is false and a later route may go past. A second on: `hold` takes that list for the game's own and clears it; the second off then lights two (`second_platform`). A list of two the player picked stops binding too, and a platform picked at any other stop is lost without a sign of it.

## Rule
**A stop says who set its platform: the game (Auto), Exact stops (Held) or the player (Pinned). Exact on turns Auto into Held, Exact off turns Held into Auto, and neither touches Pinned.**

So yes, the pick is kept in one place, the stop's own `pin`, and nothing is saved and put back. Today `Pinned` means two things, "the player chose it" and "Exact stops holds it", which is the whole fault.
- Not simpler: `pin` for the player alone, and "held" read from the line's `exact`. About 45 places ask a stop without having its line (`RunStop::is_pinned`, list below).
- Not enough: the review's fix (keep the pin where one platform is lit). Picks of two platforms, and at stops that aren't a Terminal's end, would still be lost.

## What changes
- `runs.rs` `Pin`: a third value, `Held`. `is_pinned` is true for Held and Pinned, so routing, clicks, hovers and signs on an Exact line stay as they are.
- `RunStop::hold`: an Auto stop becomes Held (the game's list of one goes, as now); any other stays as it is.
- `RunStop::prefer_pinned`: a Pinned stop goes before a Held one where two copies become one. Otherwise the order is today's.
- `set_line_exact`: off turns only Held into Auto. The step that lights a second platform takes only ends that are Auto after that, the same test `second_platforms` uses.
- `wasm/passed_end.rs` `passed_as` and the two moves in `turn_back`: the game moves these stops, so they keep the pin of the stop they come from, where `pin_to` would make a Held one the player's. The same holds for `send_past` there and `end_turned` in `wasm/stop_places.rs`, which move a stop through `move_visit` and its `pin_to`: both give the moved stop its own pin again. One exception in `send_past`: where the end lands on the very platform clicked (it returns true), the click picked it and it is Pinned. `move_visit` itself stays as it is, since its other callers are the player's clicks.
- `line_visits`: the app still gets 0 or 1 (`is_pinned`), so no app code changes.
- Saves: `LRS1` flag 128 for Held, beside flag 4, which stays set for both (the reader refuses it today, so a new save level). Old saves, once on load: a pinned stop of an Exact line becomes Held, except one with a list of exactly one platform, which only a player's click makes. Turning Exact off there does what it does today. `LXS2` and `migrate_runs` give Held to Exact lines too.

## What the player will see
Pick a platform at a Terminal, or at any stop, turn Exact stops on and off: the platform is still picked and trains still turn there after later edits. A second on and off lights nothing new. Stops nobody picked go back to automatic, as now.
Lines already on Exact stops in old saves: as today when it is turned off, and a single picked Terminal sign is now held.

## Not asked for
- **Platforms clicked while Exact stops is on stay picked after it is turned off.** Today they go back to automatic. Yes or no? I'd say yes (goal Track 6). The cost: whoever clicked every platform of a line frees a stop by taking it off and clicking its station again.
  If no: don't build this. Take the review's fix instead (20 minutes, no save level) and accept that other picks are lost.

## Readers
Writers of `pin` (`grep "Pin::\|\.hold()\|pin_to(\|RunStop::pinned("`, no tests). Owner: `RunStop`.

| Place | After |
|---|---|
| `runs.rs:239` `pin_to`, `:235` `pinned`; `wasm/platforms.rs:223, 347, 639, 677, 733, 735, 1287, 1740, 1789`; `wasm/stopchip.rs:48, 59`; `wasm/stop_places.rs:400` | the player's click: Pinned, unchanged |
| `wasm/crossovers.rs:477` | unchanged |
| `runs.rs:281` `hold`, called at `runs.rs:1118, 1134`, `wasm/lines.rs:155` | Held |
| `passing.rs:446` | a trial, put back at `:455`; unchanged |
| `wasm/platforms.rs:1042` | a trial, never stored; unchanged |
| `wasm/passed_end.rs:35, 182, 213` | keep the pin |
| `move_visit` (`wasm/platforms.rs:728`), called by the game at `wasm/passed_end.rs:55` and `wasm/stop_places.rs:764` | keep the pin |
| `move_visit`, called for a click at `wasm/lines.rs:1018`, `wasm/platforms.rs:225, 1694, 1747`, `wasm/stop_places.rs:793` | Pinned, unchanged |
| `wasm/lines.rs:157` | Held to Auto when off; a stop without platform stays Auto when on |
| `circuit.rs:121, 130`, `ring.rs:94`, `runs.rs:45, 1101, 1227` | Auto, unchanged |
| `save/blocks/late.rs:165, 255, 286`, `save/migrate_runs.rs:499` | as under Saves |
| `perdir.rs:753` | compared and dropped; unchanged |

Read as a number: `wasm/lines.rs:200, 212` (change). `== Pin::Auto`: `passing.rs:144`, `runs.rs:331, 830`, `wasm/onetrack.rs:300`, `save/migrate_runs.rs:371, 382`: right as they are.
`is_pinned()`, meaning unchanged: `circuit.rs:116`; `invariants.rs:280`; `net/cut_off.rs:514`; `net/cycle.rs:156, 417`; `net/paths.rs:386`; `net/propose.rs:557`; `runs.rs:41, 185, 278, 310, 312, 315, 333, 540, 558, 585, 597, 754, 816, 844, 846, 945, 1100, 1109, 1214, 1224, 1328`; `save/migrate_runs.rs:48`; `wasm/mend.rs:245`; `wasm/onetrack.rs:236, 243`; `wasm/order_table.rs:601, 602`; `wasm/passed_end.rs:113, 193, 194`; `wasm/platforms.rs:288, 331, 344, 938`; `wasm/polylines.rs:1448`.

## Tests (existing ones extended; no new track test)
- `plats_tests` `an_arrow_at_a_terminal_is_a_stop_like_any`, last loop: after on and off the picked sign's end still must turn there (`turns_here`), also after a second on and off and after save and load; the arrow case stays as it is.
- `plats_tests` `t7908_a_switch_leaves_ends_open`: an end nobody picked is Held when on and Auto with both platforms when off; the picked end is Pinned throughout. Also a platform picked partway on a normal line.
- `plats_tests` `older_saves_keep_the_platforms_ends_used`: an Exact line from the level before loads with Held ends, one with a single picked sign loads Pinned.

Expected results that change, approved here (the builder lists any other and stops):
- `an_arrow_at_a_terminal_is_a_stop_like_any`, two clicks, then the arrow clicked and taken off: Exact off keeps the one sign lit that was lit with Exact on. Today it lights both.
- `t7908`: the open end's pin reads Held, not Pinned.
- `capacity/tests.rs` `t6542_terminal_platforms_turn_separately`, step 3 "One picked (L1) and one unpicked (L2)": L2's platform was clicked, so turning Exact off no longer unpicks it. Free it by taking the stop off and adding the station again; the expected figures stay.
- `exact_tests.rs` `t7152_exact_toggle_unrouted_and_stop_passed`, two assertions: the stops of a routed Exact line nobody clicked, and the station put in by `stop_passed`, read Held, not Pinned. Their sides and platforms stay.
- `plats_tests` `older_saves_keep_the_platforms_ends_used`, "a picked end stays": that save holds no list of one, so the end loads Held, not Pinned. Its platform, route and trains stay; compare those as now and the pin as Held.

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` passes. Later routes of a line switched off can differ, so the landing's figure run applies. No game run: no app code changes.

## Edit time, derived state, rules
Edit time: nothing added; one comparison per stop in an edit that already walks them. Derived state: none.
Track rule rows: 0 added, 0 removed (R48 and R93 stay true). Goals: Track 6 becomes truer, none further away. No new refusal.
Waypoints: no change, they have no platform pick.
Docs: `docs/track-and-service.md` "Exact stops" (switching back) and the sentence on which ends get a list; `docs/ui-building.md` "Turning it off makes every stop Auto"; the `LRS1` comment. DECISIONS.md 12-03's clause is the orchestrator's to replace. One raw changelog item.

## Deletes
- `set_line_exact`'s reset of every stop to Auto, and its own test for which ends get a second platform (`lit != 0`).
- No old model stays: old saves are converted on load.

## Production files
trainworld/sim/save-levels/T-8713.level (new)
trainworld/sim/src/track/runs.rs#Pin#RunStop#settle_auto
trainworld/sim/src/track/wasm/lines.rs#set_line_exact#line_visits
trainworld/sim/src/track/wasm/passed_end.rs#passed_as#turn_back#send_past
trainworld/sim/src/track/wasm/stop_places.rs#end_turned
trainworld/sim/src/track/save.rs#HELD_LEVEL (new)
trainworld/sim/src/track/save/blocks/late.rs#write_lrs1#read_lrs1#read_lxs2
trainworld/sim/src/track/save/migrate_runs.rs#migrate_runs
trainworld/sim/src/track/wasm/plats_tests.rs#an_arrow_at_a_terminal_is_a_stop_like_any#t7908_a_switch_leaves_ends_open#older_saves_keep_the_platforms_ends_used
trainworld/sim/src/track/wasm/exact_tests.rs#t7152_exact_toggle_unrouted_and_stop_passed
trainworld/sim/src/track/capacity/tests.rs#t6542_terminal_platforms_turn_separately
trainworld/docs/track-and-service.md
trainworld/docs/ui-building.md

Estimate: 75 minutes [E]; one landing. Builder: Gemini Neon (track work).

VERDICT: simplest

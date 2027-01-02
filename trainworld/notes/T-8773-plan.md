# T-8773 plan: offline, Construct leaves out what isn't downloaded

**Call made mid-build, 01-02 01:33 (orchestrator, to nowater):** I read your diff and Opus reviewed it (artifacts/trainworld/review/nowater-T-8773-code-written-20270102013101514414-opus.md, read it whole). One finding, to fix as it says: a planned piece touched by the stored move plan is let off water at its NEW place too, so a second drag into known water, or a viaduct over 30 km drawn from a moved end, is accepted, and Construct no longer catches it. Check the new place with the old move plan out of the way: in set_edge_pis_plan and move_nodes_plan, both drag previews, and the planned-view drawing trial in draw.rs, the way change_blueprint does it in links.rs. No further exception in new_faults. First write both failing tests (the second drag of a planned branch on a pending move into known water; the long viaduct from a moved end), see them fail, then repair. Make sure that a fault only at the piece's OLD place still doesn't refuse a drag: a test for that too if none exists. The note on blueprints that are already wet stays as it is, and correct the plan's sentence on crossovers laid during Construct. You may touch draw.rs and net/move_plan.rs for this; say in the report if more was needed. Then check, the filtered tests (bridge, move_plan, edit_table), held-saves, edit-work typical and big, gates. The report says what a player can now build that was refused before, and at what price; whether a changelog item is due (tools/changelog.py add) and its words. No test --full, the landing runs it.

**Call made mid-build, 01-02 02:33 (orchestrator, to nowater):** Second Opus review: artifacts/trainworld/review/nowater-T-8773-final-20270102023124587041-opus.md, read it whole. The hole at the new place is closed, but the drags compare with the wrong picture: fix finding 1 at its cause, as it says. The verdict of a drag is asked in the planned view with the move plan taken out (as change_blueprint and your draw.rs code do), so what was already wrong at a waiting place is excused and only what this drag makes worse refuses it; the price of the preview stays on the laid network with master's ops, so move_plan_trial_op goes and no Op::MovePlan enters the priced trial (that is finding 2 too). If a stored plan can't be put in the planned view without changing a shown price or a snap, stop and write me why. Tests first, seen to fail on the code as it is: late water on one waiting branch while a track far away is dragged (accepted); two wet waiting branches, one dragged out (accepted); a second drag of a planned piece into known water, by curve and by node, preview and edit (refused, all four); only the old place wet (accepted); another fault kind at a waiting place, such as a crossing, while something else is dragged (accepted, as on master). Then count a second drag's hover on the big save with a plan stored, master against yours, in G instructions: within 3%. Then check, the filtered tests, held-saves, edit-work typical and big, gates. No test --full. It lands only after Anita's yes on R120's words, so no hurry.

Written 2027-01-01 from reading master. **Nothing here was run.** Rule and pictures: `T-8735-design.md`. Paths are under `trainworld/`; Rust ones under `sim/src/track/`.

## Say first
- **Corrects `T-8735-design.md`.** It said one condition in `same_fault` is enough. It isn't: a built piece or station that was dragged waits as a pending move, and the
  laid track keeps its old shape until Construct. Water learned meanwhile is a new fault there, with none before it to compare to. Construct would still refuse.
- **Goals.** Landing 1 removes a refusal. Landing 2 adds an answer to Construct, "Johor Bahru isn't downloaded", only offline and only when nothing else is left to build.
  GOALS Track 4 and 9 list when "a track you draw" and "a station you place" are refused. Drawing and placing gain no refusal, so both lists stay true. Anita asked for this one:
  "just not construct anything that has part in a undownloaded zone. and construct the rest".
- **Landing 1 is for everybody**, website included. The rest does nothing until the app sends a list.

## Simplest model
1. **Water is asked when a shape is drawn or changed, never when it is constructed.** Construct says that it is Construct; the check then drops the three water faults.
2. **"Downloaded" is one list of zone ids, held by the clock worker.** No list = everything is there. The app sends it only while offline, and sends none when online.
3. **A place is there if its nearest zone within 40 km is on the list** (`cityWithin`, which uses the coarse outlines already in the worker and fetches nothing).
4. **The track model never learns about zones.** Just before a quote or Construct the worker hands it the ids to leave out, and Construct's op builder skips them.

Why nothing simpler works:
- *Only `same_fault`*: misses pending moves, above.
- *Tell Construct from the edit itself*: a drag is checked with the same ops Construct uses (`move_plan_ops`, `trial_check`), so drags over water would pass too. The caller has to say.
- *Use the Disable switch*: Construct on a line, station or piece ignores it, it is saved, and it is the player's.
- *Leave out where a map file is missing*: with only Singapore's map pieces, v0.6 built 11 km into Johor Bahru.
- *Inside an outline only*: zones cover about 24% of Canada's land, so Toronto to Montreal could never be finished. The 40 km reach is the game's own rule for naming a place.

Track rule rows: **0 added, 0 removed, 2 reworded** (98 stay).
- R120 (landing 1, 21 words): "Drawing or changing ground level track, other than street tram track, is refused over more than 100 m of unbroken water."
- R81 (landing 2a, 28 words): "Construct builds the picked line, station or piece; Construct all, what is switched on and joined to no switched-off move. Offline, neither builds in places that aren't downloaded."

## Landing 1: Construct never asks about water (45 min, Gemini Neon)
- `world.rs` `TrackWorld`: new `constructing: bool` beside `drawn_xos`, false except while Construct's own edit or quote runs.
- `world/reroute.rs` `new_faults`: while it is set, drop `GroundOverWater`, `WaterTooLong` and `StationGroundOverWater`. This is the only reader.
- `wasm/links.rs` `construct_with`: set it where `drawn_xos` is set, clear it where that is cleared. That covers every Construct button and its quote. `construct_batch` runs before it,
  so a crossover the game lays by itself is still checked for water, as a drawn one is.
- `wasm/move_plan.rs` `construct_move_group`, `move_plan_cost`, `move_plan_group_cost`, `move_plan_groups`: commit or price under the same flag, through one small helper, since they skip `construct_with`.
- Not under the flag: drawing, drags (`set_edge_pis_plan`, `move_nodes_plan` and previews), adding tracks, rebuilding as another kind, lengthening a platform.

**Website players:** a blueprint that was fine when drawn, but is now over water because the water map got better or had failed to load, can be constructed at the price over water. Today it is refused.
Track drawn, dragged or rebuilt over known water is refused as now. Built that way, it lies flat on the water. No changelog line: almost nobody can have met it.

**Tests that expect the opposite: one.** `wasm/edit_table_tests.rs` around the loop `for fault in ["GroundOverWater", "PlatformCrossing"]`: its unbuilt half adds water under a blueprint and asserts that
`construct_all` refuses. For `GroundOverWater` it must now succeed, and the charge must equal the quote taken just before. `PlatformCrossing` keeps refusing. These should pass unchanged:
`t8272_long_wet_branch_refused_before_construct`, the street tram rebuild in `bridge_tests.rs` (quote still says `GroundOverWater`), `checks/t671-station-snap-check.mjs`.

Tests to show (extend named tests, add no unnamed one; R120 already names five):
- In `t8272_long_wet_branch_refused_before_construct`, by a helper it calls: water set after drawing under (a) a station, (b) a viaduct longer than 30 km. Both construct.
- Same helper: a built piece dragged on dry land, water set under the new place, then `construct_all` and, on a fresh copy, `construct_move_group`. Both construct, each at its quoted price.
  The same drag with the water already there is refused.
- Fixtures: `water`, `ends`, `wet_branch`, `problems` in `bridge_tests.rs`. If (b) or the drag doesn't reproduce master's refusal in 2 runs, stop and report the shape you need.

Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bridge_tests`, the same with `edit_table` and `move_plan_tests`, `node trainworld/checks/track-rules.mjs`. Master passes all of these
except the changed assertions; confirm that in the first run.

## Landing 2a: the track model can leave pieces out (70 min, Gemini Neon)
- `net.rs` `Network`: new `left_out` (pieces, stations, move groups, bus and ferry lines), empty by default, never saved. `wasm/world_data.rs`: new `set_left_out`, and new `blueprint_places`, which lists every
  unbuilt piece, station, pending move and bus or ferry line with points at most 100 m apart (a station: both platform ends and the middle; a move: its planned shape). Switched-off ones too.
- `wasm/links.rs` `construct_ops_with_plan`: with `left_out` not empty, drop the named pieces, stations and lines; drop a station when all track under it is unbuilt and left out; hold back a named move group with
  what `blueprint_joined` says is joined to it, as for a switched-off one, and here also when `all` is false. The first thing dropped gives a place, kept for the answer (`left_out_at`).
- `wasm/move_plan.rs` `move_plan_construct_ops`: skip named groups. `wasm/links.rs` `crossovers_brought`: a line whose needed crossover is left out waits, as with a switched-off move.
- `compile.rs`: new `edge_waits` and `station_waits` (switched off or left out), read by `blueprint_edges`, `blueprint_stations` and `net/costs.rs` in place of `edge_off`/`station_off`, so the price rows agree.
- A line with something left out needs no code: it stays planned, as a partly built line does.

Tests to show: extend `blueprint_switched_off_is_skipped_saved_and_undone` and `t4864_off_group_and_off_blueprint_station_not_constructed` (R78 and R81 name them) with ids set by hand:
Construct all, a line, a piece and a move group each skip what is named; the charge equals the quote; what is left is unchanged and builds once the ids are cleared; empty ids give master's ops and price;
a station at the last joint of built track is built; too little money for the rest builds nothing.
Done: `agent_cargo.py test blueprint_tests`, `move_plan_tests`, `node trainworld/checks/track-rules.mjs`.

## Landing 2b: the list of zones (50 min, Sonnet or Neon)
- New `app/src/workers/leftOut.ts`: holds the list, turns `blueprint_places` into ids with `cityWithin`, calls `set_left_out`. With no list it returns at once and calls nothing.
- New message `downloaded` (`zones: string[] | null`) in `protocolEdits.ts`, handled in `clock.worker.ts` **in the queue**, so the list can't change halfway through an edit. `clockClient.ts`: `setDownloaded`, the one call the app will use.
- Run it before `groundForBlueprint` on the four Construct edits, and before `blueprintQuote`, `constructCost` and the line and move quotes in `clockQueries.ts`.
- The answer to a Construct carries `leftOut` (lon, lat) when something was dropped. A new list asks for the quotes again, by the `blueprintGround` message.
- Construct then waits only for ground under what it builds, since the ground lists come from the same op builder. No change there.

Tests to show: new `app/src/workers/leftOut.test.ts` (rule: the docs heading below) with two made-up neighbouring zones and a list set by hand: piece in, out, half out, in the gap nearer to each, over 40 km from both; no list makes no call.
Done: `node trainworld/checks/ts-test.mjs leftOut`, and the worker's usual typecheck.

## Landing 3: no waiting for water that isn't there (45 min, Sonnet)
- `clockGround.ts` `fetchWater`, `ensureMasks`: a zone off the list is asked for once, with no second try. If it isn't there it counts as in, with no water of its own, so no preview asks again and it can't hold up Construct
  in a downloaded place whose neighbour's box reaches over. If it is there (zones within 4.5 km come whole), it is used. A new list forgets these answers. `ensureStreets`, `fetchStreets`: same.
- `busDraw.ts`: where the roads are missing it says `busDraw.notLoaded`, not "Too far from a road".
- Test: extend `app/src/workers/groundState.test.ts`: two previews near an absent zone make one request and no one second wait; with no list, a failed fetch is tried again as on master.
  Done: `node trainworld/checks/ts-test.mjs groundState`, typecheck.

## Landing 4: shade and messages (80 min, Sonnet; texts to Anita first)
- New `app/src/game/downloaded.ts`: the page's copy of the list as a signal, sent on through `setDownloaded`. `shadeLayer.ts` `BIT`: a third shade, clear over the listed zones' coarse outlines; set in `realmOverlay.ts`. No list: none.
- `trackHover.ts`: beside `hiddenRealmTip`, the hover "Johor Bahru isn't downloaded."
- `lineActions.ts` `sayConstructed`: with `leftOut`, adds the second sentence. `world.ts`: with nothing built and `leftOut`, says "Johor Bahru isn't downloaded." in place of silence. `Blueprint.tsx`: with a list, the button stays pressable.
- Map tiles that aren't there show the coarser map: a check in the app's window, in the landing that makes the window. Not here.
- Test: a hidden browser check that sets the list to Singapore by hand, draws to Johor Bahru, constructs, and reads the message and price; then clears the list and constructs the rest. Screenshot for Anita.

## What the player will see
Offline, places that aren't downloaded are darker. You can draw there. Construct builds everything up to the last joint before such a place, charges for that alone, and says
"Constructed for $303M. Johor Bahru isn't downloaded, so the blueprint there stays." Once it is downloaded, or you are online, Construct builds the rest. A line that isn't whole yet has no trains.
Land between zones is dark too, but track there is built when the nearest zone is downloaded. On the website nothing changes except landing 1.

## Not asked for
None.

## Needed from other tasks
- The downloads (landing 5 of `T-3853-plan.md`) must bring ground blocks and road tiles up to 40 km around each zone. Otherwise Construct there stops with "The terrain here did not load."
- Track more than 40 km from every zone (deep desert, mid-ocean) waits until the player is online.

## Readers (grep on master)
| Thing | Readers | Owner |
|---|---|---|
| `new_faults` | `world/history.rs:569` (rechecked sketches), `:1437` (`apply_checked_once`) | `world/reroute.rs:853` |
| `drawn_xos` (the pattern) | set `wasm/links.rs:142`, `wasm/draw.rs:793`; read `world/history.rs:1412` | `world.rs:545` |
| `construct_with` | `wasm/links.rs:116`, `wasm/money.rs:573` | `wasm/links.rs` |
| `move_plan_construct_ops`, `move_group_ops` | `wasm/move_plan.rs:580,586,596,606,623`, `wasm/world_data.rs:162` | `wasm/move_plan.rs:442` |
| `construct_ops*` | `wasm/links.rs:111,206,235,340,345,465,708`, `money.rs:295,306,465,482`, `lines.rs:589`, `ferry.rs:91`, `mend.rs:150`, `move_plan.rs:63`, `world_data.rs:150,154,158` | `wasm/links.rs:348` |
| `edge_off`, `station_off` changed in 2a | `compile.rs:517,523`, `net/costs.rs:229,233,240,247,281,291,301,310,317` | `compile.rs` (new) |
| same, left alone (the switch itself: save, split, spread, display) | `net/store.rs`, `net/append.rs`, `net/edit.rs`, `net/spread.rs`, `net/spread/held.rs`, `net/stations.rs`, `net/paths.rs`, `bus.rs`, `save/encode.rs`, `wasm/kept.rs`, `wasm/links.rs:456-472` | as now |
| `masksIn` | `clock.worker.ts:169`, `clockGround.ts:146,153,559,566,729,742,799,816,832,894`, `clockPanic.ts:239` | `clockGround.ts` |

`mend.rs:150` runs at load, before any list, and `lines.rs:589` only reads a length. A new `Network` field must also be named where `net/append.rs` and `net/service.rs` list every field.

## Edit time and derived state
- Landing 1: one yes or no per refused edit. Nothing per preview.
- Landing 2: nothing without a list. With one, a pass over the **blueprint** per quote and per Construct, which already trial the whole blueprint. Nothing per drag or drawing preview, no built track read, no whole-save work.
- Derived state: none kept. `left_out` is replaced whole before each use and never saved.

## Deletes
- R120's and R81's old wording; the `GroundOverWater` half of the refusal asserted in `edit_table_tests.rs`.
- No system is replaced, so nothing else goes.

## Production files
- `trainworld/sim/src/track/world.rs#TrackWorld`
- `trainworld/sim/src/track/world/load.rs#TrackWorld`
- `trainworld/sim/src/track/world/reroute.rs#new_faults`
- `trainworld/sim/src/track/wasm/links.rs#construct_with`
- `trainworld/sim/src/track/wasm/move_plan.rs#construct_move_group#move_plan_cost#move_plan_group_cost#move_plan_groups`
- `trainworld/sim/src/track/wasm/bridge_tests.rs#t8272_long_wet_branch_refused_before_construct`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#*`
- `trainworld/docs/track-rules.md` (R120)
- `trainworld/docs/track-and-service.md` ("Water, bridges and ramps")

## Later landings' files
- **2a**: `sim/src/track/net.rs#Network`, `net/store.rs`, `net/append.rs`, `net/service.rs` (the field lists), `compile.rs#blueprint_edges#blueprint_stations#edge_waits#station_waits` (last two new), `net/costs.rs#blueprint_cost_items#blueprint_piece_costs`,
  `wasm/links.rs#construct_ops_with_plan#crossovers_brought`, `wasm/move_plan.rs#move_plan_construct_ops`, `wasm/world_data.rs#blueprint_places#set_left_out` (new), `wasm/tests/blueprint_tests.rs`, `wasm/move_plan_tests.rs`, `docs/track-rules.md` (R81), `docs/track-and-service.md` ("Disabled blueprint", then new "Not downloaded")
- **2b**: `app/src/workers/leftOut.ts` and `leftOut.test.ts` (new), `protocolEdits.ts`, `protocolState.ts`, `clock.worker.ts`, `clockClient.ts`, `clockQueries.ts`, `docs/code-map.md`
- **3**: `app/src/workers/clockGround.ts#fetchWater#ensureMasks#ensureStreets#fetchStreets`, `app/src/workers/groundState.test.ts`, `app/src/map/busDraw.ts`
- **4**: `app/src/game/downloaded.ts` (new), `lineActions.ts`, `world.ts`, `app/src/map/shadeLayer.ts`, `realmOverlay.ts`, `trackHover.ts`, `app/src/ui/Blueprint.tsx`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, `docs/ui-map.md`, one new check in `checks/`

## Order and time
1 can go now. 2a, then 2b; 3 and 4 after 2b, in either order. About 290 min of worker time. Basis, launch to landing in `landings.jsonl`: fixes under 60 added lines have a median of 45 min, features of 60 to 199 lines 78 min.

VERDICT: simplest

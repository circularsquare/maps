# T-8183 plan, landing 2: lines and stations waiting on moved track are drawn where Construct will put them

**Call made mid-build, 12-30 00:10 (orchestrator, to t8183b):** The plan is settled: notes/T-8183-plan-L2.md has 'After the check (this wins over the steps)' at its top (b8a1d2fb2 on master; read it there, trainworld/notes in the main tree). You were right that lines_over walks every return route; the track lead counted it: 9,319 entries on the big save, about 0.3 ms, once per edit and only while a move waits, so lines_over stays and you use it. Build landing 2 now. No cores within ten minutes: Code written, with the commands under Left.

**Call made mid-build, 12-30 00:19 (orchestrator, to t8183b):** Two files you change are also changed by others who land first: app/src/workers/clockMain.ts by t8250 (bus stop names, protocolEdits) and move_plan_groups in sim/src/track/wasm/move_plan.rs by t8362 (faster pricing: a count of standing trial edits). Yours lands after both and is rebased then. So keep your changes in those two places to what the plan needs, no reordering or renames there, and name them in your report. Look at .tw-trees/t8362's move_plan_groups once: if your change assumes the function works out every group anew each time, say so.

**Call made mid-build, 12-30 00:42 (orchestrator, to t8183b):** Review: trainworld/notes/T-8183-review-L2.md on master, FIX 2, both one cause: 'which pieces does the move touch' is answered from plan.edges only, and a piece that a moved or unbuilt station's platforms push aside is left out, in the rows and in dry_click. Mend it once: the held refresh already knows the pieces it pushed, so have in_move_layout (or what it calls) return the full set, the plan's and the pushed ones, and let both the rows (rails, lines_over) and dry_click ask that one set; no second list kept in step. If the refresh doesn't know them cheaply, stop and say so. With nothing moved the cost stays zero. Tests, in the existing Rust test's scene: a waiting line that runs only over such a pushed piece is drawn and hovered at the place Construct gives it; and one case each for planning a new line after the move, and undoing the move. Then agent_cargo.py check and your filtered tests. No cores within ten minutes: Code written, with the commands under Left. The game run (second drag, a save with a move plan, pan and zoom) is the look agent's.

By the track lead, 12-29, on master c7e4d5d49. Checked (`T-8183-check3.md`, pass with fixes, worked in). [R] = read, [I] = inferred, nothing run. Sim paths under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`. Rows: 0 added, 0 removed, 0 changed (R37 and E-rows already say it). Goals Lines 2 and Track 8 stay true. No new refusal.

## After the check (this wins over the steps)
**Settled by the track lead, 12-30: the plan is final. `lines_over` stays as it is, and point 1 uses it.**
- The builder was right to stop: "no scan of all lines" was wrong. `lines_over` finds forward ways by piece, but `back_over` looks through every line's return.
- It is small. Counted: 2,711 return entries on the typical save, 9,319 on the big one (336 lines). The same walk in node took 0.06 and 0.3 ms. It comes once per edit, and only while a move waits, which none of 37 players' saves had.
- The return isn't put into the per-piece index. The index is built anew from all lines whenever a way changes, so keeping returns there costs about what one walk costs. And returns are also written outside `set_line`
  (`derive.rs`, `perdir.rs`, `migrate_runs.rs`, `world/load.rs`): each would have to mark the index, and one forgotten leaves out a line without a word. Not worth it for 0.3 ms.
- Stop only for a walk over all lines that does more than this: a line's service, its rows or a search for each line.

## Rule
**What waits for Construct is drawn once, in Construct's layout, moves included; what is built, and a line on built track alone, stays where trains run.** T-8179 did this for waiting pushes. For a pending move (`MovePlan`) only track does it.

## What is wrong now [R]
Drag built track without constructing, with planned track, a planned station and a planned line on it:
- **Track:** right. `move_plan_rows` reads the planned pieces in the planned view (`try_with_planned_view`), and `clockMain.ts#readPlan` keeps the rows of the unbuilt ones in `planned`. Every worker read of a piece's points and rails takes `planned` first.
- **Line:** stays at the old place, off its own track. `lineLists` takes the sim's rows, which know only of pushes (`as_drawn`), not moves.
- **Station not built yet:** drawn twice, at the old place by its own row and at the new one by the overlay (`buildMovePlanDraw#addStation` takes every station of the plan). Its name and dots stay at the old place [I].
- **The preview of a stop click on such a line** (`rows_after`): the old place.

How often: rare. None of the 37 players' saves counted has a planned move waiting at all (`e221.mjs` in the lead's scratch folder; the biggest weren't reached). It shows only between dragging built track and Construct. So this landing takes the way track already goes, and builds no second store in the sim.

## Change
**One reader: `readPlan` holds what the plan says of everything that waits: pieces (as now), lines and stations. Whatever the worker sends the page asks it first.**

1. **Sim, `move_plan_rows`.** In the planned view it already makes:
   - Each planned node and anchor is written by `held_box` in place of `station_row`, so a plan's station and a pushed station have one row (`heldBox` parses both). `station_row` stays as its helper. `held_box` takes the group's root and off from its caller: it writes its own today, and the page finds a move's group by them.
   - After the rails: the rows of each line that isn't constructed and runs over a piece in `drawn` (`net.lines_over`). Rail and tram lines only. Rows by `rows_after`, which builds the line's service on the network as it is then. One packed `line_polylines` buffer, its length before it.
   - A line can also cross track a planned station pushes, near the move or far from it. So lines, rails and boxes are all read in Construct's layout **of the planned view**, made by one helper (new, `wasm/move_plan.rs`) that point 2 uses too:
     1. The planned view without the waiting sides (`try_with_planned_view(false, ..)`, today `true`). With them in, no station counts as waiting any more (`is_held`), and one a piece away from the move would lose its push.
     2. `planned_spreads`, as today: the pushes of built sides on moved track.
     3. A copy of `net.held` kept (`HeldSpreads` gets `Clone`, its `layouts` left empty), then `refresh_held` with the plan's pieces and nodes. A copy, never an empty one: `refresh_held` solves only near the pieces given, and the pushes further off have to stay.
     4. Read through `in_construct_layout`. Then the kept copy goes back, also when the read panics, as `in_layout` does it.
2. **Sim, `rows_after`'s caller `dry_click`.** Where the clicked line isn't constructed and meets the plan (its path after the click has a piece the plan touches), read `rows_after` through point 1's helper. Asked only with a plan (`move_plan.is_empty()` first). Otherwise as now, so no other hover pays for it.
3. **Worker, `readPlan`.** `planned` becomes three maps: pieces, lines, stations. A changed, new or gone line, node or station goes in a stale set, as pieces do with `railStale`: `Op::MovePlan` touches no node or line in the sim, so nothing else says so, on Discard either.
   - `lineLists`: the ids to read are the changed ones and the stale ones. `put(id, planned line ?? stamped rows ?? the sim's)`; the check against a fresh read there compares the sim's own rows. The line places in the bundles follow, since `askPlaces` reads `lineRails`.
   - `nodesAsPlanned` moves here from `clockSnapshot.ts`. It covers planned nodes as now, and stations not built yet: place, `lng`/`lat`, level, heading, `anchorM`, slot offsets, `line` and `lineOffs` (through `platformWayLine`, as `platformLines.ts` makes them), faces and the track beside, from the plan's row. Used once where the state's nodes are read, after `checkRows` (which compares with a fresh read), and once in the patch. It gives the same object while nothing changes, so the page keeps comparing by identity. Built stations keep their row.
   - The stale nodes join the patch's `nodeIds` and the state's touched nodes. So `notePlanned` goes from the page.
4. **Page, `buildMovePlanDraw`.** Skips stations that aren't built, as it skips such track: they are drawn already. So picking, the name and the drag handle come from the ordinary station. A station that is built, with a planned side, stays as it is.

**Stop and report** if a waiting line's rows in the planned view differ from its rows after Construct by over 1 mm and the cause isn't in this change, or if point 1's helper needs more than about 40 lines.

## Why nothing simpler
Hiding the line and the station until Construct loses what the player planned. Shifting the old rows by the move doesn't work, since a move changes the length and curve. Swapping the layout as T-8179 does can't work, because pushes only move track sideways.
Moving `planned` whole into the sim would give one store there, but needs every drawing read overridden (rails, points, speeds, boxes, node rows) and gives the player nothing more.

## What the player will see
Plan a branch, a station on it and a line over it. Then drag the built track the branch leaves from. The line and the station move with the branch at once and lie on it. Construct then moves none of them. Today the line stays behind in the air, and the station shows in both places. Running lines stay on the track trains use, as today. Undo and Discard put all of it back.

## Not asked for
None. Left as it is: a waiting line's length and trip time in its panel are today's until Construct.

## Tests
- Rust, `t7546_a_branch_follows_its_moved_track` (extended, no new name): a line over the branch, a planned station on it, and a planned island on a built station further along the same line. After the drag: the plan's line rows and station boxes. After Construct all: `line_polylines_of` and `planned_platform_box` give the same points within 1 mm. The running line's rows are byte for byte those from before the drag. After Discard no row is left.
- The same scene with that island one piece from the move, and one further off: both keep their push in the line's rows. The hover of a stop click on the planned line gives the rows the click then gives.
- Rust, `t7230_held_rails_rows_are_constructs_rails`: reading a plan's rows leaves `held_rails_rows` and the save as they were.
- App, `map/clickMap.test.ts`: a station not built yet comes once, at the planned place, straight after the edit's own word and after Discard; a built one keeps its row and gets the overlay.
- Game, one run, the scene above by real clicks: one picture before Construct and one after. If the scene isn't there in 2 tries, stop and say which step fails.

## Edit time and derived state
With no pending move: nothing changes (`has_move_plan`). With one: per edit, one service build for each waiting line on the moved track, inside the view that is made today anyway. `lines_over` walks all returns once, 0.3 ms on the big save ("After the check"). A hover pays for a planned view only on a waiting line on moved track.
Derived state: the lines and stations in `planned`, made again with the plan's rows at every edit, from one read. Budget row "Edit speed": `edit-work.mjs` typical, then big.

## Readers
| What | Read by | Owner after |
|---|---|---|
| `move_plan_rows` | `clockMain.ts#readPlan`; parsed by `movePlan.ts#parseMovePlan` (`clockMain.ts`, `clockSnapshot.ts#toWorld`); `wasm/move_plan_tests.rs` | `move_plan_rows` |
| `readPlan` | `clockMain.ts` (state), `clockPatch.ts` (patch) | itself |
| `planned` | `readPlan`, `drawnRailsNow`, `worldEdge`, `railLists` (`putRails`) | itself; `lineLists` and `nodesAsPlanned` join |
| `rows_after` | `wasm/click_path.rs#dry_click` | itself; `move_plan_rows` joins |
| `nodesAsPlanned` | `clockSnapshot.ts#toWorld` | the worker |
| `notePlanned` | `buildWorld` (`map/clickMap.ts`), `clockSnapshot.ts#nextWorld` | gone |
| `lineRails` | `lineLists`, `takePlaces`, `takeTrafficWidths`, `keptLineRails` (`clockInvariants.ts`), the network build | `lineLists` |
| the plan's stations | `movePlan.ts` (`isNodeInMovePlan`, `movePlanRootForEdge`, `movePlanRootForNodes`, `plannedNodePack`, `plannedNodeLocal`, `buildMovePlanDraw`), `clickMap.ts#layPlan`, `blueprintBox.ts`, `nodeDrag.ts` | `parseMovePlan` |
| `movePlanStIds` | `blueprintBox.ts`, `dragHandles.ts`, `pick.ts`, `renderer.ts` | built stations only now; each falls back to the ordinary box (the check read all three) |

`clockInvariants.ts#checkDrawn` compares the kept line rows with a fresh read from the sim: it takes the planned rows for a planned line, or skips it. `line_run_rows` and `run_samples` stay today's: trains use them.

## Deletes
`nodesAsPlanned` and `notePlanned` on the page. The planned view with waiting sides in `move_plan_rows`. The plan's own station row format (`station_row` written straight into the plan's rows). `buildMovePlanDraw`'s boxes for stations not built yet.

## Production files
- trainworld/sim/src/track/wasm/move_plan.rs#move_plan_rows#held_box#station_row
- trainworld/sim/src/track/net/spread/held.rs
- trainworld/sim/src/track/wasm/polylines.rs#rows_after
- trainworld/sim/src/track/wasm/click_path.rs#dry_click
- trainworld/sim/src/track/wasm/move_plan_tests.rs#t7546_a_branch_follows_its_moved_track#t7230_held_rails_rows_are_constructs_rails
- trainworld/app/src/map/movePlan.ts#parseMovePlan#buildMovePlanDraw
- trainworld/app/src/map/clickMap.ts#buildWorld
- trainworld/app/src/map/clickMap.test.ts
- trainworld/app/src/workers/clockMain.ts#readPlan#lineLists
- trainworld/app/src/workers/platformLines.ts
- trainworld/app/src/workers/clockPatch.ts
- trainworld/app/src/workers/clockSnapshot.ts#nodesAsPlanned#notePlanned#toWorld#nextWorld
- trainworld/app/src/workers/clockInvariants.ts#checkDrawn
- trainworld/app/src/workers/railPolylines.ts#stationRow#heldBox
- trainworld/app/src/game/types.ts

## Docs, changelog and checks

Docs: trainworld/docs/ui-map.md "Picking" (its first sentence names lines and stations too) and trainworld/docs/track-and-service.md, the paragraph "A branch planned off constructed track has two places". Changelog: one item, area track, `--fix`: "Lines and stations planned on track you moved now show where they will be built."

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test move_plan`, then `test --full`; `agent_cargo.py wasm`; typecheck. About 90 minutes, Astra, with an Opus review. If it outgrows that, the safe boundary is after the lines (points 1 to 3 without stations).

VERDICT: simplest

# T-8183 plan, landing 2: lines and stations waiting on moved track are drawn where Construct will put them

**Call made mid-build, 12-30 00:10 (orchestrator, to t8183b):** The plan is settled: notes/T-8183-plan-L2.md has 'After the check (this wins over the steps)' at its top (b8a1d2fb2 on master; read it there, trainworld/notes in the main tree). You were right that lines_over walks every return route; the track lead counted it: 9,319 entries on the big save, about 0.3 ms, once per edit and only while a move waits, so lines_over stays and you use it. Build landing 2 now. No cores within ten minutes: Code written, with the commands under Left.

**Call made mid-build, 12-30 00:19 (orchestrator, to t8183b):** Two files you change are also changed by others who land first: app/src/workers/clockMain.ts by t8250 (bus stop names, protocolEdits) and move_plan_groups in sim/src/track/wasm/move_plan.rs by t8362 (faster pricing: a count of standing trial edits). Yours lands after both and is rebased then. So keep your changes in those two places to what the plan needs, no reordering or renames there, and name them in your report. Look at .tw-trees/t8362's move_plan_groups once: if your change assumes the function works out every group anew each time, say so.

**Call made mid-build, 12-30 00:42 (orchestrator, to t8183b):** Review: trainworld/notes/T-8183-review-L2.md on master, FIX 2, both one cause: 'which pieces does the move touch' is answered from plan.edges only, and a piece that a moved or unbuilt station's platforms push aside is left out, in the rows and in dry_click. Mend it once: the held refresh already knows the pieces it pushed, so have in_move_layout (or what it calls) return the full set, the plan's and the pushed ones, and let both the rows (rails, lines_over) and dry_click ask that one set; no second list kept in step. If the refresh doesn't know them cheaply, stop and say so. With nothing moved the cost stays zero. Tests, in the existing Rust test's scene: a waiting line that runs only over such a pushed piece is drawn and hovered at the place Construct gives it; and one case each for planning a new line after the move, and undoing the move. Then agent_cargo.py check and your filtered tests. No cores within ten minutes: Code written, with the commands under Left. The game run (second drag, a save with a move plan, pan and zoom) is the look agent's.

**Call made mid-build, 12-30 01:26 (orchestrator, to t8183b):** Build the section '## Design round, 12-30' at the end of trainworld/notes/T-8183-plan-L2.md in the main folder (C:/Users/anita/projects/maps/trainworld/notes/), with '## After the check of the design round', which wins: steps 1 to 5, step 6 is out. What you built stays; in_move_layout now hands on the final pieces and the stations derived from them, in one place, so that rows, lines, stations and the hover read the same. Tests as the section lists them, in the scenes that exist. Then agent_cargo.py check, your filtered Rust tests, gates, clickMap.test.ts. No cores within ten minutes: Code written, with the commands under Left. The full run and the game run come at the landing.

**Call made mid-build, 12-30 01:45 (orchestrator, to t8183b):** Opus's third review: trainworld/notes/T-8183-review-L2c.md in the main folder: the model is right, FIX 2, both are kinds the one set or its reader leaves out; mend them where it says. (1) A planned track beside a built one: on built pieces readPlan (clockMain.ts:405) takes the plan's rail for the planned slots, and the overlay (movePlan.ts:212, 238) leaves those slots out whatever the source, so it is drawn once, at the new place, on the dragged piece and on a pushed neighbour. (2) A built station slid along its track: in_move_layout adds the piece of each plan.anchors entry (place_on_piece) to the set, so that rows, lines and hover follow. Tests: a slide alone with a waiting line ending there, equal to Construct; a planned slot on a built piece under a move in clickMap.test.ts; a platform that gains a neighbour. Fold 'Landing 2 review' and 'Design round' in notes/T-8183.md into one. Then agent_cargo.py check, test move_plan, gates, clickMap.test.ts. Your test run of move_plan is queued by me for the code as it was (log artifacts/trainworld/scratch/orchestrator/t8183b-test.log in the main folder): read it if it is done. No cores within ten minutes: Code written, with the commands under Left.

**Call made mid-build, 12-30 01:58 (orchestrator, to t8183b):** Your failing test is diagnosed by reading: trainworld/notes/T-8183-diagnosis-L2.md in the main folder (Opus). The premise is right, the assertion stays. Two causes are left, and its 'Print before line 348' settles them in one run: print joined, built, hover; line_path(line).len() and line_broken[line] today; and from in_move_layout n.line_broken[line], m.pieces.contains(&beside), n.lines_over(&m.pieces). Then its table says the mend: path empty or broken today: print it at line 342 too; empty there, the scene's setup is wrong, mend the scene; lost at the toggle, that is a fault in add_stop_in a player meets: stop and report it, don't hide it in the scene. Fine today and broken only in the planned view, or the path fine and beside absent: code, mended where the note says (held.rs:432-440 or the sketch), not by adding neighbours in in_move_layout. Either way the two sharper asserts it names (lines 254, 342, 344). Take the prints out again. Then agent_cargo.py test move_plan, check, gates. If the first mend doesn't hold, stop and report the printed numbers. Wait for cores up to 40 minutes this time, the run is the whole point.

**Call made mid-build, 12-30 02:04 (orchestrator, answering t8183b's question 1):** Yes: with no push today there is nothing to give back, so empty rows are right in that scene and only the scene is wrong. Join after Isle is placed, or put Other on the far side of main, whichever gives a real push; first assert the premise in the scene (beside's offsets before and after the move differ), for every variant, so it can't go empty again unseen. All other asserts stay. One line in the note: whether joining before or after changes the push on master too; if the join order alone changes where built track lies, report that as a finding, don't mend it here. No change to the held solver. Question: "T-8183 diagnosis output contradicts hand sums. Plain false,false beside offsets at Mid are [5,1] before and [2,-2] after, pieces [0,1], passes. Joined true,false path len 2 unbroken before and after and in plan, hover 8 rows, BUT beside offsets [2,-2] both before and after, pieces [0], lines [0,0]. No evidence of a dropped push in the diff. May I adjust joined setup to put Other on the opposite side of main or join after placing Isle to retain a real push, keeping all asserts? I recommend trying the latter if the join order affects the solve, otherwise diagnose the held solver before any produ"

**Call made mid-build, 12-30 02:26 (orchestrator, to t8183b):** Last review: trainworld/notes/T-8183-review-L2d.md in the main folder, FIX 1. (1) move_plan.rs:57 puts the piece under each slid station into drawn, and move_plan_rows packs that set as rails too, so the whole piece of built track gets blueprint paint. Mend as it says: two sets in HeldMoved, pieces whose rails change (packed as rails), and those plus the slid stations' pieces (for lines_over and the hover). Assert in waiting_line_to_sliding_station that the rails part is empty; the same for a planned branch's joint dragged along unmoved track if a test of it is there. (2) notes/T-8183.md: the diary parts Before rerun 1 and 2 go, one line on the scene stays; correct the reason there and in the comment at move_plan_tests.rs:305: a row ends at a gap over 8.5 m (corridor.rs), and Other lay 28 m away, so 'the outermost faced tracks, Other included' isn't it. (3) Find by reading why joining at +40 m stopped the push of the island (is it a shared bundle through the joined station?); one print run at most. Say in the report whether a player could get an island that doesn't push the track beside a joined station, with the function that decides it. Don't mend it. Then check, the five move_plan tests, WASM, typecheck, clickMap test, gates. Leave the built WASM in the tree for the look agent.

**Call made mid-build, 12-30 03:43 (orchestrator, to t8183b):** The look in the game found two faults of your change, and the joint full run one failing test. Pictures in the main folder, C:/Users/anita/projects/maps/artifacts/trainworld/scratch/looks101/: s7-clicked-close.png, s7-clicked.png, s7-edit.png, s7-hover.png. What passed: hover at the new place, line, station and platforms there, no jump at Construct, undo and redo, terminus slide, branch joint. (1) Edit stops of a line whose planned station stands on moved track: after a click on a built stop, the stop circles with the reverse arrow of that station, and the other line's bullet under them, stay on the old track, and the new platforms have none. Every mark of a stop asks one function for its place, the one the platforms and the line already use: find which mark still asks the laid place, and any others that do (stopMarkers, station bullets, hit test), so a click hits what is drawn. (2) The planned line on moved track is drawn under the blueprint: a thin rim at zoom 15.6, nothing at 17. On blueprint that didn't move it is on top, as on master: the same order here. (3) t7546_a_branch_follows_its_moved_track fails in the full run of your tree together with claude/t-8169-m1 and t8411 (GitHub run 52712486402); run it alone in your tree first, and say whose it is before changing an expected result. A waypoint's dot that stays on the old track is T-8366's, leave it. Report 'Code written' with pictures at both zooms.

**Call made mid-build, 12-30 03:58 (orchestrator, to t8183b):** About t7546, found by the landing agent: not your fault. T-8396 on master took the list of pieces out of click_path's answer (now [tier, a, unjoined, rows...]), your tree is older. Leave the test as it is in your tree; the landing agent changes the two lines when it rebases. Only points 1 and 2 are left for you.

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

## Design round, 12-30
**Judgement.** What is built is right but for one thing: `in_move_layout` hands on pieces only, so each reader finds its own stations. No comparison of whole layouts is needed. `refresh_held` compares the pushes already, and a thing listed without need costs a row, never a wrong picture, because every row is read in Construct's layout. This wins over the steps above where they differ.

**The rule.** A move changes one set of pieces: the plan's own, those of `planned_spreads`, and those of `HeldMoved`. Everything else follows from that set in one place, never from ids collected along the way. Rails are the pieces' own, lines are `lines_over(pieces)`, stations are all that stand on, beside or push one of them. What the sim draws in Construct's layout today (the callers of `as_drawn` and `in_construct_layout`) is rails, lines, stations not built yet, and new sides of a built station. The last is a fourth kind the reviews didn't name: `plannedFrame` still comes from the layout without the move.

**Steps**
1. `net/spread/held.rs`: add `stations_about(&self, pieces) -> BTreeSet<u32>`: `about(pieces).stations`, each with all its stop nodes (`station_of` → `station_nodes`; that expansion is the last lines of `solve_held`, share it). `with_refreshed_held` calls it on the whole sorted piece set, inside `in_construct_layout`, and gives `read` a `&HeldMoved { pieces, nodes }` in place of the slice. Don't pass on `moved.nodes`: it is empty where only `planned_spreads` moved something.
2. `wasm/move_plan.rs#in_move_layout`: before it enters the view, take `stations_about` of `move_plan.edges` where they lie today and add it to `nodes`. A platform whose neighbour track moves away gets its full width back (`station_beside`), and afterwards nothing near it tells.
3. `move_plan_rows`: after the line rows, to the end of the buffer, one `held_box(net, n, net.spread_node(n), false)` for each of `nodes` that is alive, a station, and not in `node_group` or `anchor_group`. Built ones too, no filter. The header and the first two lists stay as they are: the page takes those for the move's own stations (Construct and Discard buttons, drag).
4. `map/movePlan.ts#parseMovePlan`: read them into `MovePlanView.stations` (`game/types.ts`) until the buffer ends. Only two readers: `clockMain.ts#readPlan` adds them to `plannedNodes`, and `buildMovePlanDraw` draws `plan?.stations.get(box.id) ?? box` for each held box.
5. `workers/heldRails.ts#nodeAsPlanned`: a built station with a `plannedFrame` gets `plannedFrame: { ...heldFrame(box), at: { x, y, lng, lat, heading } }` and keeps the rest of its row; without one it stays the same object. `map/networkStations.ts` (the T-5066 loop) takes position, heading and latitude from `plannedFrame.at ?? n`. A station at a track end (no `anchor`) keeps the shape of its laid ways, at the new position. Type: `workers/protocolState.ts#plannedFrame`.
6. The hover: `TrackApi.move_pieces: Option<Vec<u32>>`, set by `move_plan_rows` from the same `pieces`. In `click_path.rs#dry_click`, for a waiting line with a plan, copy `net.edge_alive` before `self.dry`. Then `ask = move_pieces is None, or any of edges is in it, or any of edges was not alive before the click` (a crossover the click lays cuts a piece, and freed ids are used again). `ask` → `in_move_layout(|net, _| read(net))`; else `as_drawn` as today. The test inside the closure goes.

**When worked out, what drops it.** Once per edit, by the read the page makes anyway (`readPlan`, once per `cs.changes`). Dropped in two places, next to the two calls that renew the held layout: `refresh_held` in `edits.rs#done_with` (every edit, move edits, undo, redo) and `refresh_all_held` in `saves.rs` (load). A refused edit or a dry click changes nothing and drops nothing. Missing means ask, so a forgotten refill is slow, never wrong. Not saved.

**Cost** (counted from the code, not timed)
| | per edit while a move waits | hover, line not touched | hover, line touched |
|---|---|---|---|
| one moved station | as now, plus `about` twice over a few pieces | one lookup per piece of the line, no sketch | one sketch per new target, as now |
| 100 moved pieces, 2,000 lines | `about` twice over 100 pieces and their neighbours; `lines_over` one walk of all returns, about 55,000 entries or 2 ms (0.3 ms at 9,319) | the same: some hundred lookups | one sketch of the 100 pieces per new target |
With no move waiting: nothing. Copying `edge_alive` is one byte per piece, per new target on a waiting line.

**Tests** (extend, no new names)
- `waiting_line_beside_move`: Mid is not built and stands on the unmoved `beside`. Its box in the rows equals `planned_platform_box(mid)` after Construct and differs from the one before the move. If it doesn't differ, Mid is out of the push's reach: stand it nearer to Isle.
- The same scene with a third track at y = 40 m and a station there joined to Mid (`join_station`, as in t7230): both stop nodes are in the rows, each equal to its box after Construct.
- The same with a built station on `beside` that has a new side (`set_platform_edges`, t7230 case 1): its box too. Undo and redo of the move give the same rows again.
- Hover: a test-only `scans::scope` in `in_move_layout`. After `move_plan_rows`, a hover on a waiting line away from the move counts 0, one on `beside` counts 1 and equals the rows after the click. After another edit and before the next read it counts 1.
- `waiting_move_rows` ends the line rows at their length and looks for the station in the last list too. `clickMap.test.ts`: `stations` places an unbuilt stop, gives a built one with `plannedFrame` the new frame, and `movePlanRootForEdge` stays null for its piece.

**Files on top of the list above:** `wasm.rs` (the field), `wasm/edits.rs#done_with`, `wasm/saves.rs`, `workers/heldRails.ts`, `workers/protocolState.ts`, `map/networkStations.ts`.
**Left as on master:** a finished built station that only a waiting move will shift gets blueprint rails but no second box.

VERDICT: simplest

## After the check of the design round (this wins over its steps)
Check: notes/T-8183-check-L2d.md.
1. **Step 6 is out**, and `move_pieces` with it: the hover keeps asking `in_move_layout` while a move waits, as built. Waiting moves are rare, it runs once per new target, and a kept set could go stale (the check found one way). The table's hover columns and the test that counts sketches go too. If the edit-work count or the game run shows a hover over 100 ms with a move of 100 pieces waiting, report it.
2. Step 4: `buildMovePlanDraw` draws a built station's box only when `boxChanges` says the move really changes it; a push that is only taken away leaves no box over a built station that stays as it is.
3. Files changed already and missing from the list: `trainworld/app/src/workers/clockPost.ts`, `stateRows.ts`, `stateRowsParts.ts`, `trainworld/sim/src/track/wasm/stations.rs`.
4. A finished built station that only a waiting move will shift stays as on master.

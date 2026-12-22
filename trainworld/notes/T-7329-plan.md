# T-7329 plan: lengthening a blueprint station leaves built crossovers until Construct

**Call made mid-build, 12-21 06:45 (orchestrator, to t7329):** Review PASS WITH FIXES (Opus): artifacts/trainworld/review/t7329-opus-review.md. Read it in full. Calls: - Finding 1, PLAN CHANGE accepted: a station's row in the Build tab is its own price plus only the replacement of the crossovers it clears, never a Construct of that station. construct_batch returns the replacement's price from its one sketch (as finding 1 says), asked once for all switched-on blueprint stations; each crossover's replacement goes to the first station that reaches it. The trial per station goes, which also settles finding 2. This replaces the plan's paragraph on blueprint_piece_costs. - Finding 3: write the island test first, under the plan's stop rule. If a held spread over a built crossover is refused, or built track moves at the click, stop and report before anything else. - Finding 4 and answer 8: keep both setups (the one with a waited blueprint crossover, and the new one), assert that no crossover has either end inside 350-690 after Construct and that the old one is gone by place and not by id, and fix the stale 'near 660' message. - Then the plan's missing tests listed in answer 8. Fold several claims into one test where they share a scene; the claims matter, not the count. - Answer 9: clear_crossovers takes no 'over'; the test that used crossover_built_value reads crossover_built_parts(xo).0 and that function goes. - Answer 4 stays as it is: T-7339 owns which view relay_broken asks. Say so in notes/T-7329.md in one line, with the player's case. - Answer 7: no code; the reload test covers it, with a crossover that set its track two-way. - The '$X off' figure beside the Build total comes out too small by the replacement's price. The price construct_batch now returns should let the page leave the replacement out of that comparison: do it if it takes under about ten lines and one field, otherwise put it in your report as left. Then the closing steps (full Rust suite, wasm, held saves, gates), the changelog item from the plan, and your report. T-7326 is being reworked in turn_end.rs, xo_room.rs, crossovers.rs and runrows.rs at the same time: keep out of those beyond what you have.

**Call made mid-build, 12-21 06:56 (orchestrator, to t7329):** Stopping was right. The island call is made: artifacts/trainworld/review/t7329-island-call.md. Read it in full; it is an approved PLAN CHANGE (the plan kept out of the spread code, this replaces that line). In short: a spread solve walks past exactly the built crossovers that constructing its blueprint stations will take out, and no others. The stations give that list (crossovers_in_way(n), one owner, also used by construct_batch and the Build tab's rows); it isn't stored. Pass it as one small struct with 'allowed', not as another argument. Built stations give an empty list, so nothing changes for them or for old saves. Construct keeps its order. Order of work: (1) the island call and its tests, island test first; if another spread step still refuses, stop and report the scene. (2) The fixes of the first review as in my previous note: the Build tab's rows by part, both setups kept, the old crossover gone by place, the missing tests, clear_crossovers without 'over', the $X off figure if small. (3) Filtered tests and agent_cargo.py check, then stop with 'Code written': the spread code gets its own review before the closing steps. Every test of a refusal compares with master's answer in the same scene: this task may add none.

**Call made mid-build, 12-21 07:25 (orchestrator, to t7329):** Good progress, the island works. From here take the four failing tests one at a time, by their own names, and make each assert_eq print the issues text, so one run tells you why a click was refused. For each refusal first ask the same click on master's rules (crossover dropped first): if master takes it, it is a fault to fix and not a setup to move. If a scene still won't build after two tries, leave it, write down what it does, and stop with 'Code written'; the reviewer will give you the scene.

**Call made mid-build, 12-21 07:38 (orchestrator, to t7329):** On the curve scene: the refusal PlatformRoom { meets: End, room: -1 } may be a real fault of the walk on a curve and not the setup, so don't move the scene yet. In the same test, make a twin where CurveIsl is built first and then lengthened (that takes the old path: crossover dropped first, as master does). If the twin accepts 340 and the blueprint one doesn't, it is a fault: find where the walk past the crossover ends (continues_across / track_on_past_crossover on a curved joint, or the room test measured from the wrong piece) and fix it there. If the twin is refused too, the scene is too tight: use the longest length the twin accepts. Same question for any later scene that is refused.

**Call made mid-build, 12-21 07:58 (orchestrator, to t7329):** Second Opus review: PASS WITH FIXES, artifacts/trainworld/review/t7329-opus-review2.md. Do its 'Must fix before landing' list 1 to 5 as written, in that order: 1. construct_batch: clear every station first, then one relay_broken, one tally before and one after; share the difference by each station's dropped value. Its test: two close blueprint stations over two built crossovers, Construct all. 2. lanes_around_in: where a near piece comes back not whole, add crossovers_in_way of the stations on it and walk that one piece again only if that added any; carry the added ids in LaneShifts; delete the check_gone block in expand_cluster. Its test: s2 placed and lengthened beside s1, with s1 facing it and facing away. 3. inline_other_skip answers as inline_other at any joint where no port is in gone. 4. Delete corridor_span, put the doc comments back where they belong, E32's code column. 5. The test corrections it lists. Leave the '$X off' figure: it gets its own task. Don't add tests beyond the list. Write each new test, read it through once against the code, then run it by name, one at a time; two failures of the same test for a reason you can't name from the code: stop and send me the numbers with question.py. Then the closing steps in one go: rebase onto master (agent-tree.mjs rebase t7329; T-7237 landed in service.rs, timing.rs, world/), full Rust suite, wasm, held saves --landing, gates --change fix, one New York game run lengthening a blueprint station over a built crossover and constructing it, notes with the all-pass run recorded, changelog items for what a player notices, and the report. I have the review of your last changes done beside your closing steps, so report 'Code written' with report progress the moment the new tests pass if your tools allow it, and carry on.

**Call made mid-build, 12-21 08:38 (orchestrator, to t7329):** Third Opus review: PASS WITH FIXES, artifacts/trainworld/review/t7329-opus-review3.md. Construct, the prices and the tests hold. Left: (a) lanes_around_in misses one case: s1 can clear a crossover from its far joint without standing on the near piece f. Also ask platforms_on(h, 1.0) for each host piece h in crossover(xo).chain of the crossovers at the joint where the walk stopped, use margin 1.0 for f too, and repeat while that adds an id and the walk is still short. Add its example to the beside test: crossover 860 to 940 on e1, s1 at 1020 with 300 m, s2 at 700 on e2 with 340 m; run that case once before the fix, it should be refused. (c) reload part 1: call reconstruct_turnback_record(xo) with Mid on one side and, on the other, a two-way piece that ends at a joint before any station; buffer_ways must not name that piece. (b) Then rebase (agent-tree.mjs rebase t7329): your tree doesn't hold T-7326 (d4bece875) or T-7335 (2f64e3fe5). docs/track-rules.md conflicts at line 146: keep both tests' names. After the rebase: full suite, wasm, app typecheck, held saves --landing, gates --change fix, and your New York run once more. Write in the notes that the two new tests of the second review fail without their fixes, if you saw it; run each once with its fix taken out if you didn't. Then report.

**Call made mid-build, 12-21 09:06 (orchestrator, to t7329):** On far_joint in t7329_beside_station_lengthened_past_neighbor_crossover: your reading is right, it is the scene, since master's twin refuses it too. If the run with s1 at 1080 passes, go on. If it is refused with NoRoomToSpread once more, don't try another position: take far_joint out, keep the cases that run, and say in the report what far_joint was to show, which code line covers it, and that no layout was found where master accepts the lengthening. Then the full suite, gates and your report. Four tasks wait on this landing.

**Call made mid-build, 12-21 09:23 (orchestrator, to t7329):** The landing stopped on one item: the two-close-stations regression test was never run with its fix reverted, which was required (artifacts/trainworld/review/close-check-T-7329-2026-12-21.md). Do only that: take that one fix out, run just that test and see it fail, put the fix back exactly (git diff must match what you had before), run the test once more and see it pass. Write both results in notes/T-7329.md with the failing assertion. No full suite again, since the code ends unchanged. If the test passes without the fix, stop and say so. Then report, ending Fate: done.

**Call made mid-build, 12-21 09:39 (orchestrator, to t7329):** You were right to stop. Opus read it (artifacts/trainworld/review/t7329-fix1.md): the fault Fix 1 guards can happen, and it gives the scene your test needs, with the arithmetic: a blueprint terminus A (300, 400 m) over xo1 400-480 and M2 (790, 400 m) over xo2 610-690; without Fix 1 the line moves onto xo2, M2's clear drops it, and the line breaks. Rewrite t7329_two_close_blueprint_stations_over_two_crossovers to that scene. Then: run it with Fix 1 taken out and see it fail on the line being broken, put Fix 1 back exactly, run it again and see it pass. Write both results in notes/T-7329.md. Then agent_cargo.py test --full once if the tree's sim/ code outside that test is unchanged only if a gate asks for it, gates, and report with Fate: done. If the scene passes without Fix 1 too, stop and say so in the report's first line, ending Fate: left.

Written 12-21 by a read-only planner against master e45622dee and tree t7319's code as it stood that night (unfinished). Nothing was built or run; minutes are estimates.
Revised 12-21 after the plan check and three Helium reads (notes/T-7329-check.md, notes/T-7329-read-undo.md, -saves.md, -readers.md; the undo read found nothing). All five of the check's gaps, its rename guard and the three findings hold up in the code and are worked into the text. The model is the same.
Paths are under `trainworld/sim/src/track/` unless they say otherwise. **Starts after T-7319 lands**; what leans on its code is listed under "What depends on T-7319".

**At the top**
- No goal gets less true and nothing new is refused. It does what the orchestrator settled in notes/T-7319-design.md (the calls at its top): the built crossover stays until Construct, which moves it and prices it.
- **Track rules: 0 rows added, removed or reworded.** R33 already says a built line keeps its route until things are constructed. E32 stays true as written; when it happens for a blueprint station goes in docs/track-and-service.md. Only E32's code and test columns change.
- **Left as today: a blueprint station that stands at a node instead of inside a piece.** Only old saves have them, and T-7287's remainder makes them ordinary. Its crossover still moves and is charged at the click.
- One behaviour could go either way and is Anita's (filed): see "Not asked for".

## 1. What is wrong today
`lengthen_op` (wasm/stations.rs) drops every crossover the longer platform reaches, built or not, whatever the station is. For a blueprint station over a built crossover that means:
- the crossover is taken out and a new one charged at the click (`set_station_props` commits with `charged_with(moved)`),
- the edit is final, so it can't be undone,
- a running line that used it is written onto a new crossover, or breaks where none fits.

## 2. Simplest model and invariant
**I: a blueprint station's platform, inside a piece, runs on past built crossovers. Constructing the station is what takes them out, and that one edit also lays their replacements and is what gets priced.**
- **Nothing is stored.** The wanted length is already on the station (`StationData.platform`). "The crossovers in the way" is worked out by the same walk that finds them today, at Construct instead of at the click.
- **One question in one place:** `platform_walk_from` takes a required argument `over` (may it pass built crossovers). A caller that has a station passes `Network::over_crossovers(n)`: not built, and standing inside a piece (`anchor_of`). A caller with no station yet (the placement ghost) passes false. A reader that forgets doesn't compile, as with T-7319's `View`. It is not `View` itself, which says what a train sees.
- **Why not stations at a node:** they check their room against the piece's end (`check_station`) and lengthen by rejoining pieces (`resize_op`), which a crossover left in place stops. Passing it would refuse a length that works today, and teaching that old path the new rule is work T-7287 deletes. The one owner answers false for them, so every path does what it does now.
- **Blueprint crossovers in the way** still move at the click, free, as today. They aren't in service, and the walk only passes built ones.

Why nothing simpler works:
- **Only skip the drop:** the walk stops at the crossover, so `check_anchor` refuses the length with "junction". That is a new refusal.
- **Skip the drop and let that one refusal through:** the platform would be drawn cut off at the crossover, every later edit nearby would hit the refusal again and be applied twice (`apply_checked_core`), and the commit needs a flag.
- **A bit on the station ("lengthened over a crossover"):** exact, but a saved field, about 25 `StationData` literals, and shared between a station's stop nodes.
- **Lay the replacement in blueprint at the click, as placing does:** needs route searches to treat a built crossover under a blueprint platform as a last choice. More state and more than one landing. It is offered under "Not asked for".

## 3. Changes

**The walk (net/stations.rs)**
- `over_crossovers(n)`: new, the one owner of the rule.
- `platform_walk_from`, `platform_walk_side`, `continues_across`: take `over`. With it, where a track has no one-to-one partner at a joint, the walk takes `track_on_past_crossover`, provided every crossover single at that joint is built. The crossing test at the end of `continues_across` leaves out moves onto those singles. All other joints behave as now.
- `room_issue` and `loose_end_reached` take `over` and hand it on.
- `check_anchor`: walks with the station's own answer. Its test for a platform standing between a crossover's two ends (T-5294) becomes one function, `crossovers_across` (the crossovers on the home piece that touch the platform's tracks). `check_anchor` skips built ones where the station may pass them, since E31 can slide the middle onto that piece.
- `platforms_on` gets a strict twin on the same body (no station passes a crossover), for one reader: `reconstruct_turnback_record` (wasm/crossovers.rs). On load it rebuilds which track a crossover made two-way by walking out to the first platform. With the longer cover it would take a two-way piece on the far side for the crossover's own, and Construct would set it back to one-way. This adds no repair on load; that rebuild exists and keeps reading what it reads today.

**Lengthening (wasm/stations.rs)**
- `reached_crossovers` takes `over`. With it: the blueprint crossovers where the walk stops, never a built one, even where both meet at one joint (once the blueprint one is dropped, the loop's next walk passes). Without: today's answer plus `crossovers_across`, so a platform lying wholly between a long crossover's ends finds it too.
- `clear_crossovers`: lift the drop loop out of `lengthen_op` (find, drop, note the lines and the built value). `lengthen_op` and Construct both call it.
- `lengthen_op`: calls it with the station's own `over`, so a built station (or one at a node) does what it does now and a blueprint one drops only blueprint crossovers, with nothing moved to pay for.
  - With automatic crossovers off, a blueprint station whose strict walk stops at a built crossover is refused with the junction message, as today.
- `end_kept_op`, `end_shift`: walk with the station's own `over`, so the platform can slide past the crossover.
- `set_station_props`: a blueprint station's length change goes through T-7319's `run_move_nodes` instead of `run`; a plain rename stays on `run`, so it searches nothing. That keeps running lines alone, lays a blueprint crossover for a line that now needs one, and is one undo.
- `platform_cost`: a station that may pass crossovers costs nothing and is skipped. Any other is priced by its trial, so the special case for displaced built crossovers goes.
- **Placing stays as it is:** `station_ops_with` refuses a new station whose strict walk meets a built crossover (today's issue from `room_issue`) or that stands between one's ends (`crossovers_across`, today's `PlatformCrossing`). New stations only; a platform joined to a station that exists isn't asked. This check goes if Anita says yes below.

**Construct (wasm/links.rs, wasm/money.rs, net/costs.rs)**
- `construct_batch`: for each station the ops build that isn't built yet, ask `reached_crossovers` without `over`. None, the usual case: nothing more happens. Otherwise, in this order:
  1. read `crossover_users` once, before anything is sketched;
  2. sketch the Construct ops first (dropping first would rejoin pieces and leave the ops naming pieces that are gone);
  3. `clear_crossovers`, then `relay_broken` for the lines that used them, built, as `lengthen_op` does. A crossover counts as built, and as moved, only if it was built before step 2, so one these ops build isn't paid for twice;
  4. unsketch and append the ops.
  It runs whether or not automatic crossovers are on now: the length was accepted while they were.
- It returns the op, what it laid and the moved value. `construct_run_ops` commits with `charged_with(moved)` and records `placed_turnbacks`, or releases the ids on a refusal.
- `construct_quote` and `construct_cost` (through `batch_quote`): `batch_quote` adds the moved value to the result's `rise` and works the charge out from that, in one place, and the ids are released. `move_plan.rs` calls `batch_cost` with nothing moved.
- `ConstructionBill`: Construct has never deleted a piece before. `finish` asserts that its rows add up to `rise`, which now includes the moved value, and the rows must say the same:
  - a built piece gone after the trial (the halves that rejoin) is credited like a repriced one;
  - a moved crossover isn't: its piece and the junctions lost with it keep their price. Which junctions those are is `crossover_built_value`'s own test (two crossovers sharing a joint lose it once, with the last), so that function also gives the list, and `clear_crossovers` hands it to the bill. A junction that is still there isn't touched.
- `blueprint_piece_costs` (the Build tab's rows by part): these rows price each blueprint thing alone and would leave out the replacement the total includes. In wasm/money.rs, a blueprint station with a built crossover in its way gets its row priced as Construct prices that station alone (`construct_quote`, without trains); if that is refused, its own price as now. No new row and no app change.

**Docs:** docs/track-and-service.md (the "Lengthening" lines around the E32 paragraph): a blueprint station leaves built crossovers in place and Construct moves them. docs/track-rules.md: E32's code and test columns. The wiki doesn't mention it.

## 4. What depends on T-7319
| Part | What it uses as it stands in the tree | If that changes |
|---|---|---|
| The click leaves running lines alone | `AsBuilt` searches walk past an unbuilt station's cut, which E31 moves | needed: without it a stub turn can still break |
| `set_station_props` | `run_move_nodes` (wasm/edits.rs) and `commit_station_relay` | call whatever moving a blueprint station calls |
| `clear_crossovers` at the click | `waits_for` inside `crossover_users`, and `relay_broken` leaving a line that still joins where it is | same calls, new names |
| Construct | `relay_broken` with `View::Planned` | master's version also works here |

The walk, `construct_batch`, the prices, the bill and the load read don't touch T-7319's code. Its test `t7319_lengthen_over_waited_crossover` must pass unchanged.

## 5. Readers, from a search (master e45622dee)
**`platform_walk_from`** (owner net/stations.rs)
| Passes | Where |
|---|---|
| the station's own answer | net/stations.rs:1145, :1305, :1323, :1356, :1434, :1456, :1480; building.rs:258; net/spread/way.rs:336; wasm/draw.rs:1326; wasm/polylines.rs:197; wasm/stations.rs:1362 |
| handed down by its caller | net/stations.rs:59 (`loose_end_reached`: wasm/stations.rs:1080 false, :1406 the station's, wasm/tests/reach_tests.rs:82 false), :1291 (`room_issue`: net/stations.rs:1151 the station's, wasm/stations.rs:882 and wasm/tests/platform_tests.rs:122 false); wasm/polylines.rs:1327 (`platform_way_in`); wasm/stations.rs:1415 (`reached_crossovers`) |
| false, no station yet | wasm/stations.rs:881, :973; wasm/tests/platform_tests.rs:120 |

`platform_way_in`: wasm/polylines.rs:1486, wasm/move_plan.rs:582 the station's; wasm/stations.rs:550 the joined station's if there is one; wasm/stations.rs:115, :490, :538, wasm/polylines.rs:1407, :1479 false.
**`continues_across`**: net/stations.rs:1242 (the walk); :1087 and :1579 false (a station at a node; the page's `platNext`, which app/src/map/stationSnap.ts:226 reads for new stations only).
**Readers of the cover** (`platform_cover`, `platforms_on`, `platform_walk`, `anchor_stretch`): one needs the strict twin, wasm/crossovers.rs:995 (`reconstruct_turnback_record`, called on load at wasm/saves.rs:359). The rest need no edit; for a blueprint station they now see the whole platform: addtrack.rs:332, :382, :528; ends.rs:440; loops.rs:124, :166, :204, :242; net/beside.rs:44; net/spread.rs:547, :603, :949, :1175, :1570; net/spread/lanes.rs:33; net/spread/upgrade.rs:93, :113, :136; net/store.rs:755, :761; net/xo_room.rs:63, :100, :166, :260, :301; passing.rs:57; wasm/crossings.rs:557; wasm/crossovers.rs:120, :718; wasm/draw.rs:1265; wasm/edits.rs:832; wasm/kept.rs:666; wasm/links.rs:210, :258, :858, :1105; wasm/move_plan.rs:635; wasm/platpic.rs:353, :360; wasm/rebuild.rs:206, :507, :1431; wasm/stations.rs:401, :562, :1113, :1139, :1633; world/ops.rs:270. That is wanted: nothing new gets laid under the platform.
**`reached_crossovers`**: wasm/stations.rs:1451, :1790. **`lengthen_op`**: wasm/stations.rs:1207, :1793.
**`construct_batch`**: wasm/links.rs:190, wasm/money.rs:598, :603, wasm/spread_tests.rs:180. **`batch_cost`**: wasm/money.rs:598, wasm/move_plan.rs:442.
**`crossovers_on`** at net/stations.rs:1188 moves into `crossovers_across`; its other readers (shunt.rs:189, compile.rs:1035) don't ask about platforms.
**`crossover_built_value`**: wasm/stations.rs (`lengthen_op`), wasm/tests/reach_tests.rs (`t6340_...`).
**`blueprint_piece_costs`**: wasm/money.rs:543 (over net/costs.rs:241); app/src/workers/clockQueries.ts:105, read by app/src/ui/Blueprint.tsx `BlueprintBreakdown`; src/bin/edit_fuzz.rs:503; wasm/station_join_tests.rs:174, wasm/tests/blueprint_tests.rs:385.
**`construct_ops` that goes on to the batch**: wasm/links.rs:185, :664, wasm/money.rs:443, :597.
**`construct_ops` used without the batch**, unchanged: wasm/joins_tests.rs:33; wasm/ferry.rs:86 (ports), wasm/lines.rs:623 (`line_plan_info`; a station op already makes it "not only crossovers"), wasm/world_data.rs:203, :207 (terrain under what gets built; the new crossover lies on the same track).

## Deletes
- `platform_cost`'s branch for a blueprint station over built crossovers, and that half of its comment.
- `lengthen_op`'s own drop loop (moves to `clear_crossovers`).
- For blueprint stations inside a piece, the charged and final commit of a length change.
- `check_anchor`'s own crossover-host loop (moves to `crossovers_across`).
- No save changes: a save where the crossover already moved is an ordinary network.

## What the player will see
Make a blueprint station longer so that its platform covers a built crossover. The platform is drawn at its full length in blueprint, over the crossover. Trains keep running over the crossover, no money is taken, and Ctrl+Z takes the length back. The button "Expand it" on a line's train length shows no price for that station. The price of Construct (for the station, the line, or everything), and the station's row in the Build tab, include the replacement crossover. On Construct the old crossover goes, a new one appears clear of the platform, and the lines use it. If none fits, those lines break then, as they do when a built station is lengthened. No strings are added or changed.
Changelog: one fix item ("Lengthening a blueprint station no longer moves built crossovers or charges for them before Construct").

## Not asked for
1. **Placing a new blueprint station right over a built crossover** is refused today, while placing a short one and lengthening it works. Should placing work the same way, with Construct moving the crossover? I'd say yes: it is one behaviour instead of two, one refusal fewer, and the check in `station_ops_with` is deleted. Filed for her; it stays refused in this build.
2. **Idea for later:** show the replacement crossover in blueprint as soon as the station is lengthened, as placing a station does, instead of only its price. Its own task, probably over 90 minutes.

## 6. Edit time and derived state
- **Edits:** no whole-world scan added. The walk does extra work only at a crossover joint, for a blueprint station. Lengthening a blueprint station over a built crossover gets cheaper: it no longer reads every line's crossovers or searches new routes for it.
- **Construct and its quotes:** one short walk per station being built. `crossover_users` (all lines, once per batch, never inside the loop) and the re-laying run only when a built crossover really is in the way. While such a station waits, every quote that includes it does that work, about what one hover on "Expand" costs today. The Build tab's rows by part add one such trial per station with a crossover in its way, only while they are open.
- **Derived state: none.**

## 7. Tests (wasm/tests/reach_tests.rs; copy the setup)
Fixture: `straight(2, len, stations)` from the scene library with two built stations, a built crossover that a running line turns on, and a blueprint station short of it. `t7319_lengthen_over_waited_crossover` (wasm/tram_tests.rs) has the closest layout; its `draw_xo` crossovers are built. Use `terminus_line` for the end station. Each test must fail on master first, except the station at a node and the kept refusals.
- **The click:** lengthen the blueprint station over the crossover. Same crossover, same path and round trip, line running, cash unchanged, `platform_cost` 0, the platform's cover reaches its full length, one undo restores the length. Renaming it does no route search (`scans`).
- **Construct:** the quote equals the charge, and equals what lengthening the same station after building it costs on a twin (as `t6340_built_automatic_crossover_moves_charged_as_new` compares). The new crossover is built and clear of the platform, and the line runs on it. Once with Construct all, whose cost rows add up to the charge, and once with the station alone.
- **After a reload:** track on the crossover's far side set two-way, lengthen over it, then Construct once straight away and once after save and load: the same track directions, lines and charge.
- **Prices agree:** two crossovers sharing a joint (scissors) in the way: the rows by kind, the rows by part and the charge are the same sum.
- **Between the ends:** a high speed crossover longer than the platform. A blueprint station resting between its ends constructs (Construct moves the crossover), and placing a new one there is still refused.
- **Station at a node** (`crate::track::tests::station`, unbuilt): lengthening it over a built crossover works and charges as on master. This one passes before and after.
- **No room:** the line runs until Construct and is broken after it.
- **End station (E31):** a blueprint end station lengthened until its middle passes the crossover keeps its end; a planned line that ends there still has a route before and after Construct.
- **Island platform:** the same click with an island, whose tracks spread, isn't refused, and the built track doesn't move until Construct.
- **Twice:** lengthened again with a second crossover further out in the way; Construct moves both.
- **Kept refusals:** placing a new station there, and lengthening with automatic crossovers off, both still say junction (the second beside `t6315_automatic_crossovers_off_keeps_the_planned_junction`).

**Riskiest: the island test.** Spreads already walk past crossovers (`Through::PastCrossover`), but none has been held in blueprint over one. If it is refused with "no room to spread", or built track moves at the click, stop and report the scene; don't add a case to the spread code.
**Stop rule:** no existing test's expected result may change. If one does, report the test, what it expected and what it got.

## 8. Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move at Construct), `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`. One game run (blueprint station lengthened over a crossover with a train on it, then Construct) with a screenshot of each. `node trainworld/checks/held-saves.mjs`, since a function the load calls changes which read it uses (no held save should differ). No benchmark.

## 9. Production files
- sim/src/track/net/stations.rs#over_crossovers#platform_walk_from#platform_walk_side#continues_across#platform_continues_across#room_issue#loose_end_reached#check_station#check_anchor#built_past#platform_walk#platform_index#platform_cover_with#platforms_on#platforms_in#crossovers_across
- sim/src/track/wasm/stations.rs#reached_crossovers#clear_crossovers#lengthen_op#end_kept_op#end_shift#set_station_props#platform_cost#station_ops_with#end_slide#bare_end_at#preview_way_for#station_at
- sim/src/track/wasm/links.rs#construct_batch#construct_run_ops
- sim/src/track/wasm/money.rs#construct_cost#construct_quote#batch_cost#batch_quote#blueprint_cost_items#blueprint_piece_costs
- sim/src/track/net/costs.rs#ConstructionBill#crossover_built_value
- sim/src/track/wasm/crossovers.rs#reconstruct_turnback_record
- one argument each: sim/src/track/building.rs, sim/src/track/net/spread/way.rs#covered_shift_ends, sim/src/track/wasm/draw.rs, sim/src/track/wasm/polylines.rs#end_walk#platform_way_in#platform_ends_in#platform_way#station_platform_way, sim/src/track/wasm/move_plan.rs, sim/src/track/wasm/spread_tests.rs
- sim/src/track/wasm/tests/reach_tests.rs, sim/src/track/wasm/tests/platform_tests.rs (one argument, two places), docs/track-and-service.md, docs/track-rules.md

## 10. Overlaps
| Task | Shared | What to do |
|---|---|---|
| T-7326 | no function in common. It changes the turning walks (net/xo_room.rs, net/turn_end.rs, stubturn.rs), this one the platform walk | either order |
| T-7227 | `reached_crossovers`: it adds crossovers whose blueprint node lies under the platform. It also edits `drop_turnback_ops`, which is only called here | land this first if it is ready; T-7227 then adds its case beside the blueprint ones |
| T-7231 and its landings | T-7311 edits `anchor_plan` in wasm/stations.rs and the delete path in wasm/links.rs, near but not in these functions. `end_kept_op` keeps `carry_lines` in both plans | either order; no design change |
| T-7287 (left) | merges the last stations at a node into their track | when it lands, `over_crossovers` is just "not built" and `reached_crossovers` loses its node branch |
| T-7310 | new exports in wasm/stations.rs and `kept_check` in wasm/money.rs, other functions | rebase only |

## 11. Estimate
**About 105 minutes, Gemini Neon** (95-125): walk and load read 25, lengthening and placing 20, Construct with its prices, bill and rows by part 30, tests, full suite and held saves 30. The first draft said 85, the task 50-80.
- From first launch to landing, plan checks and waits included (launches.jsonl, landings.jsonl): T-7002 60 min (+110/-26), T-6728 70 (+134/-116), T-6340 102 (+157/-101), T-6315 136 (+303/-76). T-7198 took 29 min of coding, but hours to land.
- Expected here: about +170/-60 in code plus about 200 lines of tests, closest to T-6340, which first made this crossover move and its price.
- **Over the 90 minute guide, and not split:** the click without Construct's part leaves a built station over a crossover, and Construct's part alone can't be reached by a player or a test. If it runs long, the rows by part in the Build tab are the piece that can follow on its own.

VERDICT: simplest

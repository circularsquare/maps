# T-6566 plan: an unbuilt station leaves built rails alone (landing 11 of 12)

**Call made mid-build, 12-20 11:02 (orchestrator, answering t6566's question 1):** Orchestrator 10: yes. That assert is the fixture's setup, and T-6566's approved rule makes the manual hold redundant. Drop the manual hold and use the natural one. Turn the nonzero-laid-sides precondition into the new rule's check: no laid sides before Construct. Keep every rail assertion as it is, and note the change in your report. Question: "T-7230 move_plan_tests.rs:173 asserts nonzero laid sides on the island before manually holding it. The approved automatic hold necessarily makes that fixture assumption false. May I remove just the manual setup and use the natural hold, preserving all actual rail assertions and sharing coverage with T-6566? I recommend yes to avoid changing expected behavior of the overlay test."

**Call made mid-build, 12-20 11:09 (orchestrator, answering t6566's question 2):** Orchestrator 10: yes. Fixing your own probe's setup so it lays track the way the game does (two-way tracks as built_straight_line, edge ids re-read after crossovers are added) is fine. Keep going, and name the setup change in your report. Question: "Before any production edits my incomplete T-6566 quote probe on master failed to create its island with PlatformRoom at a junction. I kept the old edge id across the running line adding auto crossovers. The brief says stop on a named test failure. This is fixture setup only, no planned assertion reached. May I fix setup with two-way tracks as built_straight_line does and keep going? I recommend yes."

**Call made mid-build, 12-20 11:25 (orchestrator, to t6566):** Orchestrator 10: the redo mismatch (8 save bytes at wasm/spread_tests.rs:45) is in your own change's area, so fix your code and keep going: most likely the new held/waiting platform state isn't fully captured or restored by undo/redo (compare the two saves' differing block to find which field). Don't change the test's expected result; ask (question.py) if you think it's wrong. Then full suite, wasm, typecheck, the NYC game check with one screenshot, gates, report.

**Call made mid-build, 12-20 11:29 (orchestrator, answering t6566's question 1):** Orchestrator 10: yes. Settling owed train work before each save is what the game does (clockSaveOpen.ts), so it's a setup change; keep exact byte equality. Name it in your report, then carry on. Question: "All 8 differing bytes are weekday train rates in LRT1, not faces. clockSaveOpen.ts:42,68 calls settleOwedNow before saving and history.step settles before undo. The fixture saves before outstanding train work finishes. I propose calling a.settle_owed() before each save in the test just as the game does, keeping exact byte equality and no production save change. OK?"

**Call made mid-build, 12-20 11:37 (orchestrator, answering t6566's question 2):** Orchestrator 10: yes. An existing built push is where the built rails are now, and the task's rule is that nothing moves built rails before Construct, so a fully held unbuilt station keeps the stored pushes until Construct. Add the regression to t6566, then the full suite, wasm, typecheck, the game check, gates, report. Question: "Full suite passes after settling. Review found an R78 edge case in 11a2: place island before building its double, construct just the piece, then lengthen unbuilt island. Holding its sides gives empty laid spread, so cluster_spread_ops can clear its existing built push. I propose keeping existing stored pushes for a fully held unbuilt station until Construct and adding this regression to t6566. Is that the intended rule? It needs a second full run and wasm."

**Call made mid-build, 12-20 12:01 (orchestrator, to t6566):** Orchestrator 10: the Opus visual review passed (trainworld/notes/T-6566-visual.md). The Neon code review asks for 4 fixes: trainworld/notes/T-6566-review.md. Check each against the code first and fix the real ones; if a fix would change the plan's rule (built rails stay until Construct; held stations keep stored pushes; prices as now), ask with question.py first. Then the full suite, wasm, typecheck, gates, report.

**Her calls, 12-20 09:35 (a-2026-12-20-14, -15):** (1) Changes on built stations that wait for Construct (a platform's side, an added platform) also draw their new rail curve in blueprint blue: "yeah this would be nice. we probably should continue to draw the existing structure too since that is what is real." So the built track keeps being drawn as it is, with the new curve over it. (2) An unbuilt station on built track marks its held platforms "held until Construct" in the station picture, as built stations do ("sure"). Both are T-7249, after this task; this plan builds as checked.

**Call made mid-build, 12-20 08:21 (orchestrator, to t7230):** Heads-up: tree t6806 (T-6806, done, waiting on a bench) also changed app/src/workers/clockMain.ts in stateSteps and buildStateSteps. t6806 lands first. Keep your clockMain.ts change small and inside buildStateSteps; when I tell you t6806 has landed, rebase with node trainworld/checks/agent-tree.mjs rebase t7230 (resolve, then agent-tree.mjs continue t7230).

**Call made mid-build, 12-20 08:42 (orchestrator, to t7230):** Opus code review: FIX, findings in artifacts/trainworld/review/t7230-code-review.md: (1) when planned is true, planned_spreads takes its cluster and pushes from net.planned_spread(n), the one owner, including a non-empty before; (2) drop a station's old cache key when its spread node changes, so no stale rows stay after undo, delete or load; (3) stop transferring heldRailsRows in stateSteps (or never read it after transfer). Also make the test assert that Construct actually moves the rails (held rails differ from the rails before) and cover a non-empty before. Check each against the code, fix the real ones, then the full agent_cargo.py test, wasm, typecheck and gates, and report with Fate. Ask (question.py) before changing any test's expected result. Keep your clockMain.ts change small: t6806 lands first and you will rebase on it.

Written 12-20 against master ef134b8e2 by p6566 (Opus, read-only). Paths are under `trainworld/sim/src/track/` unless they
start with `app/`. Design: notes/edit-independent-of-save-size-2026-12-14.md section 2. Her answer: a-2026-12-14-69. Nothing run.

**Plan check (notes/T-6566-check.md, Neon, PASS WITH FIXES).** All four gaps are taken; each is fixed below:
- hover `preview_rails` dropped;
- four more face readers added to 11a2;
- one price leader across a mixed held group;
- rows also for stations on the changed edges themselves.

One note was not needed: `stations_near` being `pub(crate)` blocks nothing, because wasm/move_plan.rs is in the same crate.

**At the top.** Three landings, filed:
- 11a1 = T-7230, which lands first;
- 11a2 = T-6566;
- 11b = T-7231, which needs its own read-only plan first.
- 11a2 does what she said on 12-14: built rails stay, and the blueprint shows the new curve. The platform is drawn at its place over the unmoved rails, as in the ask she answered. A platform is held only where it would move a built rail.
- **The goal (as fast as on empty track) needs 11b.** The cut alone makes every station on built track owe train work, so 11a saves no time by itself.
- No goal gets less true (see Goals).

## Where the train work comes from on master
`trains_read` (world/history.rs:937) is set by:
- `der.built_moved`: `recut` lists the built piece (net/derive.rs:248), because the anchor cuts every track there (derived.rs:269). **11b.**
- `t.built_lines`: `anchor_plan` remaps every path on the piece, running lines too (`carry_lines` + `TrackRemap::anchor`, wasm/stations.rs:1042), and `set_line` compares paths (net/edit.rs:609). **11b.**
- `t.built_edges`: `note_spread_change` fires on any push change on a built piece (net/stations.rs:1046). **11a2.**
- Ease changes at track ends under the push: `end_ops(covered_shift_ends)` (world/ops.rs:318). **11a2.**
- A built neighbour's spread re-laid (`adj_ops`, R91): it reads only platforms that take room (`platform_spans(n, false)`), so 11a2 silences it.
- Left as is:
  - `lines_ending_over(anchors_covering_with(..))` (net/stations.rs:1444), only where the station covers a running line's end (R94).
  - `set_station`'s `built_nodes` never fires, because an unbuilt station's `built_view` is None.

## Simplest model and invariant
**I-11: an unbuilt station changes nothing trains read. Its cut and its pushes happen at Construct; until then the blueprint draws them.**
- **Push (11a2), stored once in the platform face,** as T-4829 holds a built station's side change: planned sides in `face_plan`, laid sides 0. Laid sides 0 take no room in the laid spread, and Construct lays the plan (`face_planned`).
  - Not T-5066's `FACE_BLUEPRINT`: about 20 readers skip blueprint platforms (`one_track`, `station_slots`, `station_faces`, demand), and an unbuilt station would lose its platforms there.
- **One place decides: `apply_spread_updates`, first, before `end_ops(covered_shift_ends)` and the spread loop.** If an unbuilt station's laid spread would change a built track's push:
  - the batch holds its platforms instead of storing those pushes (an `Op::Station` with held faces, applied raw like the spread ops);
  - the station joins `planned_validate`, so its planned spread is checked at the click (`NoRoomToSpread` as today) and Construct can't fail.
- The test "would a built track's push change" is the comparison now inside `lay_blueprint_platforms`, moved into one helper both use.
- Construct already lays held faces (`face_planned`, wasm/links.rs Construct ops) and re-lays the spread. R3: Construct is an edit of its own station.
- Price stays master's: `spread_split` prices a held unbuilt station by `pushes_price` of its planned spread. Those are the same pushes master stores, so the quote is the same (pushes on built track count as built there, as on master).
- **Drawn shape, worked out on read (11a1):** `held_rails_rows(nodes)` gives the rails of the pieces each named station's planned spread pushes, as Construct lays them (empty if it isn't held).
  - Built on `planned_spreads` (wasm/move_plan.rs), which gains `planned: bool`.
  - The page draws these rows with the MovePlan blueprint stroke.
  - The hover is unchanged. Station hovers on track never draw `preview_rails` (`preview_station_pick`, and clock.worker.ts reads them only for free stations), and `trial_light`'s closure can't sketch.
- **Why nothing simpler:**
  - Derive the hold from built flags ("no room on built track"): a piece built alone under a laid station (R78) would have its rails pulled back at the station's next edit.
  - `MovePlan`: brings `PendingMove` refusals that Track 4 and Track 9 don't list, and its view scans every node.
  - Limit the solve to unbuilt tracks (`SpreadAsk.allowed`): an island between two built tracks gets no room and is refused.
- **Cut (11b, for its own plan):** an unbuilt anchor ends windows, as a blueprint node does (T-6710), instead of cutting the parts trains run on.
  - Running lines keep naming the whole part. Construct makes the cut (`TrackRemap::Cut` with a span shift, as `Split` at a blueprint node).
  - Calls its plan must make:
    1. Every unbuilt anchor (old saves convert at load), or only those on built pieces (a piece built alone flips its cuts to windows).
    2. Past 15 window ends per piece (4-bit spans, `with_span`): never a refusal (Track 9), and a fallback derivable from records.
    3. A save level.
    4. A stop at an anchor window end gives straight on and turn back (`cut_from`, `at_cut`, `from_cut`, `turns_into`).
  - 186 non-test call sites of `stops_cut_on`, `cuts_of` and `anchor_of` to class as "a cut trains see" or "a station on this piece".

## Landings (line edit-speed, serve P1)
- **11a1, T-7230, "The blueprint draws a held station's new rails".** Nothing is held before 11a2, so nothing shows. Goal: `held_rails_rows` equals the rails Construct lays.
- **11a2, T-6566, title kept.** Goal: an island placed on running double track moves no built rail until Construct, and its new curve is drawn. After T-7230.
- **11b, T-7231, "An unbuilt station on built track leaves trains' parts whole".** T-6566's goal moves here. A 60-minute Opus plan, then about two Neon landings, after T-6566 (both edit wasm/stations.rs and the Construct ops).

## Places that change
**11a1**
- wasm/move_plan.rs: `planned_spreads` (adds `planned`), new `held_rails_rows(edges, nodes)`.
- app, workers/clockMain.ts `buildStateSteps`: passes the change set's edges and nodes. The rows cover:
  - held stations on those edges themselves (`platforms_on` and `anchors_touching`, as world/history.rs:359-369 does);
  - held stations `stations_near` finds beside them (net/spread/lanes.rs:18 skips the edge itself);
  - touched station nodes;
  - every held station, at load.
- app: protocolState.ts (one field); clockSnapshot.ts `toWorld` keeps a per-station map; game/types.ts `WorldView`; map/movePlan.ts `buildMovePlanDraw` adds them to its strokes.
**11a2**
- world/ops.rs `apply_spread_updates`: the hold.
- net/spread.rs:
  - `lay_blueprint_platforms`: its comparison becomes the shared helper.
  - `spread_split`: a held unbuilt station is priced on its planned spread, as `held_group` prices a built one. In a group with both built and unbuilt held stations, one leader is picked across every active `station_planned` member of `held_members`, skipping `station_off` ones, so `full - others` is charged once.
- net/stations.rs `note_spread_change`: only a push on a built *track* counts (piece built, track not planned), as trains see it.
- net/spread/way.rs `covered_shift_ends`: only platforms that take room.
- wasm/stations.rs `station_faces`: an unbuilt station's box takes its planned sides, so it is drawn at its final place over the unmoved rails.
- wasm/platpic.rs `station_rows`: "held" marks stay on built stations only (Not asked for 2).
- Readers of `face & FACE_SIDES` that must read a held unbuilt station's planned sides:
  - wasm/copy.rs `ops_for` (:342): pastes `face_planned(face)` for every station, not only built ones.
  - wasm/platpic.rs `edit_platform_edges` (:294-309): `had_sides` also counts `face_plan(face) != 0`, so a held platform doesn't take the T-5024 pre-faces branch.
  - wasm/across.rs `station_pick_with` (:419-424): reads `face_planned(face) & FACE_SIDES`.
  - wasm/wedge.rs `station_islands_list` (:816): reads `face_planned(face)`, as the same file does at :560, :606 and :668.
- docs/track-and-service.md "Stations", T-4829 paragraph: "On a station still in the blueprint a change is made at once" gains "unless it would move built track".

## Readers, from a search (owner)
- `lay_blueprint_platforms` (net/spread.rs:648): wasm/platpic.rs:203, :315; wasm/stations.rs:1192.
- `note_spread_change` (net/stations.rs:1046): net/stations.rs:127, :1041.
- `covered_shift_ends` (net/spread/way.rs:328): world/ops.rs:318.
- `station_planned` (net/spread.rs:1717), now also true for held unbuilt stations:
  - Wanted for them: net/spread.rs:630; net/spread/lanes.rs:387; world/ops.rs:463, :487, :1219; world/history.rs:365, :386.
  - Built-only, unchanged: compile.rs:385; net/spread.rs:1814, :1818; world/history.rs:1045; wasm/kept.rs:274; wasm/move_plan.rs:27.
  - Check it prices once: net/store.rs:791 (`plan_row`).
- `face_blueprint` (net.rs:456): not used by the hold, so its readers are untouched (net/stations.rs:187, :334, :700, :817; wasm/stations.rs:239, :1821, among others).
- `face_plan` with laid sides 0 (net.rs:464, T-5024 uses it on pre-faces platforms): `face_valid` (net.rs:438) already allows it.
- `planned_spreads` (wasm/move_plan.rs:605): :505.
- MovePlan overlay: app clockMain.ts:726, clockSnapshot.ts:620, main.ts:456-457, map/renderer.ts:1267.

## Deletes
- Nothing goes. The comparison inside `lay_blueprint_platforms` moves into the shared helper.

## What the player will see
- **11a1 and 11b:** nothing (11b only makes the click quicker).
- **11a2:** a blueprint station whose platform goes between built tracks no longer moves those tracks.
  - The platform is drawn at its place over the rails, and the rails' new curve in blueprint blue. The hover ghost is as today.
  - Trains keep running on the old rails. At Construct the tracks move apart and the station is charged what the quote said.
  - A station that moves no built track looks and costs as today. No new player text.
  - Changelog (area track): "A blueprint station on built track leaves the rails where they are until Construct, and shows their new curve."

## Not asked for
1. A held side change or platform added on a built station shows no new rails on the map today. Should those draw their new curve too?
2. The station picture marks a built station's held platform "held until Construct". Give a blueprint station's held platforms the same mark? The build keeps its picture as now.

## Edit time, derived state, rules, goals
- **Edit time ok.** 11a2 adds one spread solve and one planned-spread check for a held station the edit touches. 11a1 makes rows only for stations the change set names, each sketching its own spread on its own pieces, not `try_with_planned_view` (that scans every node). A whole pass happens only at load.
- **Derived state:** the hold lives in the face (no new field). The page's per-station held-rails map is a cache owned by `toWorld`: replaced for each station named, dropped on empty rows, rebuilt at load.
- **Track rules:** enforces R3, R16, R78, R104. Added 0, removed 0, rewritten 0. R16's test column gains the 11a2 test.
- **Goals:** Track 1 holds, and is more true. Track 9: no new refusal; the planned-spread check gives a reason Track 9 already lists. If a click master accepts is refused, stop and report the scene.

## Production files
- 11a1 (T-7230): trainworld/sim/src/track/wasm/move_plan.rs#planned_spreads#held_rails_rows,
  trainworld/sim/src/track/wasm/move_plan_tests.rs#t7230_held_rails_rows_are_constructs_rails, trainworld/app/src/workers/clockMain.ts#buildStateSteps,
  trainworld/app/src/workers/protocolState.ts#ClockState, trainworld/app/src/workers/clockSnapshot.ts#toWorld, trainworld/app/src/game/types.ts#WorldView,
  trainworld/app/src/map/movePlan.ts#buildMovePlanDraw
- 11a2 (T-6566): trainworld/sim/src/track/world/ops.rs#apply_spread_updates, trainworld/sim/src/track/net/spread.rs#lay_blueprint_platforms#spread_split,
  trainworld/sim/src/track/net/stations.rs#note_spread_change, trainworld/sim/src/track/net/spread/way.rs#covered_shift_ends,
  trainworld/sim/src/track/wasm/platpic.rs#station_rows#edit_platform_edges, trainworld/sim/src/track/wasm/stations.rs#station_faces,
  trainworld/sim/src/track/wasm/copy.rs#ops_for, trainworld/sim/src/track/wasm/across.rs#station_pick_with, trainworld/sim/src/track/wasm/wedge.rs#station_islands_list,
  trainworld/sim/src/track/wasm/spread_tests.rs#t6566_island_on_built_double_holds_until_construct,
  trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md (R16 test column)

## Tests and done command
- **Fixture:** `straight(2, 3000.0, ..)` (wasm/tests/scenes.rs:472) with `TEMPLATE_ISLAND`, as `t6362_station_over_built_and_planned_track` (wasm/tests/blueprint_tests.rs:4) uses it. Rails compared with `snapshot_rails` and `assert_rails_kept` (wasm/offset_tests.rs:313, :391).
- **11a1, `t7230_held_rails_rows_are_constructs_rails`:** a station given held faces by one `Op::Station` in the test.
  - Its rows equal `rail_polylines_in` after `construct_all` (1 mm).
  - It is found when only its own piece is in the changed edges.
  - A station that isn't held gives empty rows.
- **11a2, `t6566_island_on_built_double_holds_until_construct`.** Island placed on the constructed double with a running line:
  1. Built rails kept (1 mm), and the built piece's record (`edge_data`) unchanged. No push on a built track, `station_planned` true.
  2. `held_rails_rows` equals the rails after `construct_all`.
  3. Twin, island placed before the double was built: the same rails after `construct_all` (1 mm).
  4. The quote equals `last_charge`, and equals the quote the tree printed before the change (it starts at master).
  5. A planned line stopping there routes as in the twin.
  6. Undo and redo give back the same `save()` bytes.
  7. A Side station is not held, and its faces are master's.
  8. Copy and paste the held station onto unbuilt track: the pasted station is laid, not held. Its picture, its pick rows and its wedge island read the planned sides.
  9. A built held station and an unbuilt held station in one spread group: the quote equals `last_charge`, with the spread charged once.
- **Stop and report** if any existing test's expected result changes. The search looked only at tests that call `construct_all()` and then place a station in the same function. It found none: those assert on built stations, which already hold (`t5066_...`, `t7197_...`).
- **Done, both:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`. 11a2 also: one game run on its own Vite, with a screenshot of the island on a built double, zoomed in.
- **Budget:** App logic + Trip figures, sim, with no benchmark. 11b's bench is the one that counts: her North America save, a station click on a trunk against open ground, in the same session.
- **Overlap:** t6806 (station build speed) is live on the station path, so launch after it lands. t6479 edits protocolState.ts, so 11a1 waits for it.

## Estimate and builder
- Gemini Neon. Neon minutes aren't in notes/agent-tokens.jsonl, so these are scaled from the nearest Astra runs (T-6710: 44 min, +412/-127; T-6564: 52 min, +271/-79).
- 11a1 about 50 min. 11a2 about 75 min. 11b: a 60-minute plan, then about 100 + 90 min.

VERDICT: simplest
edit time ok
derived state: the page's per-station held-rails cache, replaced from each change set
visible: 11a2 only, a held platform over unmoved rails with their new curve in blueprint blue

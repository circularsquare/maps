# T-8408 plan: crossing marks and cable towers follow a waiting move

Written 2026-12-31 against master 26f0193e1. Read only: nothing here was run. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`.

## Decided 12-31 (orchestrator): the short version, this overrides everything below

The check (T-8408-check.md) says hiding the towers is nearly as good for what a player sees, at 10 minutes against 60. So only this is built: **`cable_towers` leaves out the
towers of planned cable that waits to move**, with the same test the crossings use (`waits_to_move` / `crosses_unseen`), so no tower stands where no cable is drawn. A tower shared
with a cable that stays, stays. No towers at the new place before Construct; built cable keeps its own until Construct. Nothing else of "Changes" is built, the crossing marks stay
as they are, and the page doesn't change. One step in an existing test of move_plan_tests.rs. R118 in docs/track-rules.md stays true or gets the one word it needs.

## Is it still there, and would a player see it
- **Towers: yes.** `cable_towers` (wasm/snapshot.rs) reads today's network and never asks about a move. Planned cable joined to a cable whose end is being moved is drawn at its new place, and its towers stay at the old one, where the map shows no cable. A built cable's planned move shows no towers at the new place.
- **Crossings: half of it.** Marks of planned track that waits to move are already hidden at the old place (`crosses_unseen`, since T-7546, 12-26), so "still stand where the track was" is no longer true for them. What is missing is the mark at the new place. Planned track that is only pushed aside by another's move, not moved itself, keeps its mark at the old place, a few metres off.
- **Who sees it:** towers, anyone moving a cable. Crossing marks of planned track, only while placing track (they are drawn then alone, T-5245).
- A built piece keeps its marks at the old place until Construct: it is still drawn there and trains run on it. That is right and stays.

By reading, not seen in play. Rare and small. P4 is right.

## Simplest model and invariant
**While a move waits, a mark or a tower stands where its track is drawn: today's place for built track, Construct's for the rest.**

- `move_plan_rows` (wasm/move_plan.rs) already lays the network as Construct would, once, and reads rails, lines and boxes there (`in_move_layout`). It reads marks and towers in the same visit and sends the two lists whole: today's for what stays, Construct's for what lies elsewhere.
- The worker uses the plan's lists in place of `inactive_crossings_info` and `cable_towers` when there is a plan. The page doesn't change.
- `crosses_unseen` leaves the inactive marks and the diamonds: hiding was the stand-in for not knowing the new place. If Construct's layout can't be laid, `move_plan_rows` is empty, the map draws the planned track at today's place, and the marks now follow it there too.

Why nothing simpler: calling `in_move_layout` from each of the two reads lays the network two more times per edit. Hiding the towers as the crossings are hidden (10 minutes) takes the wrong ones away but shows none where they will be, which is the goal's half.

## Changes
1. **wasm/snapshot.rs, `cable_towers`**: its body becomes a function of a network and a test for pieces; the public read calls it with every piece. A tower at a node where pieces meet counts as belonging to all of them: it is in today's list if one of them stays, and in Construct's if one of them moved.
2. **wasm/kept.rs, `inactive_crossings`**: its loop becomes a function of a network, a test for a pair of pieces, and the edges in use, without `crosses_unseen`. The public read calls it with every pair. `crossings` (marks of track in use, and bad crossings) stays as it is.
3. **capacity.rs, `append_diamond_crossings_where`**: takes the same test for a pair instead of `crosses_unseen`.
4. **wasm/move_plan.rs, `move_plan_rows`**
   - Inside the visit: the flat marks and towers of `moved.pieces`, with built 0 (they are planned), nothing counted as in use.
   - After it: today's lists without those that belong only to unbuilt pieces in `moved.pieces`. A row of Construct's at the same place as one of today's is left out (the tolerance `append_diamond_crossings_where` has), so a piece moved at one end has no double marks at the other.
   - Two more parts, each a length and its rows, after the waiting lines and before the stations' boxes, which run to the end of the buffer. Update the doc comment.
5. **app/src/map/movePlan.ts, `parseMovePlan`** and **app/src/game/types.ts, `MovePlanView`**: the two lists.
6. **app/src/workers/clockMain.ts**: `readPlan` keeps the two lists beside `planned`; the state read takes them in place of the two calls when they are there.
7. **docs/track-and-service.md**, the paragraph on planned moves (T-7546): "Rail lines that wait for Construct, and their stops" gains flat crossing marks and cable towers.

Bad crossings need nothing: Construct's layout with one is refused, so it never gives any.
Stops and waypoints: neither has a mark here. Trains, prices and the save are untouched.

## Readers, from a search
- `crosses_unseen`: capacity.rs:837, wasm/kept.rs:1625, wasm/kept.rs:1649; owner net/move_plan.rs:453. One is left after this (kept.rs `crossings`, for bad crossings).
- `inactive_crossings_info`: app/src/workers/clockMain.ts:830; wasm/move_plan_tests.rs:872, :879.
- `cable_towers`: app/src/workers/clockMain.ts:870; wasm/tests/fleet_tests.rs:561, :574, :663, :746, :753, :762.
- `append_inactive_diamond_crossings`: wasm/kept.rs:1658.
- `move_plan_rows`: app/src/workers/clockMain.ts:400; wasm/move_plan_tests.rs:195 (`waiting_move_rows`), :1281, :2209, :2247.
- `parseMovePlan`: app/src/workers/clockMain.ts `readPlan`; app/src/map/clickMap.test.ts:117 (hand-written rows, which need two empty parts).
- Drawing, unchanged: app/src/map/networkMarks.ts, `s.crossings` and `s.towers`.

## Deletes
- `crosses_unseen` in `inactive_crossings` and in the diamonds.
- No second model: today's reads are the same functions with every piece let through.

## What the player will see
While a move of a cable waits, planned towers stand along the cable's planned place, and none stand where no cable is drawn. With a track tool in hand, the X of a flat crossing on moved planned track shows where the track will cross.

## Not asked for
Nothing.

## Edit time and derived state
- One more pass over the crossings, crossover diamonds and cables per plan read, only while a move waits. The state already does the same pass once per read, and `readPlan` runs once per edit. No loop over stops, pairs or lines, and no second layout.
- Check: `node trainworld/checks/edit-work.mjs <tree> --saves typical`, against master in the same run.
- Derived state: none stored in the sim. The worker's two lists are set and cleared with `planRows`.

## Tests and done
No new test function (the count of tests no rule names may not rise). In wasm/move_plan_tests.rs:
- `waiting_move_rows` reads the two new parts.
- `t7546_an_edit_that_ends_a_move_is_a_discard`: its line "no sign where the map has no track" now reads the plan's list, which has no mark at the old place. **An expected reading that changes, approved here.** After the discard the mark is back at the old place, as now.
- `t7546_a_branch_follows_its_moved_track` calls one more helper, beside its `waiting_*` ones: a built cable with a planned cable on from its end, the shared end moved. The plan's towers are those `cable_towers` gives after Construct all, apart from the built flag and the built cable's own old ones. The same helper, for planned track pushed aside across other track (the scene in `waiting_line_beside_move`): one mark, at Construct's place.
- A cable scene to copy: wasm/tests/fleet_tests.rs `t7883_cabins_go_round_at_both_ends`. If the move doesn't wait for Construct in 2 runs, stop and report the shape you need.
- `cable_towers` and `inactive_crossings_info` without a move: today's tests in fleet_tests.rs and diamond_tests.rs, unchanged.
- app/src/map/clickMap.test.ts: the hand-written rows gain the two empty parts.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/map/clickMap.test.ts`, `node trainworld/checks/gates.mjs --change fix`, one game run with a screenshot of a cable's end moved and waiting. Budget row: Trip figures, sim, without `--full` (no route or capacity changes: capacity.rs is touched only in its marks).

Changelog: one item, area `track`, `--fix`: "fixed a cable's towers staying behind while its planned move waits".

## Order
- **Waits for T-8494 landing 2** (tree t8494b): it has changes in wasm/kept.rs, wasm/snapshot.rs and wasm/move_plan_tests.rs, and lists wasm/move_plan.rs.
- **T-8498**: no code file in common. It edits another part of docs/track-and-service.md, so land after it, but building needn't wait.
- **T-8473** (tree t8473c, landing 3): nothing in common.
- Tree t8203b changes wasm/tests/fleet_tests.rs, which this only reads.

## Production files

- trainworld/sim/src/track/wasm/snapshot.rs#cable_towers
- trainworld/sim/src/track/wasm/move_plan_tests.rs#*

## Estimate and builder
About 60 minutes, `sim` (Gemini Neon). The last landing on the same rows, T-8183 part 2 (bf4336d7f), was +483 -238 lines and also built the layout; this is about 120 lines.
Track rules: none added, none changed. R118 ("Planned track, stations and lines are drawn where Construct will lay them") already says it. Goals: none further away.

VERDICT: simplest

## From the check (12-31, notes/T-8408-check.md, PASS WITH FIXES)
All its fixes are taken: the builder reads the check's section 6 beside this plan, and where they differ the check wins.

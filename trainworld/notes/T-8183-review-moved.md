I read the code only and ran nothing. The model is right: one dry Construct, and one rule in the sim for which lines wait. The faults are in what the dry Construct hands the page.

**Faults**
1. **Moved built track with a planned branch partway along it is drawn only as far as the joint.**
   - Cause: `shown_after` (`world/reroute.rs:171`) passes `rerouted` = true, so `apply_host_edit` (`world/ops.rs:609-613, 643`) cuts the host at its planned joints. The old view (`sketch_followed`) kept hosts whole. The host's id then means the first part, and the rest gets a spare id that the page doesn't know.
   - `move_plan.rs:677-694` packs only the first part, and `app/src/map/movePlan.ts:236` skips the unknown id.
   - *Player sees:* drag built track that has a planned branch, with or without a line. The blueprint of the move stops at the joint. The track tool (`clickMap.ts:118-125`) can't snap past it, and platform buttons beyond it sit at the joint (`stopMarkers.ts:805`).
   - The reverse also happens. If a waiting line's branch leaves a host that did **not** move, building the branch cuts that host (`ops.rs:604-606`). `rails_elsewhere` (`polylines.rs:1115`) finds it shorter and sends it as moved, so blueprint is painted over unmoved built track. The line there counts as blueprint too, and goes when blueprints are hidden.
   - The tests miss it: `waiting_branch_drawing` joins at a track end, and `planned_joint` still reads the old view.
   - *Mend:* keep hosts whole in the dry run, as the other planned views do, rather than mapping ids back. Check that a line still routes from a whole host onto a built branch. Test a partway joint, on a moved and an unmoved host.
2. **A broken line on finished track counts as waiting.** `edit_from` returns `running: false` for any broken line (`net/paths.rs:314`), so `rail_line_waits` (`:278`) says yes if it still has a path, though Construct may have nothing to build for it. With no path it says no. *Player sees:* while mending that line, its stops jump to the moved place, or vanish with blueprints hidden. *Mend:* ask whether its track and stops are built, whatever the broken flag says.
3. **`lines_over` runs again for every waiting line** (`move_plan.rs:711`). Each call walks all stored returns (0.3 ms on the big save, by the plan's count), so 100 waiting lines add about 30 ms to every edit. *Mend:* call it once before the filter.

**Your questions**
1. **Side effects: none found.** A refused batch undoes itself (`ops.rs:212-217`). Later failures are collected, and `roll_back` restores the track and broken flags. `held` is put back. Nothing touches history, prices, services or saves, and spare ids are freed. `in_tried_layout` lost its restore on panic, which matters only if a panic is survived.
2. **Cost: not measured, and I can't give an honest figure in ms.**
   - *Per hover:* one apply and one roll-back of all moves and the parts of waiting lines over them, a held-push solve, and a route check of every line on that track, running ones too. Some lines are searched again.
   - *Growth:* roughly with moved pieces plus the lines on them. Fixed passes over all lines (`Frozen::capture`) come on top. Twenty moves cost about the sum of twenty, even when the hovered line is near none of them.
   - It starts after the hover's last pause point, so the half-second limit doesn't cover it. Only the route searches can be called off.
   - *Cache:* none in the sim, so nothing goes stale. The worker keeps the rows per edit (`clockMain.ts:396`).
   - The plan's 100 ms limit was set for a cheaper sketch. Count one hover on the big save with twenty moves before landing.
3. **Cases.** Fine: two lines sharing a piece (both are built), running lines (never in the list), buses and ferries (left out), loops and one way track (Construct's own routing). A line waiting for another reason also takes the moved layout, which is right.
   - *A move that can't be built:* ordinary refusals are ignored, as intended. If the batch itself fails, such as a joint left on a ramp by an old save, `move_plan_rows` returns nothing (`:723`) and **every** move vanishes from the map. The old view didn't cut there. The mend for fault 1 should remove this case.
   - *Hidden blueprints:* a moved built station has no stop marker while a waiting line is edited. That follows the rule.
4. **Page and sim: no lasting disagreement.** The list travels with the move rows in each patch and state, undo included. Between a click and its answer the page shows the old list with the old boxes, which agree with each other.
5. **Not needed:** nothing large. `rails_elsewhere` earns its place, since `der.rails` includes pieces that didn't move.

VERDICT: FIX 3

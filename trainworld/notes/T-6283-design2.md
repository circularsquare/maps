I couldn't save the file. Write is disabled in this session and the session is read-only, so `trainworld/notes/T-6283-design2.md` does not exist yet. The full design is below for the orchestrator to save there unchanged. I ran nothing: every count comes from reading the code and every time is either measured, worked out from measured rates, or marked as a guess.

# T-6283 design round 2: the line re-orders live on every stop edit

## The model, first

**Matrix, then order, then route.** Route planners order a set of stops this way (OSRM's `trip` service, Google's "optimize waypoints", VROOM). They work out the travel time between every pair of stops once and keep it in a table. They search for the best order on that table, and only the winner gets a full route.

- **Hop table.** While a normal line is being edited, the sim keeps a table of the quickest running time between each pair of the line's stations.
  - There is one entry for each platform end a train can leave or arrive by. A turn at a stop costs the line's turnaround, as in the router.
  - Each station gets one search over existing track, using the router's own running times. The search stops once it has reached that station's 8 nearest stations on the line.
  - The table is only a memo: it is thrown away whenever track changes.
- **Order solve.** On every stop edit (add, remove, the hover's dry run, Sort stops), the sim puts the whole set of stations in order on the table.
  - It starts from the farthest-apart pair and adds stations by farthest insertion.
  - It then moves single stations and reverses stretches until no move helps.
  - The result depends only on the set of stations, not on the click order. It takes about a millisecond.
- **Router short list.** The one router prices four orders: the table's best 3, plus the old order with the new station at its best place on the table.
  - The quickest by the router wins. A tie keeps the old order.
  - If none of the four routes, the click falls back to today's search (every slot priced by the router, new crossovers included). Nothing that works today gets refused.

**Invariant.** After every stop edit on a normal open line that wasn't ordered manually, the order is the router-quickest of the table's best orders for the current set of stations. Clicking the same stations in any order gives the same line on the test layouts.

**Cost.** Two landings, about 4 hours of one Astra agent.
- On NYC line 1 (49 stops), natively, a click takes 0.20 s today. The new click is guessed at 0.02-0.06 s, plus about 0.05-0.1 s once per edit to build the table.
- No app change beyond design 1's Sort fix.

**Why not the others.** The 49-stop figures below are native. They are worked out from the measured 3.4 ms to route the whole line once, which grows by about 0.07 ms per stop.

| Option | Click and hover cost | Live? | Verdict |
|---|---|---|---|
| A. Sort after every click | +2.99 s (measured), 15x | yes | out |
| B. Insert, then move every stop once (router-priced) | about 2,450 routings, about 8 s | yes | out: slower than Sort |
| B, but only the new stop's 3 neighbours | +70-140 ms | no: click order still decides | out |
| C. Background Sort after the click lands | click unchanged; line jumps 3 s later (browser 4-6 s, guessed) | the hover shows only the insertion | out: needs an interruptible Sort, a merged undo step, and trips calculated twice |
| T-6322's bound on the router's slot search | 10-20% saved (survey's guess) | no | not enough |
| **D. Hop table, order solve, router on the short list** | **0.02-0.06 s (guessed)** | **yes, hover included** | **pick** |
| E. The router itself rebuilt from cached hops (exact) | same as D | yes | later, if D's fallback fires often; it rewrites net/cycle.rs, which is T-6299's file |

**Why Sort needs 1,319 routings** (counted from code):
- Sort adds back 48 stations one at a time. The k-th one tries k+1 places, and each try routes the whole part-built line: 48 × 49 / 2 + 48 = 1,224 tries.
- Retries of stations that couldn't be placed yet, plus crossover proposals, bring that to the measured 1,319.
- A click tries 50 places plus a platform-picking step, which matches the measured 56-58.
- So the same hop (station 10 to 11, say) is routed again in almost every later try. The table works out each hop once. A bound or a different search order still routes whole lines and keeps that waste.

**Simplicity: on the edge.** The table is a second travel-time estimate beside the router.
- It stays safe because it never produces a stored number. The line, its path and its cost all still come from the router, so R21 is unchanged.
- A stale or wrong table can only pick a slower order. It can never break a line.
- The fallback exists only because the table leaves out what only the router knows: new crossovers, waypoints and platform picks.
- Option E would remove both the second estimate and the fallback. If the fallback fires on ordinary lines, E is the next step, not more fixes to the table.

## 1. For Anita

- **Clicking a station** on a normal line puts all the line's stations in the quickest order the game finds, every time. The panel's list can reshuffle, not just gain a row. Clicking the same stations in another order gives the same line.
- **Hovering** a station previews the whole line as it would run after that click, including stops that would move. It does the same work as the click, so the preview is exactly what the click does.
- **Taking a stop off** puts the rest in the quickest order again.
- **Undo** is one step per click and puts back the line exactly as it was, order included.
- **Finish** does nothing extra, because the line is already in order.
- **A dragged order** is kept. A click then puts the new station in its quickest place without moving the others, as now. Sort stops hands the order back to the game, and it becomes nearly instant on long lines.
- **Exact lines, loops, buses and ferries** don't change.
- **Old saves** keep each line's order when the game loads. The first stop edit on a line may reorder all of it.
- **A rare miss:** an order that is only quickest with a new crossover might not be found.

Speed, native. The browser is somewhat slower, and about 0.5 s of a click's wait on NYC is drawing, which doesn't change.

| | 49 stops, now (measured) | 49 stops, new (guessed) | 15 stops, now (worked out from the measured rate) | 15 stops, new (guessed) |
|---|---|---|---|---|
| Hover | 0.16 s | 0.02-0.06 s; first hover of an edit 0.07-0.15 s | about 0.02 s | about 0.01 s |
| Click | 0.20 s | 0.02-0.06 s | about 0.025 s | about 0.01 s |
| Sort stops | 2.99 s | about 0.02 s | about 0.08 s | about 0.01 s |

- **R75** ("adding a stop moves no other stop to the other trip", which she approved 12-12) belonged to the old "keep my click order" goal, so it goes.
- **The players' bad routes** (about 100 km past the end, going around the loop again, a station listed twice) still need Noyaxae's and weik's saves. They stay their own task, as in design 1.

## 2. Rule rows (docs/track-rules.md), exact text

- **Principle, lines 32-33.** New: "On a normal line a partway reversal is priced like any other turn and taken when it is quickest. On a normal line the stop order is the game's unless the player dragged it (R77)."
  - Plain: on a normal line the game decides the order, unless you dragged it.
- **Part A, D4 paragraph.** New: "In NIMBY Rails and Transport Fever 2 a clicked stop goes where the player puts it in the list; here every stop edit on a normal line puts all its stops in the quickest order found (R77, Anita 2026-12-12), and on other lines a clicked stop goes in the quickest slot."
- **D4 row.** New: "On an exact, looped or manually ordered line, a clicked stop takes the quickest slot and platform, each priced; ties go last, then closest, then run 0." (27 words)
  - Plain: where the order is yours, or the track fixes it, a click still finds the best place for the new station only.
- **R47.** New: "A stop order the player drags is kept, and the line stays manually ordered until Sort stops." Check: `t5684_stop_edits_keep_the_order_given`, moved to a dragged line.
  - Plain: drag the stops into an order and the game leaves it alone.
- **R51.** New: "Sort stops puts the line's stations in the quickest order found, as a stop edit does, and ends manual order."
  - Plain: Sort stops hands the order back to the game.
- **R77 (new rule).** "After each stop edit on a normal open line, the stops take the quickest order found for that set of stations; a tie keeps the old order." (25 words)
  - Code: `wasm/order_table.rs` (`HopTable`, `solve`), `wasm/platforms.rs` `plan_click`, `wasm/lines.rs` `removal_runs`.
  - Check: `route_tests.rs` `t6283_click_order_does_not_change_the_line`.
  - Plain: each click puts the whole line in the best order the game finds for those stations, whatever order you clicked them in.
- **R75:** deleted.
- **Unchanged:**
  - R21: the router still prices and stores every line.
  - R49: a shift-clicked one-way stop stays in its run.
  - R50 and E23: which run serves a one-way station is still decided by price.
  - D1: orders on the short list still get crossover proposals.
  - E9, R53 and R71.
- **Precedence:** R77 is level 3. A drag, a picked platform and a shift-click are level 1 and win.
- **Elsewhere:**
  - track-and-service.md: the sentences on Sort stops and one-way stations (~1594-1599).
  - ui-building.md: the Edit stops paragraph (~1214).
  - DECISIONS.md: "stops on a loop keep the clicked order (T-6283)" becomes "a normal line takes the quickest order of its stations on every edit (T-6283)". Add a short entry on the table being a ranking only; what it can get wrong is a missed order that needs a new crossover.

## 3. Build

**Kept from design 1:**
- The `city_loop` and `city_lap` fixture from the t6283 tree.
- The teardrop travel-order test, which now checks the new Sort. The tree's `first` map isn't copied, because the solve already lists stations in the order the line runs them.
- Dropping the tree's append mode, kept trips and R75.
- Neon fixes 1, 4 and 5. Fixes 2 and 3 (the Finish trigger and `editingStart`) go, since Finish does nothing now.

Start fresh from master, copy the fixture hunk from the tree with `git diff`, then discard t6283 through `checks/agent-tree.mjs`.

**Landing 1: the table, used by Sort stops** (Astra, sim only, about 150 min)
- New `wasm/order_table.rs`:
  - The table and its searches. They share the router's per-piece running time function (never a copy) and its rules for track direction and moves. New crossovers are not included.
  - The solve, as described in the model. A move is only tried next to one of a station's 8 nearest stations, and each move is scored in constant time.
- The table is cached on `TrackApi` and cleared by any op that changes track, and by undo or redo of one.
- `sort_stops` routes the short list, keeps the old order unless the router finds a quicker one, and returns `self.noop()` when nothing changed. The old replay is deleted.
- `clockEdits.ts`: the noop handling for sortStops.
- Tests: the fixture, the teardrop test, and existing Sort tests keeping their expected results. The scan-test "sort" budget resets by the file's own rule.
- Changelog item: "Sort stops is much faster on long lines."
- Still guessed after landing 1: players see only a faster Sort, and clicks still depend on click order. The click's speed is bounded by the measured table build on NYC line 1.

**Landing 2: clicks, hovers and removals use it** (Astra, about 90 min)
- `plan_click` step 3 (simple mode, open line, not manually ordered): `bases` become the short list instead of `slot_orders`, falling back to `slot_orders` when `choose_runs` finds nothing. `best_runs` gets the same change.
- `removal_runs` uses the solved order of the remaining stations, or the old order where that is quicker.
- The hover needs no change, since `click_path` dry-runs `toggle_stop`.
- Tests:
  - New `t6283_click_order_does_not_change_the_line`: on both city_loop shapes, three click orders give the same order, the same cost within 0.001 s, and `city_lap` true.
  - `t5685_click_path_is_the_commit` passes unchanged.
- The only test changes allowed by design:
  - the scan-test assertion "stop hover must price every slot" becomes a budget on the new count;
  - `t5684` moves to a dragged line;
  - D4 tests on normal open lines whose slot moves because the line now reorders.
- Docs as in section 2. Changelog item: "On a normal line, each stop you add or remove puts the line in the quickest order the game finds, so the order you click stations in no longer matters. A line whose stops you dragged keeps its order." No in-game strings are added or changed.
- Test budget: the "Edit speed" row (typecheck, one game run, and one edit_bench NYC run by the orchestrator's builder), plus `agent_cargo.py test --full`. Done: `agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`.
- Still guessed after landing 2: browser timing until the edit_bench run, and lines with hundreds of stops (no save timed).

**Stop rules**
1. In landing 1, the new Sort is more than 0.001 s slower than the old Sort on NYC line 1 or on any existing Sort test. Check this with one scratch comparison before deleting the replay.
2. Table build plus solve on NYC line 1 takes more than 0.20 s natively.
3. Any test outside the changed-by-design list changes its expected result: stop and ask.
4. The fallback fires on NYC line 1's hover or click: report it, since that points at option E.
5. The table needs router internals beyond the shared time function: stop (net/cycle.rs is T-6299's).
6. The teardrop lists L3 before L1, or `city_lap` is false: stop and report the trace.
7. Don't make fixtures for the bad routes here: they need the players' saves.

**Estimate.** About 4 hours of one Astra agent across the two landings, scaled from T-5686 (85 min) and T-6073 (109 min).

## 4. Questions for Anita

Ask Anita: a click will no longer have the router price every slot. It prices the table's best few orders and falls back to every slot only when none of them runs, so rarely it may miss an order that is only quickest with a new crossover. Is that OK? My pick: yes. It is the only way to get live re-ordering at this speed, and it is the same trade T-6322 is waiting on her for.

Ask Anita: should removing a stop also re-order the rest? My pick: yes, so the order always depends only on the set of stations.

Ask Anita: drop R75, which she approved under the old goal? My pick: drop it.

Design round: PASS (design complete; the file could not be written because Write is disabled in this session)

VERDICT: on a normal open line the order is decided by the set of stations alone: a per-edit hop table between the line's stations, an order solve on it at every click and hover, and the one router picking among the best few orders (falling back to today's every-slot search), so clicks get faster than now and Sort becomes nearly instant; on the edge only because it keeps a second travel-time estimate beside the router.

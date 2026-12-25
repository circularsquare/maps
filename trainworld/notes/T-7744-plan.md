# T-7744 plan: loops get a floor too, and a lap's banned track is found without comparing every pair

**Calls made mid-build, 12-25 (orchestrator):** (1) A loop's floor comes from the same filled-in runs its price uses, not from the stop order: this replaces step 3 and the check's fixes 2a and 2b, which could give a floor above the price. (2) The task lands with 56 to 70% less work on the typical save's loops and 31% on the big save's line 28. What is left there is the search that asks whether the loop opens; that is T-7811, so "within a few seconds" on line 28 is not this landing's goal any more. (3) wasm/platforms.rs is changed too, since the runs are known there.

**At the top**
- One small landing. Rule rows: 0 added, 0 removed, 0 reworded. Goals: no refusal or rollback added, none gets further away. No in-game strings. No question for Anita.
- **The task's guess is half right.** Loops have no floor and every place is priced in full. But on the 63-stop loop 82 of the 117 G are in one function, `mirror_of`, and no estimate touches that.
- **The waypoint hover gets the floor only in T-7727 B**, which moves waypoints into `price_slots`. `via_slot` skips no place on any line today. This landing alone takes the 63-stop loop from 117 G to
  about 35 and leaves the 51-stop loop's waypoint hover at 285. Loop **stop** hovers get the floor at once.

## 1. The cause, counted
Big save, WASM instructions in billions (G), master's build. T-7735's build gives 117.6 for the first and the same answers.

| Hover | Total G | `mirror_of` | Route searches | Estimates (`build_aims`) |
|---|---|---|---|---|
| Waypoint, line 272 (63 stops) | 117.0 | 82.3 (126 calls) | 29.6 | 3.8 |
| Waypoint, line 28 (51 stops; T-7735's build) | 285.1 | 0.4 | 280.4 | 3.3 |
| Stop, line 28, station 254 | 66.6 | 0.1 | most of 64.9 | not counted alone |

**By place, line 272**: 124 places, 62 in each lap.
- The 62 in lap 0 cost 114 G. On that lap the train would have to pass the waypoint the other way, so 61 of them find a huge detour: 5,917 path entries, 137,570 s a lap against 2,255 s. Each costs 1.86 G:
  0.25 for each lap's search and **1.35 in `mirror_of`**, which compares every stretch of the lap with every other (5,917 squared). The other finds no way (0.1 G).
- The 62 in lap 1 cost about 0.05 G each, 97 entries a lap. One of them wins, at 4,510.4 s.

**By place, line 28**: 100 places. 24 on lap 0 cost 6 to 16 G each, 265 of the 285 G. Nearly all of them have no way at all, and the search finds that out before any place has set a bound. The winner is on lap 1: 4,275.7 s, 0.05 G.

**Would a floor cure it?** `build_aims` already works out a floor for each lap, and `Pass::new` throws it away. Adding up the two laps' floors, as logged (where lap 0 found no way, lap 1's plain floor was added):
- Line 272: 4 of 124 places have a floor of 4,510.4 s or less, the winner's price. They cost 2.1 G today, 0.7 without `mirror_of`.
- Line 28: 2 of 100 places have a floor of 4,275.7 s or less, the winner's price. They cost 6.9 G, nearly all in one place with no way.
- The stop hover on line 28: at least 39 of its 66.6 G go to places whose two laps can't come under the winner. Another 25 G I couldn't read from the log.

So yes: one floor rule for open lines and loops, plus the `mirror_of` fix.

## 2. The model
**Invariant: every line has a floor, the sum over the trips the game searches for it: one for an open line's round trip, one for each lap of a loop.**

- A loop's price is lap 0 plus lap 1 (`route_cycle_search`), or lap 0 alone where the line is set One way. Both laps are of one kind, circle or balloon. So its floor is, for each kind the line may be
  (`first_laps` lists them), the sum of the laps' floors, and then the lower kind. A kind with no way counts for nothing; no kind at all gives no floor, as today.
- It is never above the price: each lap's floor is the one its own search is steered by. What lap 1 may not run (`mirror_of`) only makes it dearer, and new crossovers are already free in the estimate.
- Nothing simpler works. The `mirror_of` fix alone leaves line 28 at 285 G. Pricing the likeliest place first gives a bound early, but each lap 0 is then still searched up to the whole trip's price.
- `mirror_of` gives the same bans. It asks "does the lap run this stretch the other way?" from a table by end nodes, and "is this piece in a crossover the lap uses?" from a table by piece.

## 3. The places that change (paths under `trainworld/sim/src/track/`)
1. **`net/cycle.rs` `Pass::new` and `net/aims.rs` `cycle_floor`** hold the same opening twice: list the layers, check the first stop, `stretch_lends`, `build_aims`. It becomes one function for one trip (an
   open line's, or one lap as a circle or a balloon) that returns the layers, the aims and the floor. Both call it.
2. **`cycle_floor`**: the two `None`s for loops go. It adds up the trips as in section 2. The split into laps that `route_cycle_search` makes (`lap`) and `first_laps` make becomes one helper they all use.
3. **`net/aims.rs` `order_floor`**: takes closed orders. A loop set both ways gets its order and the reverse. One set One way gets the order alone, and keeps its one-direction stations, since every stop is in lap 0
   there (`autofill_in`). If leaving stops out leaves fewer than 3 entries, no floor.
4. **`wasm/stop_places.rs`**: `both_ways` asks both runs, and a loop set One way has only one, so it would leave out every stop. It asks the runs the line makes (`made`).
5. **`net/cycle.rs` `mirror_of`**: the two tables.
6. **`net/cycle.rs` `route_cycle_in`**, test builds only: under `Bound::Check`, every cycle found costs no less than `cycle_floor` of its input. This checks the whole suite, waypoints on loops included, before B uses it.

`price_slots`, `via_slot` and `build_aims` don't change.
**Readers** (grep, non-test): `cycle_floor` net/aims.rs:296, wasm/platforms.rs:969. `order_floor` wasm/stop_places.rs:39. `first_laps` net/cycle.rs:1455. `append_layers` net/aims.rs:271, net/cycle.rs:813. `build_aims`
net/aims.rs:280, net/cycle.rs:824. `mirror_of` net/cycle.rs:1584, wasm/turns.rs:423. Owner of floors after this: `net/aims.rs`.
## Deletes
The second copy of the layer and estimate setup in `cycle_floor`; the loop exceptions in `cycle_floor` and `order_floor`; the pair-by-pair scans in `mirror_of`.

## 4. What the player will see
Pointing at a station with a long loop picked answers sooner, and so does pointing at a loop's own track for a waypoint where the other lap would need a long detour. Routes and clicks are the same.
## 5. Edit time
- After this: line 272's waypoint hover about 35 G of 117. Line 28's stop hover well under half of 66.6.
- After B: line 272 about 1 to 5 G and line 28 about 7 to 11, on existing track (the places left, plus at most 4 G of floors). B also prices those few places with new crossovers, which isn't counted.
- Added work: two to four trip estimates a place on a loop, about 0.015 G each and shared between places (`HopBounds::scoped`). Open lines: none. Derived state: none.
## 6. Order
**T-7735, T-7724, T-7744, T-7727 B.** After T-7735 for its waypoint estimate, after T-7724 because both edit `order_floor`. It is a landing of its own: T-7724 is about one-direction stations, and a floor that is wrong is
easier to find with one change at a time. **B needs it**: with no floor for loops, B's own stop rule on `loop-waypoint` would fail. In T-7727's plan, section 3 step 1, "Loops have no floor, so this is what helps them" is then out of
date. B should also count `28:via`: `edit-work.mjs` only takes the loop with the most stops (272), and line 28 costs 2.4 times as much.
## Production files
- `trainworld/sim/src/track/net/aims.rs#cycle_floor#order_floor`
- `trainworld/sim/src/track/net/cycle.rs#Pass::new#first_laps#route_cycle_search#route_cycle_in#mirror_of`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_bound_drops_no_winner`
## 7. Tests
No new test name, so no rule row. `t7618_a_bound_drops_no_winner` (already in D4) gets loops: `scenes::double_ring` with a line A, B, D, A and a click on C, set both ways and set One way, and the balloon of
`wasm/balloon_tests.rs` `end_loop`. The runs are the same with the bound on, off and checked, and every place has a floor over 0 and not over its price. `t7326_mirror_shares_only_the_crossover` and
`t7326_loop_keeps_off_its_first_lap` (D3) pass unchanged. No existing expected result may change. If the check of step 6 fails and two tries don't find the cause, stop and report the shape.

**Done**, from the tree's root:
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `node trainworld/checks/track-rules.mjs`
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree>`: `loop-waypoint` under half of master, no other step higher.
- **The orchestrator, at landing**, in `artifacts/trainworld/scratch/t7724/`: `node many.mjs big 272:via,28:254 <master's app/src/wasm/track> <the tree's app/src/wasm/track>`. It must end in "same answers". About 3 minutes, 1 core.

Changelog: one item (pointing at a station with a long loop picked is quicker). Estimate: about 50 min. Builder: Claude Opus, since a floor that is too high loses the right place silently.

VERDICT: simplest

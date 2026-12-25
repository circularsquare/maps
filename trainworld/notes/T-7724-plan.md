# T-7724 plan: a place for a stop is worked out only while it can still win

**Settled while building (12-24):** way 1 (one direction stops at the station, the other at its partner) counts for one-way stations only; a station with
a platform on one of two paired tracks uses way 2 (the other direction may pass), since `autofill_in` can stop one run there alone. The "only the winner
is filled in" test moves to the one-way scene. A floor one dwell too high at a left-out turning stop is a known edge. The big save's edit-work run is skipped.

**At the top**
- One small landing. Rule rows: 0 added, 0 removed, 0 reworded. Goals: no refusal or rollback added, none gets further away. No in-game strings. No question for Anita.
- The task's Context is wrong in two places. Line 50 has no one-way stop. The **clicked station** (4991) has a platform for one direction only; its complex is 4991 and 4992, one for each direction.
  And the save is Connor's Boston save (day 1287, bug report 1585459668912832625-1), not the "big" save, so `edit-work.mjs` never runs this hover.

## 1. The cause, counted
Master's build of 12-24 17:39, one hover (`click_path`), WASM instructions in billions (G). 353 G is about 43 s.

| Part | G | Runs |
|---|---|---|
| Finding out which direction serves the stop (`autofill_in`), for each place | 239 | 44 places, 132 trips (88 of them trials with the stop in one direction) |
| Pricing on existing track | 42 | 57 (about 36 G is 11 places routed again without a bound, from T-7618) |
| Pricing with new crossovers | 70 | 57 |
| Floors of all places, and the dry click after the pick | 2.4 | 46 and 1 |

- `price_slots` skips a place whose floor is over the best price. The floor comes from `order_floor`, which **leaves a one-direction station out of both directions**. So all 44
  places between two stops get the same floor, 2,188 s: the line without the new stop. None can be skipped, and all are tried first.
- The place that wins, the new stop as the line's end, has a floor of 3,648 s and a price of 4,456.6 s. It is tried **last**.
- Each place tried is filled in first, with up to three whole trips and no bound (without the stop, with it on the way out, with it on the way back).
- None of the 44 can win. In a plain click a train stops at 4991 one way and at 4992 the other, so both directions make the detour. With both counted, the game's own
  `cycle_floor` gives 4,526 to 7,841 s for them, all over 4,456.6.
- **Measured, not guessed**: a click on the station's platform button (`plan_click`) computes floors from the filled-in runs. There the game priced one place, the winner: 1.5 G.
  But it had filled in every place before that (290 of its 306 G), so it has the same fault.
- Counting the stop in one direction only is not enough: those floors are 3,357 to 5,042 s, and about 28 of the 44 stay under 4,456.6.

T-7735's estimate does not help: neither `order_floor` nor the trials in `autofill_in` pass any waypoints. `build_aims` needs no change: `cycle_floor` only has to be given the runs the place will have.

## 2. The model
**Invariant: a place's floor counts the new stop in every direction that will stop for it, and a place is filled in only while its floor is under the best price.**

A new stop whose platform serves one direction gets its floor between two stops from what `autofill_in` is sure to do with it:
1. **One direction stops at the station, the other at its partner**, the nearest station of its complex that serves that way (`serving_members`, first one). Floor: the lower of the two
   `cycle_floor`s, station out and partner back, or partner out and station back. The partner is given as standing in for the station (`serves`), so the floor also holds where both directions
   stop at the station itself.
2. **One direction stops at the station, the other may pass it**: no partner, an exact line, a click that takes no partner (`no_pick`), or a line that already has a stop or a stand-in in
   that complex, where `autofill_in` may pick another partner or none. Floor: the lower of the two with the stop in one direction only.
3. **Not sure that either direction stops at the station itself**: the floor leaves the new stop out, as today. `own_ways` can answer no for both directions, and then only the partner is a
   stop, in one direction, or on an exact line neither is.

Ways 1 and 2 need one of these, asked in one new function beside `own_ways` in `perdir.rs`:
- An open line, and a one-way station (`leg_heading`). `autofill_in` gives it exactly one direction without asking `own_ways`. 4991 is this: both tracks of its piece run the same way.
- The station serves exactly one direction, and each piece at it has two tracks, one each way, each the other's `partner`: a train passing on the wrong track has the platform on its way back.

As the new end of the line, both directions stop there, as today. Loops have no floor until T-7744.
- **The answer is the same as today.** Only places that cannot win are skipped, the winner is priced and built by the same code, and the tie rules stay. The one risk is a floor above
  a place's true price. The suite checks that for every place it prices (`check_price` in `price_slots`) and compares the bounded pick with the unbounded one (`Bound::Check`).
- Nothing simpler works. A bound on the trials, or remembering their repeats, still leaves 44 places to fill in. Pricing each direction as a place of its own can pick another direction than today.

## 3. The places that change (paths under `trainworld/sim/src/track/`)
1. **`net/aims.rs` `order_floor`**: takes how the new station is made (one of the three ways, with the partner). Between the ends it returns the floor above. Stops already on the line are treated
   as today (`both_ways`).
2. **`wasm/stop_places.rs`**: a helper, new, holds what a new stop's places are: the orders, their floors, and their runs, each filled in when first asked for. It moves out of
   `best_runs`. It finds the partner with `unserved_heading` and `serving_members`, and the way with the new function in `perdir.rs`.
3. **`wasm/platforms.rs` `plan_click`**: its list of filled-in places (`bases`) becomes that helper, priced through `choose_slots`. If nothing has a way, all places are filled in, as today.

`autofill_in`, `price_slots` and `build_aims` don't change.
**Readers** (grep, non-test): `order_floor` wasm/stop_places.rs:39, its only one. `choose_slots` wasm/stop_places.rs:40, wasm/platforms.rs:871. `slot_cand` wasm/stop_places.rs:34,
wasm/lines.rs:1503. `serving_members` perdir.rs:135,500, runs.rs:742. `unserved_heading` wasm/lines.rs:1523. Owner of a new stop's places and floors after this: `wasm/stop_places.rs`.
## Deletes
The filled-in list `bases` and its `fill` over every order in `plan_click`; the floor and place lists inside `best_runs`. No old path stays.
## 4. What the player will see
Pointing at a station with a platform for one direction, or at its platform button, answers in about half a second on that line instead of 43 s. The drawn route and the click are the same.
## 5. Edit time
- Expected for 50:4991: about 5 G of 353 (floors under 1, the winner 1.5, the dry click 2). Two floors a place instead of one, only for a one-direction station. Derived state: none.
- Other clicks on that save: **200 to 12330** (12 G) and **16 to 922** (8.5 G) have this fault too; what it saves there isn't measured. **220 to 13465** (54 G, about 7 s) does not: its new stop
  serves both ways, and 26 places are filled in because one-way stops already on the line are left out of the floor. This plan leaves it.
## 6. Order
- **After T-7735** (same file, other functions). **T-7447**: no shared function. **Before T-7744**, which gives loops a floor in the same `order_floor`.
- **Before T-7727 B**, which rewrites `Slots` and `best_runs` to hand out whole candidate lines. B then takes the helper's floors as they are and must not go back to filling in every
  place first. If B lands first, this goes on top of it with the same model.
## Production files
- `trainworld/sim/src/track/net/aims.rs#order_floor`
- `trainworld/sim/src/track/perdir.rs#own_ways` (and the function beside it, new)
- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs` (and the helper, new)
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_bound_drops_no_winner`

## 7. Tests
No new test name, so no rule row: D4 already names `t7618_a_bound_drops_no_winner`, which gets a second scene. Copy the two stations from
`wasm/perdir_tests.rs` `t3348_one_track_pair_on_double_stops_both_ways` (one platform for each direction, one complex) and put them past the end of a line of four or more stops. It must show:
- The click with the bound on and off gives the same runs, for both running sides, with the partner station and without it, and on an exact line.
- The floor of a place between two stops is over the line's floor without the stop, and not over that place's own price.
- The same two stations on track with four tracks, and on two tracks with their platforms not built yet: same runs with the bound on and off, and no floor over its place's price (way 3).
- With the partner, the winner is the new end and every place between two stops has a floor over its price, so only the winner is filled in (read from the helper).
- The platform button picks the same runs as before the change (write the runs master gives into the test first).
Stop and report the shape if the scene doesn't reproduce in 2 runs, or if the floor check fails anywhere in the suite and two tries don't find the cause. Don't fall back to the
one-direction floor alone, which leaves most of the work. No existing expected result may change.

**Done**, from the tree's root:
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/track-rules.mjs`
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree>`: no stop step higher than master in the same run.
- **The orchestrator, at landing**, in `artifacts/trainworld/scratch/t7724/`: `node many.mjs connor 50:4991,50:4991p,200:12330,220:13465 <master's app/src/wasm/track> <the tree's app/src/wasm/track>`.
  `p` clicks the platform button for each direction and undoes it. It must end in "same answers", and 50:4991 must read `fill (1)`; master reads (45), 349 G, and 746 G for the button's two clicks. About 10 minutes, 1 core.

Changelog: one item (pointing at a station with a platform for one direction no longer hangs on long lines). Estimate: about 50 min (T-7544, a similar track edit, took 53). Builder: Claude Opus, since a floor that is too high loses the right place silently.

VERDICT: simplest

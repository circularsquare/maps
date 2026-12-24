# T-7724 plan: a place for a stop is worked out only while it can still win

**At the top**
- One small landing. Rule rows: 0 added, 0 removed, 0 reworded. Goals: no refusal or rollback added, none gets further away. No in-game strings. No question for Anita.
- The task's Context is wrong in two places. Line 50 has no one-way stop: 45 stops, all served both ways. The **clicked station** (4991) has a platform for one direction only;
  its complex is 4991 and 4992, one for each direction. And the save is Connor's Boston save (day 1287, bug report 1585459668912832625-1), not the "big" save of
  `checks/player-saves.json`, so `edit-work.mjs` never runs this hover.
- T-7618 added about a quarter (31 to 43 s). The rest was there before it, and this removes both.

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
- Each place tried is filled in first. For a one-direction station that is a whole trip without the stop, then one with it on the way out, then one with it on the way
  back. None has a bound, and where no trip closes on existing track each also searches with new crossovers (62 G, nearly all at 4 places).
- None of the 44 can win. In a plain click a train stops at 4991 one way and at 4992 the other, so both directions make the detour. With both counted, the game's own
  `cycle_floor` gives 4,526 to 7,841 s for them, all over 4,456.6.
- **Measured, not guessed**: a click on the station's platform button (`plan_click`) computes floors from the filled-in runs. There the game priced one place, the winner: 1.5 G.
  But it had filled in every place before that (290 of its 306 G), so it has the same fault.
- Counting the stop in one direction only is not enough: those floors are 3,357 to 5,042 s, and about 28 of the 44 stay under 4,456.6.

**Do the other estimates extend to this?** T-7735's does not help: neither `order_floor` nor the trials in `autofill_in` pass any waypoints. The estimate stops already use does
extend, with no change to `build_aims`: `cycle_floor` only has to be given the runs the place will really have.

## 2. The model
**Invariant: a place's floor counts the new stop in every direction that will stop for it, and a place is filled in only while its floor is under the best price.**

A new stop whose platform serves one direction is made in one of these ways (`autofill_in`), which gives its floor between two stops:
1. One direction stops at the station, the other at the nearest station of its complex that serves that way (`serving_members`, first one). Floor: the lower of the two
   `cycle_floor`s, station out and partner back, or partner out and station back. The partner is given as standing in for the station (`serves`), so the floor also holds where both directions
   stop at the station itself.
2. The other direction passes it: no such partner, an exact line, or a click that takes no partner (`no_pick`). Floor: the lower of the two with the stop in one direction only.
3. Where the line already has a stop or a stand-in in that complex, `autofill_in` may pick another partner or none. Use the floor of 2, which always holds.

As the new end of the line, both directions stop there, as today. Loops still have no floor.
- **The answer is the same as today.** Only places that cannot win are skipped, the winner is priced and built by the same code, and the tie rules stay. The one risk is a floor above
  a place's true price. The suite checks that for every place it prices (`check_price` in `price_slots`) and compares the bounded pick with the unbounded one (`Bound::Check`).
- Nothing simpler works. A bound on the trials, or remembering their repeats, still leaves 44 places to fill in. Dropping the trials and pricing each direction as a place of its own would be neater, but
  can pick another direction than today: the trials use the default turnaround and leave out new crossovers where a slow trip exists.

## 3. The places that change (paths under `trainworld/sim/src/track/`)
1. **`net/aims.rs` `order_floor`**: takes the new station and its partner (or none). Between the ends it returns the lower of the two floors above. Stops already on the line are treated
   as today (`both_ways`).
2. **`wasm/stop_places.rs`**: a helper, new, holds what a new stop's places are: the orders, their floors, and their runs, each filled in when first asked for. It moves out of
   `best_runs`. It finds the partner with `unserved_heading` and `serving_members`, under the conditions of section 2.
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
- T-7618's other clicks on that save: **200 to 12330** (12 G, 1.5 s) and **16 to 922** (8.5 G, 1 s) have this fault too; what it saves there isn't measured. **220 to 13465** (54 G, about 7 s)
  does not: its new stop serves both ways, and 26 places are filled in because one-way stops already on the line are left out of the floor. This plan leaves it; if wanted, it is a task
  of its own. The other slow ones (52, 57, 184, 245) are mostly pricing and laying crossovers.
## 6. Order
- **After T-7735**: same file, `net/aims.rs`, but other functions; this needs nothing from it. **T-7447**: no shared function, either order.
- **Before T-7727 B**, which rewrites `Slots` and `best_runs` to hand out whole candidate lines. B then takes the helper's floors as they are and must not go back to filling in every
  place first. If B lands first, this goes on top of it with the same model.
## Production files
- `trainworld/sim/src/track/net/aims.rs#order_floor`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs` (and the helper, new)
- `trainworld/sim/src/track/wasm/platforms.rs#plan_click`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7618_a_bound_drops_no_winner`

## 7. Tests
No new test name, so no rule row: D4 already names `t7618_a_bound_drops_no_winner`, which gets a second scene. Copy the two stations from
`wasm/perdir_tests.rs` `t3348_one_track_pair_on_double_stops_both_ways` (one platform for each direction, one complex) and put them past the end of a line of four or more stops. It must show:
- The click with the bound on and off gives the same runs, for both running sides, with the partner station and without it, and on an exact line.
- The floor of a place between two stops is over the line's floor without the stop, and not over that place's own price.
- With the partner, the winner is the new end and every place between two stops has a floor over its price, so only the winner is filled in (read from the helper).
- The platform button picks the same runs as before the change (write the runs master gives into the test first).
Stop and report the shape if the scene doesn't reproduce in 2 runs, or if the floor check fails anywhere in the suite and two tries don't find the cause. Don't fall back to the
one-direction floor alone, which leaves most of the work. No existing expected result may change.

**Done**, from the tree's root:
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/track-rules.mjs`
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree>`: no stop step higher than master in the same run.
- **The orchestrator, at landing**: the count on Connor's save. In `C:/Users/anita/AppData/Local/Temp/claude/s/706628693200/scratchpad/t7724/` (a temp folder: copy it before it is cleared) replace
  `sim_bg.wasm` and `sim.mjs` with the tree's `sim_bg.wasm` and `sim.js`, then `node many.mjs 50:4991,200:12330,220:13465` there. For 50:4991, `cand` must read (1); on master it reads (45).

Changelog: one item (pointing at a station with a platform for one direction no longer hangs on long lines). Estimate: about 50 min (T-7544, a similar track edit, took 53). Builder: Claude Opus, since a floor that is too high loses the right place silently.

VERDICT: simplest

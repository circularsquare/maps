# T-8655 and T-7973: a click uses what its hover worked out

G = billion WASM instructions, about 16 to 20 a second. Auto-build on. Counted on master's WASM with T-8463 in it,
except 5515, whose code T-8463 doesn't touch. T-8463 is the waypoint change that landed on January 1.

| Spot | Hover | Click after it | Of the click, already worked out by the hover |
|---|---|---|---|
| Boston, line 60 at 5515, platform 0:3 / 1:0 | 183 / 269 | 98 / 93 | about 87 / 81 |
| the same, the other platform hovered in between, as the app does | | 143 / 244 | about 132 / 232 |
| Boston, line 182 at 10293, 1:0 | 455 | 460 | 443 or more |
| Boston, line 91 at 6232, 1:0, other platform in between | 138 | 138 | 129 or more |
| Boston, line 202 at 11300, 1:0, other platform in between | 131 | 85 | 63 or more |
| Big save, waypoint on line 193 (piece 4187) | 15.4 | 14.8 | nearly all |
| Big save, waypoint on line 15 (piece 2114) | 282 | 235 | nearly all |

**How common.** 12 Boston lines spread over the save, each at the nearest station of a line it shares a stop with: 4 have a platform whose click or hover is over 40 G
(91, 112, 182, 202). On the big save, 0 of 4. Waypoints: not known.
**Two causes.** (1) A click's answers are kept in `StopMemo`, which has one slot for the station's place and one for the last commit, but none for a platform's place,
its price, a waypoint's prices or a waypoint with no place. (2) Two lines in the crossover search go through every platform on the map to number a part of one piece:
4.4 of line 193's 15.4 G, 13.6 of line 15's 282, 1 to 2% on Boston.
**The rule.** What a hover worked out for a click holds until something changes, for everything pointed at since. `note_model_change` already clears it all.
## Landing 1 (T-8655): small, can start now
1. **`far_cand` in `net/propose.rs`** (two places): the part comes from `net.blueprint_part(st.edge, s)`, with the same `s` (`s0.min(s1) + 1e-6`, `s0 + 1e-6`). It counts the
   compiled cuts before `s` by binary search. The search's own path entries are numbered by those cuts. Under `Bound::Check`, assert it equals the old count.
2. **`StopMemo.via` becomes `ViaKept { ask, slot, prices, refused }`.**
   - `prices`: T-8463's list, kept with the first pick. Today the last look of a hover, and then the click, start with an empty one: 37 G each on line 15.
   - `refused`: the answer and issues of `try_places` when a dry run found no place that stands. The click then goes straight to `finish_line_edit` with the first pick.
     Written only when dry, not called off and `!place_stands` (so never for a money or crossover question), as `CommitOutcome::Refused` is.
     `try_places` puts the old memo back, so write it after that returns. Under `Bound::Check`, run the tries and compare.
Worked out, not built: line 193 hover 15 -> 11, click -> under 1. Line 15 hover 282 -> about 225, click -> under 1. The rest of line 15's hover is eight places tried in turn, each a
different search after laying a crossover. Nothing there is repeated, so leave it and close T-8655.
## Landing 2 (T-7973): after t8640 and t8438 have landed
t8438 changes all four of the files below and waits for t8640. `platforms.rs` is 16 lines under the 2,000-line limit, so first move `StopMemo`, `StopPick`, `RouteMemo`,
`CommitKey` and `CommitOutcome` into a new `wasm/stop_memo.rs`.
1. **`plans`**: a list of `{ line, station, side, place, turnbacks, auto_crossovers }` -> `{ data, kind, found, price: Option<(Price, RouteMemo)> }`. `plan_click` with nothing left out
   reads it and writes it, under `stop_pick`'s conditions (`untried`, not paused), only for an `Ok`. Later places (`left_out`) are worked out as today.
2. **The price comes back with the line**: `pick_best_runs`, `best_or_nearest` and `end_turned` already have it and drop it. About 8 callers.
3. **`quickest_runs`**: `pick_price` looks in `plans` too, for the plan whose runs are `d`'s, and takes the route with the price. The checks it makes now stay.
4. **`outcome` becomes a list**, found by `CommitKey`, a new one replacing its equal. Both lists hold 32, oldest out first (the largest station hovered here has 16 platforms), behind `Rc`, since `try_places` copies the memo.
Worked out, not built: 5515 to about 12 G both ways round; line 182 to 17 or less, 91 to 9 or less, 202 to 22 or less. The hovers stay as they are: they run in the background and give way.
## Edge cases
- A click before its hover is done works out the rest, as today (`Hover::click`).
- A paused or called-off hover keeps nothing: check `hover.paused()` before each write. Auto-build is in every key; an edit, undo or load clears everything.
- As today: a later place taken after the first was refused is priced again, and the click may choose another stop order than the hover showed (`quickest_runs`).
- Stops and waypoints: the same rule for both. They keep separate entries because a waypoint's pick has no stop order to price.
## Tests
No changed expected results. These already compare a click with its hover or a kept answer with a fresh one: `t6972_*`, `t7618_*`, `click_as_hovered`, `hover_is_click`, the
"stale ..." asserts under `Bound::Check`. The `t6972` tests read `outcome` as an `Option`: only how they read it changes.
New, each against a click without a hover, same line and no search (`take_search_counts().0`): landing 1, hover then click `a_refused_waypoint_prices_each_place_once`'s spot; landing 2, hover platform A, hover B, click A.
## Done
- `agent_cargo.py wasm`, then in `artifacts/trainworld/scratch/plan-hovers/`: `python run.py <out> <tree's app/src/wasm/track> <big|connor> <cases>`.
  Landing 1, big: `via:193:4187:0:0.5,via:15:2114:0:0.5`; each click under 2 G, hovers under 12 and 240.
  Landing 2, connor: `h:plat:60:5515:0:3,h:plat:60:5515:1:0,c:plat:60:5515:0:3`, then the same hovers with `c:plat:60:5515:1:0`, then `h:` and `c:plat:182:10293:1:0`. Each click under 40 G;
  lines 2dd4ed60, 5cf9b76c, 3b7c1ee3 as now.
- Budget row "Edit speed": `edit-work.mjs <tree> --saves typical`, then `--saves big`. Full Rust tests in landing 2. No timed run.
- About 60 lines, then about 120 plus the move. Sonnet can build 1, Opus 2; an Opus review each. No player text. Changelog, landing 2: "clicking a platform is quicker on big networks".
## Turned down
Keeping the finished hover's steps (the app asks the other platforms next, which drops them, and the price is still worked out twice); keeping crossover search answers by their whole input
(large keys with limits in them); sharing crossover spots between searches (the search is the cost); replaying the whole dry click (money and stop order can differ).
## Production files
- `trainworld/sim/src/track/net/propose.rs`
- `trainworld/sim/src/track/derived.rs`
- `trainworld/sim/src/track/world.rs`
- `trainworld/sim/src/track/wasm.rs`
- `trainworld/sim/src/track/wasm/vias.rs`
- `trainworld/sim/src/track/wasm/stop_memo.rs` (new)
- `trainworld/sim/src/track/wasm/platforms.rs`
- `trainworld/sim/src/track/wasm/stop_places.rs`
- `trainworld/sim/src/track/wasm/order_table.rs`
- `trainworld/sim/src/track/wasm/lines.rs`

## From the check (wins over the text above)
- Replaying a kept refusal (`ViaKept.refused`) clears `money_short`, `impact` and `crossover_offer` and restores `issues`, as `CommitOutcome::Refused` does, before `finish_line_edit`.
- A hit on `plans` in `plan_click` gets the same stale check in tests as `stop_pick` (`Bound::Check`), and one test hovers, switches auto-build of crossovers, then clicks.
- Both landings come after T-8438, which moves `auto_crossovers` and touches most of these files.

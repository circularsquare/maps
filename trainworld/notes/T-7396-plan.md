# T-7396 plan: one named fit for crossovers, normal or tight

**Call made mid-build, 12-21 21:05 (orchestrator, to t7396):** the plan's claim that no track's speed cap is under 40 km/h is wrong for single track linked at both ends to double track (`s_cap`). So `spot_past_split` keeps today's numbers: `fit.least_len(best.2, r_min).min(want)` for the Normal fit, `fit.least_len(best.2, r_min)` for the Tight fit (its shortest length ignores the speed cap today too). No placement changes.

Written against tw/t7227 at b500bb7ee. T-7227 was not on master when I read it, and its tree was still moving, so re-find lines by name. Paths are under `trainworld/sim/src/track/` unless they are whole. Nothing here was run.

**Same as asked.** This is one refactor landing. No goal gets less true: no refusal, rollback or player text is added.

## 1. Simplest model and invariant
- **Invariant: how tight a crossover may be is one value, `Fit` (Normal or Tight), and every number that depends on it is an answer `Fit` gives.** No other code compares the fit to pick a number.
- `Fit` lives in `throat.rs`, beside the clearances it already holds. It answers three things:

| Answer | Normal | Tight |
|---|---|---|
| Clear of a platform on the crossover's own tracks | 5 m | 1.5 m |
| Clear of a platform on other tracks of the piece | 1 m | none, it may pass |
| Clear of a piece end or blueprint node | 20 m | 5 m |
| Shortest S for a sideways gap | the 40 km/h S | the S at the kind's smallest radius |

- The first two rows are one method, asked with "own track or not". `anchor_obstacle` and both busy-span copies already follow that rule separately.
- **One busy-span function**, `Network::busy_spans(piece, slots, fit, auto)`, replaces the two near copies.
  - `auto` keeps today's meaning (`for_auto` / `with_split_ends`): also keep clear of piece ends, blueprint nodes, ramps and flat crossings.
  - Flat crossings block only a Normal fit, as today. That is the one place in the function that tests the fit directly.
- **The track's speed cap drops out of the shortest length.**
  - Three of the four copies use "40 km/h, or the track's cap if lower"; `crossover_span_ex` uses plain 40.
  - No cap is ever lower. `piece_limit` raises every set limit to `EDGE_LIMIT_MIN` (40), and the slowest kind of track runs at 60. So the four copies already agree.
- **Why nothing simpler works:**
  - Tight only: new automatic crossovers would move up against platforms and branches wherever there is room today.
  - Normal only: undoes her 12-02 decision, "tight as needed".
  - Working the fit out inside each function: the finder and the planner could then disagree about the same spot.
- **Track rules:** 0 rows added, 0 removed, 0 reworded. The code column names none of the functions that go. Rows it serves: D1, D2, R80, E32.

## 2. What changes
- **`throat.rs`**
  - New `Fit`, with its three answers and the order to try them in (Normal, then Tight).
  - `BRANCH_CLEAR` moves here from `wasm/draw.rs`, where nothing else uses it.
  - `AGGRESSIVE_PLAT_CLEAR` becomes `TIGHT_PLAT_CLEAR`, read only by `Fit` and `turn_run_out`.
- **`net/xo_room.rs`**
  - `busy_spans_aggressive` becomes the shared `busy_spans`. Keep the push order (piece ends, then platforms), because `find_piece_for_spec` nudges its ends span by span.
  - `free_between` becomes the method `free_spans(piece, slots, fit)`, always with `auto` on.
  - `anchor_obstacle` and `turn_step_window` take a `Fit`. `anchor_obstacle` skips a platform when the fit gives no margin for it.
  - `xo_least` asks Tight for its length. `xo_room`, `turn_walk_fits` and `turn_room` name Tight; `throat_walk_dfs` names Normal.
- **`shunt.rs` `parallel_host_slot_free`:** takes a `Fit` and asks it for the shortest length.
- **`net/propose.rs` `far_cand`:** its two `true` arguments become Tight.
- **`wasm/crossovers.rs`**
  - `crossover_span_ex`, `plan_crossover_ex`, `spot_on_piece_ex` and `spot_on_side_ex` lose `_ex` and take a `Fit`.
  - The plain wrappers go. Only tests call them.
  - `single_chain`, `spot_past_split` and `plan_parallel_crossover` take a `Fit`.
  - `TurnbackSpot.aggressive` becomes `fit`.
  - In `spot_on_piece`, the starting length comes from the same closure as every other length. **Keep the early `xo_room` exit for Tight**: it is a cheap gate.
- **`wasm/turns.rs`:** `lay_on_part`, `lay_turn` and `lay_past_split` loop over the fits in `Fit`'s order. `lay_alongside` takes a `Fit`.
- **`wasm/route.rs`, `wasm/manual_crossover.rs`:** call the shared `busy_spans` with Normal and `auto` off.
- **Left alone on purpose:**
  - Drawn crossovers (`plan_manual_crossover`, `drawn_tail_merge`) use the smallest radius with the 5 m platform clearance. That mix is its own rule (R108) and is not a fit.
  - `propose.rs` `cands` and `far_cand` price an S from nominal track spacing. That is a cost, not a clearance.

**Lines (production):** about 135 removed, 70 added, so about 65 fewer. The review guessed 50. Tests stay level.

## 3. Readers, from a search of tw/t7227
| Thing | Read at | Owner after |
|---|---|---|
| `busy_spans` | wasm/crossovers.rs:173, :374, :798, :1519; wasm/manual_crossover.rs:156; wasm/route.rs:303, :442, :633, :801 | net/xo_room.rs `busy_spans` |
| `busy_spans_aggressive` | net/xo_room.rs:208; wasm/crossovers.rs:171, :372, :796 | same |
| `blueprint_busy_spans` | net/xo_room.rs:174; wasm/crossovers.rs:150 | same (one caller left) |
| `free_spans_ex` | wasm/crossovers.rs:687, :809 | net/xo_room.rs `free_spans` |
| `free_between` | net.rs:1749 (re-export); net/xo_room.rs:208; wasm/crossovers.rs:175 | same |
| `anchor_obstacle` | net/xo_room.rs:441, :543, :643; wasm/crossovers.rs:325, :771 | itself, margins from `Fit` |
| `turn_step_window` | net/propose.rs:215; net/xo_room.rs:582; wasm/crossovers.rs:902 | itself |
| `parallel_host_slot_free` | net/propose.rs:233; net/xo_room.rs:587; wasm/crossovers.rs:910, :1079 | itself |
| `crossover_span_ex` | wasm/crossovers.rs:446, :707 | `crossover_span` |
| `plan_crossover_ex` | wasm/crossovers.rs:442, :1767, :1768; wasm/turns.rs:415, :502 | `plan_crossover` |
| `spot_on_piece_ex` | wasm/crossovers.rs:632, :906; wasm/turns.rs:405 | `spot_on_piece` |
| `spot_on_side_ex` | wasm/turns.rs:491 (comment at shunt.rs:109) | `spot_on_side` |
| `spot_past_split` | wasm/turns.rs:507 | itself |
| `single_chain` | wasm/crossovers.rs:787, :788 | itself |
| `plan_parallel_crossover` | wasm/turns.rs:521 | itself |
| `lay_alongside` | wasm/turns.rs:485, :496 | itself |
| `TurnbackSpot.aggressive` | wasm/turns.rs:496, :502 | `TurnbackSpot.fit` |
| `AGGRESSIVE_PLAT_CLEAR` | throat.rs:27; net/xo_room.rs:157, :167, :169, :302; wasm/crossovers.rs:735, :737 (comment at wasm/tests/reach_tests.rs:521) | throat.rs |
| `BRANCH_CLEAR` | wasm/crossovers.rs:129, :150, :157, :160; wasm/turns.rs:356 | throat.rs |
| `min_radius_s_len` as the tight length | net/xo_room.rs:189; shunt.rs:178; wasm/crossovers.rs:361, :665, :851 | `Fit` |
| `S_LEAST_V` as the normal length | shunt.rs:180; wasm/crossovers.rs:363, :665, :851 | `Fit` |

- **Keep `min_radius_s_len`.** Other users: net/spread.rs:1256, throat.rs:27, wasm/manual_crossover.rs:271, wasm/route.rs:854.
- **Watch two imports:** `manual_crossover.rs` gets `min_radius_s_len`, and `turns.rs` gets `BRANCH_CLEAR`, through `crossovers.rs`'s imports.
- **Test callers of the plain wrappers** (arguments only; expected results stay):
  - `plan_crossover`: tests.rs:1568; wasm/oneleg_tests.rs:60; wasm/plats_tests.rs:263; wasm/tests/answer_tests.rs:307, :385, :389, :405, :546, :646, :746, :749, :796, :800, :1187, :1264, :1268; and the test helper `lay_test_turnback`, wasm/crossovers.rs:1946.
  - `spot_on_piece`: wasm/tests/answer_tests.rs:562, :563, :566, :567, :570, :592, :594, :595, :598, :599.
- No file in `app/`, `docs/`, `wiki/`, `checks/` or `tools/` names the functions.

## Deletes
- `busy_spans` in `wasm/crossovers.rs`, and the name `busy_spans_aggressive`
- `free_spans_ex`, `free_between` and its re-export in `net.rs`
- The plain wrappers `plan_crossover`, `spot_on_piece` and `spot_on_piece_budget` (the full functions take the first two names)
- Every `aggressive: bool`, `[false, true]` fit loop and `if aggressive` choice of a number
- The speed cap inside the shortest-length sums

Nothing old stays beside the new one. Saves don't hold the fit, so there is nothing to convert.

## 5. What the player will see
Nothing. Every crossover lands where it does now, at the same length and price. No strings and no changelog item.

## Not asked for
Out of this build until she says yes:
- **Should a crossover you draw be allowed as close to a platform as one the game lays?** The game goes down to 1.5 m when room is short. A drawn one is refused within 5 m. Goal Track 4 lists "it intersects with a platform", not "it is near one", so I'd allow it, as its own task.

## 6. Edit time
Unchanged. No new scan or per-edit work, and the same calls run in the same order. The flat-crossing loop still runs only for Normal with `auto` on. The Tight early exit and the proposer's stored room answers stay.

## 7. Derived state
None. `Fit` is passed as an argument and never stored on the network.

## 8. Production files
- `trainworld/sim/src/track/throat.rs#Fit#BRANCH_CLEAR#TIGHT_PLAT_CLEAR#turn_run_out` (`Fit` new, `BRANCH_CLEAR` moved here, `TIGHT_PLAT_CLEAR` renamed)
- `trainworld/sim/src/track/net/xo_room.rs#free_between#free_spans#busy_spans#busy_spans_aggressive#xo_least#xo_room#anchor_obstacle#throat_walk_dfs#turn_step_window#turn_walk_fits#turn_room` (`free_spans` and `busy_spans` new here)
- `trainworld/sim/src/track/net/propose.rs#far_cand`
- `trainworld/sim/src/track/net/cycle.rs#xo_room` (comment wording)
- `trainworld/sim/src/track/shunt.rs#walk_turnback_side#parallel_host_slot_free`
- `trainworld/sim/src/track/wasm/crossovers.rs#TurnbackSpot#busy_spans#free_spans_ex#single_chain#crossover_span_ex#plan_crossover#plan_crossover_ex#spot_on_piece#spot_on_piece_budget#spot_on_piece_ex#spot_past_split#spot_on_side_ex#plan_parallel_crossover#find_piece_for_spec#apply_offer_inner#lay_test_turnback`
- `trainworld/sim/src/track/wasm/turns.rs#lay_on_part#lay_turn#lay_past_split#lay_alongside`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover`
- `trainworld/sim/src/track/wasm/route.rs#*` (only the four `busy_spans` calls)
- Tests, call arguments and one comment: `trainworld/sim/src/track/tests.rs#*`, `trainworld/sim/src/track/wasm/oneleg_tests.rs#*`, `trainworld/sim/src/track/wasm/plats_tests.rs#*`, `trainworld/sim/src/track/wasm/tests/answer_tests.rs#*`, `trainworld/sim/src/track/wasm/tests/reach_tests.rs#*`

**One line each, beside T-7222's build (12-21):** the network file loses its `free_between` re-export line, and the drawing file loses the `BRANCH_CLEAR` constant (moved to the throat file) and imports it instead. T-7222 edits other functions of both files, so change nothing else there; whichever lands second rebases.

**Overlap:**
- T-7229, T-7337, T-7339 and T-7389 may touch `turns.rs` or `crossovers.rs`. Don't run T-7396 beside any of them.

## 9. Done, tests, budget
- **Budget row:** "Trip figures, sim", without `--full` in the tree, since no route or capacity should move. The landing runs the full suite. No benchmark, WASM build or game run.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `node trainworld/checks/gates.mjs --change refactor`
- **No new test.** It would only repeat the table in section 1. These existing tests cover both fits, on fixtures they already lay:
  - `t5208_mid_corridor_terminus_distant_turnback_and_aggressive_short_turn`: Tight still fits a short gap.
  - `t7226_auto_crossover_clears_blueprint_nodes_and_stretch`: Normal spots and Tight room match between a blueprint crossover and its real twin.
  - `t6889_turnback_laid_across_split_singles`: the split-singles search.
  - `t5462_terminal_overlapping_x_scissors`: the second leg on an existing host.
  - `t6934_unrouted_new_line_no_turnback_room_refuses_no_room`: no room is still no room.
- **Stop rules:**
  - A test's expected result would have to change: the refactor is wrong. Fix the code, or stop and report the test with master's result.
  - Production lines, tests left out, don't come out fewer than master's: stop and report the count.
- **At landing (orchestrator):** the usual NYC figure diff should show no line moved. Any movement is a bug in this landing.
- **Closes T-6977 too, as can't happen.** It fears speed limits below about 19 km/h, but `piece_limit` holds every limit at 40 or more, and the length no longer reads the limit.

## 10. Estimate and builder
- **35 to 45 min, one run.** Similar refactors: T-7335 (+138/-200) took 21 min and T-7238 (+315/-163) took 29 min, both Astra. I added time for about 25 test call edits.
- **Builder: Opus.**

VERDICT: simplest

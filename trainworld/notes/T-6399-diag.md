# T-6399 diagnosis: a stop click's first visible change after T-6283 L3

Read-only, against master 610ed9d99 (L3). Nothing was run; times are from the edit_bench split files named below.

## The 71 and 44 ms are a stale reference

- Those figures are `baseline.json` (12-06, 9b8f226c). Then the first frame was the line path drawn at the click from
  the hover's `clickPath` (`ahead` 28-71 ms). T-6075 (39db0abfd, 12-10) turned that off (`LINE_PATH_AHEAD = false`,
  app/src/map/lineAhead.ts). Since then a stop click's first frame is the panel rows frame on master too.
- Master before L3, same NYC station 62, one sample each (splits `t6320-master-33b8e9b86@...182615`, `e4d49cb5@...`):
  first frame 208-223 ms (remove) and 231-348 ms (add); apply 40-51 ms (remove), 118-247 ms (add).
- L3 (`t6283c-...@20261213100722`): 290 ms (remove, apply 131), 177 ms (add, apply 84). Against today's master the
  removal is about 35% slower to show (about 75 of 212 ms); the add is not slower (its master runs predate 5adcd4af5's
  slot skip, so no fair reference). No sim change reaches 71/44: that needs T-6075's drawing at the click back.

## (1) Where the re-order's time goes; all of it is before the first frame

Click path: `toggle_stop` -> `add_stop_with`/`take_stop` -> `commit_runs` -> `platforms.rs#commit_line_in` ->
`order_table.rs#quickest_runs`, then `commit_order`. All of it runs inside the worker's `apply`. The first frame is the
rows state (`clock.worker.ts#rowsSoon` -> `rowsOwed`, a task after apply) drawn by the page. So every millisecond
below is added to the first frame:
- **Own order priced** (`price(d.runs)` = `choose_runs_cost`): one router cycle search, plus `propose_cycle` (the
  crossover planner) when turnbacks are on and the edit moves a line end. Always, even when nothing changes.
- **Hop table** (`HopTable::prepare_with`): cold = 2 searches per station (98 on NYC line 1). Cold after load and
  after any edit that touches track (`kept.rs#note_model_change`), so edit_bench's first click is always cold.
  Warm = 2-4 searches for an added station.
- **Nearby guess and wider check** (`solve_near`, `solve_wide`): table lookups, plus on-demand hop searches for pairs
  the table lacks (greedy's long pairs, new neighbours after a move). Each improve pass tries every move, keeps one.
- **Router pricing of up to 3 orders**: each `choose_runs_cost` with no bound (`initial: None`), so a candidate that
  cannot win is still routed in full, `propose_cycle` included when its ends move.
- **Commit**: the winner (or the edit) routed again by `commit_order` (`route_on_track`, then `run_line_turnbacks_kind`).
- Removal, worked out: apply +85 ms over master (131 vs about 46). The scan's "stop click after hover" went from
  about 3 to 7 router cycles; at about 7 ms each in the browser (3.4 native, guessed x2) that is about 30 ms; cold
  table and solve are the other 50-55 ms (remainder). The scan test prints `T6283 cold table`/`wide`: one run splits it.

## (3) Work done twice per click

- The edit's own order is routed 2-3 times: `best_runs` (adds; cost dropped, `stop_pick` keeps only runs),
  `price(d.runs)`, then `commit_order`. The middle one is pure repeat when no order wins. A winner is routed twice
  (its priced `LineData` dropped by `.map(|v| v.1)`). Candidates the table ranks no better are still router-priced.
- No extra full commit, except the fallback (`take_back`, then commit again). The hop table is not rebuilt per click
  unless track changed; a click that lays a crossover clears it for the next.

## (2) Can the click show first and the re-order follow?

Yes, without breaking undo or saves. `history.rs#apply_off_history` with `with_edit` (T-3646) ties a follow-up edit to
the player's last step: undo takes both back (a same-line follow-up is not made again), redo makes both. If the
worker runs the re-order in the same task right after the rows go, no message (save, undo, next click) can come
between. Cost: when the order changes, the panel list shows click order at the first frame and reshuffles at the
network frame (100-300 ms later); the map path changes once, trips are calculated once. The network follow-up has to
start after the re-order, or begin again. That is a visible two-step change, and the plan (stop rule 4) left it to her.

## Plan outline: cheapest first (Option 1), the two-step only if it misses

Option 1, the router prices only what the estimate says can win (sim only, no visible change, about 60-90 min, guessed):
1. `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`: table radius from the stored line's
   `route_search::line_cycle_cost` (prices the stored path, no search); price the own order only when a candidate
   passes step 2; a line with no stored path keeps today's `price(d.runs)`.
2. Same fn: router-price a candidate only if its table estimate (`Solve::cost`) beats the own order's estimate
   (`Solve::cost` of `0..n`) by more than `EPS`. On a line already in order, a click then runs no extra route.
3. Same fn: price candidates through `platforms.rs#choose_runs_in` with `initial: Some(best)`, so the router's early
   stop cuts a candidate that can't win (T-6123's bound).
4. `trainworld/sim/src/track/wasm/scan_tests.rs#edit_scans_real_nyc`: "stop click after hover" route budget back
   toward warm_off. `platforms.rs#commit_line_in` and R77's text stay (the router still decides every winner).
- Expected: removal apply about 30-40 ms less (worked out), first frame about 250 ms against master's 212: at the
  20% edge; the cold table stays in the bench's first click. Check: 1 scan-test run (cold table, wide) before
  coding, 1 edit_bench NYC after; `t6283_click_order_does_not_change_the_round_trip` still passes.

Option 2, the two-step (if Option 1 misses and she approves; about 150 min, guessed):
1. `platforms.rs#commit_line_in`: mark (line, stops before) instead of re-ordering; dry runs mark nothing.
2. New `order_table.rs#reorder_marked` (WASM export in `wasm.rs`): `quickest_runs` against the marked stops, a winner
   committed through the `apply_off_history(with_edit)` path; a failure leaves the click as made (fallback goes).
3. `app/src/workers/clock.worker.ts#rowsOwed` and the edit handler: call it right after the rows go, or right after
   apply when no rows state goes; the network follow-up starts after it.
4. Tests: undo/redo of a re-ordering click is one step; a save after the click holds the re-order.
- Expected: first frame equal to master's, cold or warm. Cost: the panel reshuffle and a second worker code path.

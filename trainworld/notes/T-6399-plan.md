**Check findings taken (orchestrator 4, from notes/T-6399-check.md, Neon, PASS WITH FIXES):** (1) the scan keeps an explicit cap on router pricings (`PRICED` at most 4, and 0 when the scan line's order doesn't change), beside `warm_off + PRICED`. (2) `PRICED` resets at each `quickest_runs` entry, not only increments. (3) When step 2 widens the radius past the stored round trip, `solve.distance` and `solve.near` are refreshed from `table.times` (else a far station reads INF and `Solve::cost`'s limited branch makes NaN); `line_cycle_cost` is guarded with the same finite filter.

# T-6399 plan: the router prices only orders the table says can win

Option 1 of notes/T-6399-diag.md, settled by the orchestrator 12-13. The reference is master just before L3
(b922922ef). Option 2 (show the click first, then reshuffle) waits for this one's measurement. Written against master
610ed9d99. Paths are under `trainworld/sim/src/track/` unless they say otherwise. Nothing here was run.

## Simplest model and invariant

- **The model.** R77 already says the hop table only ranks and the router decides. Today the router also prices
  orders the table ranks no better than the edit's own order. On a line already in order (most clicks once a line
  has been re-ordered), that is all the extra router work L3 adds. So: price only what the table ranks ahead.
- **Invariant (R77, tightened).** In one stop edit, `quickest_runs`:
  - router-prices a candidate order only when its table estimate (`Solve::cost`) beats the edit's own order's
    estimate (`Solve::cost` of `0..n`) by more than `EPS` (0.001 s);
  - router-prices the edit's own order at most once, and only when at least one candidate passes that test;
  - prices each candidate with the router's early stop, bounded by the best price so far, so a candidate that can't
    beat it stops early (T-6123's bound, `choose_runs_in`'s `initial`).
  - The winner rule is unchanged: a candidate replaces the edit only when the router prices it more than 0.001 s
    quicker.
- **Why storing nothing new is right.** The table is already a memo on `TrackWorld`. The own order's estimate is one
  `Solve::cost` call over steps the solve needs anyway. No new state, no second flag.
- **Not reused: `best_runs`' slot price.** `price_slots` keeps `b.1.min(cost)` when `beats_choice` prefers a dearer
  slot (platforms.rs:746), so its number isn't always the winning slot's own cost. Reusing it would need a second
  cached value kept in step with `stop_pick`. Left alone.

## Changes, all in `wasm/order_table.rs#quickest_runs` (:420-509)

1. **Table radius without a router search.** Before :449, the radius is the stored line's round trip:
   `route_search::line_cycle_cost(net, id, &stored)`, where `stored = net.line_data(id)`. This prices the stored
   path and runs no search. Where the line has no stored path (new line, broken, `line_cycle_cost` None), the radius
   is today's `price(net, &d.runs)`, which then also counts as the own order's one pricing.
2. **The own estimate.** After `Solve` is built (:481), `own = solve.cost(&(0..n).collect::<Vec<_>>())`. If `own` is
   infinite and the radius came from step 1's stored round trip (the edit reaches past it: a short line extended far),
   price the own order, set `solve.limit` to that price, clear `solve.steps` (`fill(None)`) and work `own` out again.
   This is today's radius in that case.
3. **The gate.** In the candidate loop (:492-507), after the `seen` and pin checks, skip a candidate unless
   `solve.cost(&indices) + EPS < own`. `indices` is the order as the solve returned it, before the anchor reverse
   (:494), so it is the order the estimate was made for.
4. **Own order priced lazily, at most once.** `best` becomes `Option<f64>`. The first candidate that passes step 3
   prices the own order (unless step 1 or 2 already did); a None or infinite own price returns None, as :449 does today.
5. **Bounded pricing.** `price` calls `super::platforms::choose_runs_in(net, id, &base, from_ref(runs), auto, Some(best))`
   in place of `choose_runs_cost`. `price_slots` then cuts a worse candidate early, and its own `initial` filter
   drops any above `best + 0.001`. The own-order pricing keeps `initial: None`.
6. **Test probe.** Beside `WIDE` (:200), a test-only `PRICED: Cell<usize>`, counting router pricings in this call.
   `scan_tests.rs#edit_scans_real_nyc` adds it to the `T6283 wide` print (:209) and asserts
   `warm[routes] <= warm_off + PRICED` in place of `+ 4` (:211). It stays, as `WIDE` does, for that one check.

## Readers, from a search (one owner each)

| What | file:line | Owner |
|---|---|---|
| `quickest_runs` | wasm/platforms.rs:839 (`commit_line_in`) | `commit_line_in` alone |
| `choose_runs_in` | wasm/platforms.rs:765 (`choose_runs`), :776 (`choose_runs_cost`); new: order_table.rs `quickest_runs` | platforms.rs `price_slots` |
| `choose_runs_cost` | wasm/lines.rs:465, :466 (`one_way_stop`'s one-way and end cands); order_table.rs:447 (goes) | platforms.rs |
| `route_search::line_cycle_cost` | wasm/platforms.rs:700; scan_tests.rs:113; order_table_tests.rs:168; stop_edit_tests.rs:222, :624, :634; tests/route_tests.rs:27, :68; oneleg_tests.rs:420; new: order_table.rs `quickest_runs` | route_search.rs |
| `HopTable::prepare_with` | order_table.rs:64 (test `prepare`), :451 | order_table.rs |
| `Solve::cost` / `Solve::limit` / `Solve::steps` | order_table.rs:310, :328 (`improve`); :247-248, :240, :258, :370 (`step`, `greedy`) | `Solve` |
| `WIDE` (and new `PRICED`) | scan_tests.rs:181, :208 | order_table.rs (test only) |

## Deletes

- The unconditional own-order pricing, order_table.rs:449 (`let mut best = price(net, &d.runs)...?`).
- `quickest_runs`' use of `choose_runs_cost` (:447); the function stays for lines.rs:465-466.
- The scan test's fixed `+ 4` allowance (scan_tests.rs:211), replaced by the counted `PRICED`.
- Nothing else. R77's text, the gate in `commit_line_in`, the fallback and the hop table stay.

## What the player will see

Nothing but speed: a stop click on a normal line shows up sooner, most of all a removal (L3 added about 85 ms to its
apply; guessed 30-40 ms of that goes). No string, control or changelog-worthy rule changes; one changelog item for the
speed is the orchestrator's call at landing ("Stop clicks on long lines show up faster").

**Can a stop land in a different order than L3 gives today?** Yes, in one narrow case: an order from the wider
check's fresh starts (greedy or axis) that the table ranks no better than the clicked order, while the router prices
it more than 0.001 s quicker. The table and router disagree on:
- orders that turn back where no turn exists today: the table adds a flat 20 s (`XO_TIE_S`), the router prices the
  real crossover cycle (`propose_cycle`);
- stations on one-way track, where the estimate guesses each stop's run (`Solve::cost`, the `limited` branch).
Such a line keeps the order as clicked, which is never slower than master's click gives (the every-place pick still
runs). The nearby guess's result always passes (it only takes moves that lower the estimate). The radius change
(step 1) can drop hops longer than the old round trip; step 2 covers the case where the edit itself needs one.
The shape that shows it worst: a line on single track whose quickest order turns back at a station with no turnback
yet. That is the lie DECISIONS.md already records for L3 ("an order that needs a new crossover can be missed");
this plan extends it from "found" to "priced".

## Edit time and derived state

- **Per click, no order wins (sorted line):** today plus the table's warm searches and the solve, minus every router
  pricing L3 added. Router cycles back to master's (scan: "stop click after hover" 7 back toward about 3).
- **Per click, an order wins:** the own order once, each passing candidate bounded.
- **First click after a load or track edit:** the cold table (98 searches on NYC line 1) stays. Not touched here.
- **Hover, station deletes:** unchanged.
- No whole-world scan inside a loop over stops, pairs or lines.
- **Derived state:** none new. The hop table memo is unchanged; `own` and `best` live for one call.

## Done command, measuring, budget

Budget row "Edit speed", plus `--full` (winners can change).
1. **Before coding, on the tree:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_scans_real_nyc -- --nocapture`.
   Write the `T6283 cold table` and `T6283 wide ... baseline` lines into notes/T-6399.md: the split of L3's extra
   (cold table, solve, router pricings).
2. Code, then the same scan test: its budget rows pass and `PRICED` is printed; record the new lines beside the old.
3. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
4. `npm run check --prefix trainworld/app` (no app change; WASM built with `agent_cargo.py wasm` for the bench).
5. `node trainworld/checks/gates.mjs --change fix`
6. **The orchestrator:** one NYC `edit_bench` (`--only stop`) on the tree and one on a b922922ef build, each through
   `bench_hold.ps1`, by its measuring builder.

Tests that must still pass unchanged: `t6283_click_order_does_not_change_the_round_trip`,
`t6283_hover_leaves_out_the_reorder`, `t6283_waypoint_stays_on_a_reordered_line`, and the allowed-change list in
notes/T-6283-plan3.md. Any other expected result that moves: stop and ask (CLAUDE.md).

## Stop rules (each against master's path in the same run)

1. Step 1's scan: the cold table alone takes longer than the scan's `with_order(false)` click (`baseline`): this plan
   can't reach the goal; report the split, and Option 2 goes to her.
2. After the change, the warm click after hover runs more router cycles than `warm_off + PRICED`, or `PRICED` is above
   0 on the scan line while the order doesn't change: report.
3. The edit_bench removal's first frame is still more than 20% over the b922922ef build's in the same session: stop,
   report the scan split; Option 2 goes to her.
4. A test outside the lists above changes its expected result: stop and ask.

## Production files

- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs#WIDE`
- `trainworld/sim/src/track/wasm/scan_tests.rs#edit_scans_real_nyc`
- `trainworld/DECISIONS.md` (the 12-13 T-6283 L3 entry: the router prices only candidates the table ranks ahead)
- `trainworld/notes/T-6399.md` (the scan lines before and after)
- **Read only:** wasm/platforms.rs (`choose_runs_in`, `price_slots`, `commit_line_in`), wasm/route_search.rs.

## Overlap with open trees

- **t6333** has uncommitted changes in net/cycle.rs (the router this plan calls) and 6 lines of wasm/platforms.rs
  (hunks not read). This plan edits neither; a conflict only if t6333 changes `choose_runs_in`'s signature. Its router
  change moves the scan's times, so steps 1-2 and the bench should run after it lands or on the same base.
- **t6392** (runs.rs, net/validate.rs, world/load.rs, save/): no shared file. `autofill_in` (runs.rs) is called, not
  changed.
- **t6395** (ends.rs, net/spread.rs, copy.rs, draw.rs, rebuild.rs, world/ops.rs), **t6398** (schedule.rs,
  world/history.rs, app capLoad), **t6285** (mend_tests.rs): no shared file.

## Estimate

From launches.jsonl and landings.jsonl: T-6314 (+32/-30, fix) 71 min launch to landing; T-6361 (+17/-1) 79 min;
T-6283 L3 (+380/-18) 101 min, of which Astra worked 26.4 min (agent-tokens.jsonl). This plan is about 40-60 lines
plus two scan runs and `--full`: **about 75 min, builder Astra**, then the orchestrator's two edit_bench runs (the
L3 measuring builder took 7 min).

VERDICT: simplest
edit time ok
derived state: none
visible: nothing but speed; a narrow order difference where the table misjudges a turnback or one-way stop
gaps: the cold table on the first click after a load stays (stop rule 1 sends Option 2 to her if it alone misses)

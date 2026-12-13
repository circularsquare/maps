# T-6393 plan: one function prices every reversal (T-6348's L2)

Read-only planning round, 12-13, on master d66f54021, written on top of T-6348 L1's planned end state
(notes/T-6348-plan.md, being built in tree t6348, no sim edits there yet). This task is T-6348-plan.md's L2 in
full; L3 (proposer slots in train seconds, term 10) stays its own task and is not folded in. Terms are diag3's
(notes/T-6342-diag3.md). Rule rows: R21 (one router, stored once), R28 (each turn back costs the turnaround).
Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant

**One small state machine owns what a reversal costs; every reader steps it.** The rule is the sim's (trains stand
it): a reversal off the run's stops, while the run is still fresh from its end (no own stop node passed, no
reversal since), at a shunt, track end or non-stop station, is the run end's own turn (0 s). Otherwise a run end
that cannot turn trains (`turnless`) lends its turnaround once, to a turn point or shunt on a stretch touching it,
off its own stop nodes (0 s). A reversal where the run stops, in order, costs `change_ends(true)`; anything else
`change_ends(false)`. The machine:

- `TurnState` in `net/validate.rs`: today's router bits (`FRESH`, `FRESH_USED0`, `LENT0`, `LENT_K0`, `SEG`) moved
  out of cycle.rs, Copy + Hash so the router's `State` keeps it as its `lend` field.
- Three steps: stopped (at a stop: keeps lent bits and the used flag, sets fresh only at a run end left without
  reversing, clears the stretch flag), passed (no reversal: clears fresh at an own stop node), reverse (off a stop:
  returns a `Turn` and the next state), plus close (the cycle's last step into stop 0: `Bare` only when the way out
  took the free turn and the close reverses, else `RunEnd`; term 7 by design).
- `Turn` is `RunEnd | Lent | AtStop | Bare`; `TurnCosts::of(Turn)` in cycle.rs is the only place a reversal
  becomes seconds (`change_ends` stays the primitive under it).
- Which ends may lend on a stretch: one helper both `Pass::new` (per layer) and the walker (per run) call: the
  first stretch touches the run's start, the last its end, a balloon lap's first and last both touch stop 0.

**Stretches by stop order (term 8).** The walker counts stretches by where the run reaches each stop in order
(stop indices), as the router's layers do, instead of `end_bounds`' node search (first arrival at stop 1's node,
last departure from stop n-2's node). `end_bounds` stays for `lap_kind` and `by_first_stop` only.

**Invariant:** for every run, the walker, the router and the sim reach the same `Turn` for each reversal, because
each asks `TurnState`; L1's assertion (router `cost_s` minus `cycle_cost` within its stop ties, in
`route_cycle_search` and `price_slots`) holds in every test, and the free turns the sim stands (`build_run`, from
`match_run`'s stop indices) equal the free turns `cycle_cost` charges none for (from L1's stop walk) on every run
the tests build.

**Why nothing simpler:** the router prices step by step inside A*, so it can't price a finished path; the walkers
price paths the router never made (base paths, `line_back`, old saves). A shared step function is the smallest
thing both can call. Storing the price on the line was ruled out in T-6348 (goes stale, old saves have none).

## Changes

1. **net/validate.rs**: `TurnState`, `Turn`, the stretch-lend helper, and `run_turns` (the walker: for one run,
   given its stops, path, stop indices, kind, `came_in` and the lent pair, each internal reversal with its `Turn`).
   `end_turns_on` becomes `run_turns` filtered to `RunEnd | Lent` and gains a stop-indices argument; its body goes.
   `end_turns` keeps its signature (balloon_tests.rs calls it at :225 and :333) and computes stop indices with L1's
   stop walk. `open_end_turns` returns both runs' `run_turns` and keeps the lent swap. Doc on `end_turns_on` names
   `TurnState` as the one rule, and drops the "router frees the tail" caveat in favour of `close`'s doc.
2. **L1's stop walk** (the in-order walk L1 adds for term 2): moved beside `run_turns` if L1 left it in cycle.rs,
   so `end_turns`, `cycle_cost` and `lap_price` share it. If L1 made it call `match_run`, nothing to move.
3. **net/cycle.rs `cycle_cost`, `lap_price`**: the per-reversal if/else chains go; each sums `TurnCosts::of` over
   `open_end_turns` / `run_turns` (balloon lap: kind Balloon and `came_in` = the lap's last entry, as now; circle:
   no free turns). `CycleRuns::is_mid_stop` (as L1 left it) is deleted: `AtStop` comes from the stop indices.
4. **net/cycle.rs `Pass::search`**: `bare`, `free_lent`, `lend_ok`, `lent`, the `turn_s` price arms, the close's
   `used0` charge and the lend-update block after the steps are replaced by `TurnState` calls. What the search
   offers (turn moves only at a stop, a lent point or a track end; `locked`, `no_partway`, `may_turn`) stays the
   router's; only prices and next states come from the machine. `no_partway`'s "only a run end's turn" reads
   `Turn::RunEnd` instead of `bare == 0.0`. `Pass::new` builds `lends` with the shared helper.
5. **net/cycle.rs `Pass::next`**: the shunt step's price takes `of(reverse(..))` for a shunt reversal from the
   caller's state instead of `bare`. A far-flavour candidate's `rev_s` maps `free` to `of(RunEnd)` and `!free` to
   `of(Bare)`, never `reverse` on `st.lend`: at a run end's stop `st.lend` is the arrival state (FRESH clear) while
   `stand` already paid `terminus_s`, so `reverse` would charge the turnaround twice (check finding 2).
6. **net/propose.rs `into_cands`**: `stop_s` is the end's terminus (as `search`'s `stand`) plus
   `of(RunEnd)` at an end, else `of(AtStop)`.
7. **service/build.rs `build_run`**: passes `run.stop_idx` (one index per stop, so stretches count every stop in
   order) and `run.away` (passed stops: they bound stretches but a reversal there is not `AtStop`), never the
   filtered `stops_at`, whose shorter list would shift stretch bounds (check finding 1). `run_turns` and
   `end_turns_on` therefore take stop indices for every stop plus the passed ones; L1's walk passes none. Under
   `cfg(test)`, asserts that `end_turns_on` with L1's stop walk lists the same free turns as with its own stop
   indices; on failure print line, run, both lists.
8. **Term 9, only if L1's report stopped on it**: in `route_lap` under `LapMode::Either`, drop a circle-mode lap
   that `lap_kind` calls a balloon, as the balloon-mode lap that `lap_kind` calls a circle is dropped today; the
   balloon search finds the same lap at its balloon price. `lap_kind` stays the one owner of a lap's kind.
9. **Only if L1 kept them**: drop `slot_bound`'s two-turnaround allowance, `route_with`'s margin and retry, and
   `stop_edit_tests.rs` `t6342_near_miss_retries_unbounded`, per T-6348-plan step 6.
10. **docs/track-rules.md** R28: the code column adds `net/validate.rs` `TurnState`. R21's row stays as is (its
    wording ask is pending).

**Router behaviour that changes (sim wins):** the router no longer lends a turnaround at one of the run's own stop
nodes reached out of order (the sim never stood that as lent), and a fresh reversal at a non-stop station that is a
turn point is the run end's turn rather than a lend (both 0 s; only which lend stays free differs).

**Stop rule:** if L1's assertion, the new `build_run` assertion, `balloon_tests.rs` `t5695_run_end_turnaround_counted_once`
or any `t5426_*` test fails, stop and report the line, both costs or lists and which term. Never widen a tolerance
or change an expected value.

## Readers, from a search (master d66f54021)

| Thing | Owner | Readers |
|---|---|---|
| turn bits `FRESH`..`SEG` | cycle.rs:450-459 (moves to validate.rs `TurnState`) | cycle.rs:600, :675, :838, :863, :868-869, :875, :918, :950, :966-978; cycle_tests.rs:242 `t6333_bound_is_a_lower_bound` |
| `end_turns_on` / `end_turns` / `open_end_turns` | validate.rs:612 / :606 / :673 | service/build.rs:187 `build_run`; cycle.rs:1291 `cycle_cost`, :1321 `lap_price`; balloon_tests.rs:225, :333; service.rs:73 (doc) |
| `is_mid_stop` | cycle.rs:346 | cycle.rs:1303, :1332 (both go) |
| `change_ends` | cycle.rs:319 `TurnCosts` | cycle.rs:422 `slot_bound`, :775 `next`, :866, :880, :950 `search`, :1304, :1306, :1333, :1335; propose.rs:205 `into_cands`; order_table.rs:107, :161 (stop-order estimate, stays) |
| `end_bounds` | validate.rs:574 | validate.rs:584 `by_first_stop` (stays), :621 `end_turns_on` (goes) |
| `Pass::lends` | cycle.rs:600, built :671-677 | cycle.rs:868, :977 |
| `lap_kind` on a routed lap | validate.rs:553 | cycle.rs:200 `apply_runs`, :1225 `route_lap`, :1274 `cycle_cost` |

Line numbers are master's; L1 moves cycle.rs lines (per-run stop nodes, the walk, the shunt cache).

## Deletes

- `end_turns_on`'s own walk (the `fresh` / `lend_start` / `lend_end` / `first_in` / `last_out` branches).
- `cycle_cost`'s and `lap_price`'s per-reversal if/else.
- `CycleRuns::is_mid_stop`.
- `Pass::search`'s `bare` / `lent` / `lend_ok` price arms and its lend-update block; the five bit consts in cycle.rs.
- If L1 kept them: the slot-bound allowance, the retry and `t6342_near_miss_retries_unbounded`.

## What the player will see

Almost always nothing. Two rare shapes move by one turnaround (3 min by default): a line whose end station can't
turn trains (a one-way single-track station), where the train turns back further along after passing through,
without stopping at, its next stop's station. Trains there now stand no extra turnaround, as the route planner
already assumed; this can change those lines' timetables on load. And a line the planner rerouted with a "free"
turn back at one of its own stations out of order now pays for it, so it may pick a different route next time it
is rerouted. No new controls or text, no changelog item (a player couldn't name it).

## Edit time and derived state

No whole-world scan and no new per-edit work: the router's per-step work is the same bit logic behind a call, the
walker is one pass over a run's path as today, L1's stop walk is already per `cycle_cost`, and both new
assertions are test only. Derived state: none. Known copy, named for the code health review: L1's stop walk and
`build_run`'s `match_run` both say where a run stops; the `build_run` assertion pins them together (none if L1's
walk is `match_run`).

## Production files

- `trainworld/sim/src/track/net/validate.rs#TurnState#Turn#run_turns#end_turns#end_turns_on#open_end_turns` (plus
  the stretch-lend helper and, if moved, L1's stop walk)
- `trainworld/sim/src/track/net/cycle.rs#TurnCosts#State#Pass::new#Pass::next#Pass::search#CycleRuns::is_mid_stop#cycle_cost#lap_price#route_lap`
  (`route_lap` only for term 9; `slot_bound#route_with` only if L1 kept the allowance)
- `trainworld/sim/src/track/net/propose.rs#into_cands`
- `trainworld/sim/src/track/service/build.rs#build_run`
- `trainworld/sim/src/track/net/cycle_tests.rs#t6333_bound_is_a_lower_bound` (the moved `FRESH`)
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6342_near_miss_retries_unbounded` (only if L1 kept it)
- `trainworld/docs/track-rules.md` (R28 code column)

## Done command and tests

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes and run timings can move), then
`node trainworld/checks/gates.mjs --change refactor`. No new test bodies: L1's two assertions run in every routed
test, the `build_run` assertion in every built run, and the fixtures that pin the rule already exist:
`balloon_tests.rs` `t5426_tallinn_two_way_trunk_lent_turn`, `t5426_lent_reversal_only_from_turnless_end`,
`t5426_heathrow_bare_west_end_lent_turn` (lends), `t5695_run_end_turnaround_counted_once` (term 7),
`perdir_tests.rs` `t5686_shift_click_fresh_matches_add_then_one_way` and L1's `cycle_price_tests.rs` (term 2).
Row: trip figures, sim. The orchestrator runs the NYC figure diff at landing (lines that move most), and the
ignored `belgrade_stop_probe` (scan_tests.rs) once if step 9 runs.

## Estimate

About 60 min Astra: a +120/-130 line refactor of three walkers onto one, plus one or two full-suite runs. Sized on
T-6342's builds (Astra 14.9 min, Opus 6-11 min a run, +197/-44), T-6283's Astra build (9.6 min) and T-5695's
run-end accounting fix (+145/-58); the full suite and a likely second pass for a stopped assertion are most of it.
Add about 15 min if steps 8 or 9 run. Builder: Astra as the orchestrator set (Opus if the first run stops on an
assertion it can't place on a term).

## Check findings (notes/T-6393-check.md, Neon: PASS WITH FIXES)

Both gaps were real and are folded in: `build_run` passes `run.stop_idx` and `run.away` instead of `stops_at`
(step 7), and a far-flavour candidate's price maps `free` to `RunEnd` instead of calling `reverse` on the arrival
state (step 5). None rejected.

Check: PASS WITH FIXES, fixes folded. VERDICT: simplest

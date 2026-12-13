# T-6348 plan: one price for a line's round trip

**Mid-build call (orchestrator 13, 12-13 13:25, recording notes/T-6348-diag4.md finding 2, asked by orchestrator 10 at 11:05):** `wasm/mend.rs` `cycle_line` drops a non-exact line's stored return route (`d.back = None`) when it re-autofills the line's runs, so the return is routed again from the new stops. The stored return was built from the old stop list (stops [A,B,C] to [A,C] kept a back run [C,B,A], and master's timetable still stopped at B on the way back); with one timetable row per RunStop that stale run is refused. Exact lines keep their return as set.

**Mid-build call (orchestrator 10, 12-13 13:35, from r-54701913, T-6013 at service/build.rs:336):** consecutive visits to the same station (a line arriving on one pinned platform and leaving from another, `[6,9,7,7,9,6]` against the list `[6,9,7,9,6]`) share that station's one timetable row: the row takes the first visit's arrival and the last visit's departure, like a terminus's arr/dep on a real timetable. So the invariant is: every RunStop maps to exactly one row, and a row holds one or more back-to-back visits to its station. The station list stays as it is (no merge in `remove_at`).

**Mid-build call (orchestrator 10, 12-13 11:05, from notes/T-6348-diag4.md finding 4, PLAN CHANGE settled: yes):** every RunStop gets exactly one timetable row, asserted in `build_run`'s tests; `return_rows` takes run 1's row association from `build_run` instead of guessing it from list lengths. T-6013's collector gap is on master too, so it is fixed here, not worked around. Design4 otherwise stands.

**Mid-build call (orchestrator 9, 12-13 12:00, her answers on a-2026-12-13-46):** build notes/T-6348-design4.md (her: "okay yeah we need t make these align from the ground up, not from the top down"; "okay awesome"); it supersedes the earlier calls below. On a set stop trains can no longer reach (her: "it definitely shouldnt stay in the stop list, perhaps we can drop it / affected stations from the stop list or just break the line, whichever makes more sense to you"): the line shows as broken, naming the stop, as the track rules already say; the stop is never dropped silently from a line the player set up. This is design4's L3 editor step.

**Mid-build call (orchestrator 6, 12-13 08:00, from notes/T-6348-diag.md):** L1 and T-6393 land as one change in tree t6348. L1's router now reads a stop's serving platforms while `end_turns_on`/`end_bounds` read listed nodes only (the 19 below-stored failures), and the one-way loop is a lend (term 8): both are what T-6393's one `TurnState` owns, and the assertion can't be narrowed. Order in the same tree: (1) a test-only per-reversal ledger, run on three named tests (t3961 line 0, the one-way loop, the corridor pick), written to notes/T-6348.md, to pin which reversal carries the 180 s; (2) settle the corridor slot pick from a slot table (L1's own expectation); (3) build notes/T-6393-plan.md on top of L1's diff, keeping the allowance until the full suite is green. Both task ids land together (`--task T-6348,T-6393`).

**Mid-build call 2 (orchestrator 6, 08:35, design round notes/T-6348-design3.md):** only stops a run serves bound a stretch, for a lend and for ending a fresh departure; a station passed without stopping is plain track (the router's rule; the sim walk changes). This reverses T-6393 step 7 and its check finding 1: `build_run` passes served stops with their `stop_idx` together, `run_turns`/`end_turns_on` take indices only, the `away` argument and passed-stop branch go. Router, `cycle_cost`, `lap_price` and `Pass::*` untouched; the two-sided assertion stays. Timetables move on one shape (a station only one direction stops at, the other passing and reversing beyond it): those trains drop a second turnaround.

Read-only planning round, 12-13, on master 5951c7966. Builds on notes/T-6342-diag3.md (the ten terms) and
notes/T-6342-design2.md (the router change, passed its Neon check, then deferred when T-6342 landed its first build).
Rule rows: R21 (one router, stored once), R28 (each turn back costs the turnaround), D4 and E34 (the slot bound),
E20 (re-split acceptance), D1 (20 s per new crossover, unchanged).

## Simplest model and invariant

**The train's own accounting is the one price.** What a reversal costs is decided once, by the rule the sim already
stands (`end_turns_on` over the run's own stops, and "a turn at a stop the run stops at replaces its dwell"). The
router's step costs, `cycle_cost`/`lap_price` and the sim all ask that one rule. T-6348 as filed ("make
`cycle_cost` match the router") is rejected: `end_turns_on` is the sim's, so trains would stand two turnarounds for
one turn back, breaking R28 (design2).

**Invariant:** for every cycle `route_cycle` returns, `0 <= cost_s - cycle_cost(same input, its runs) <= its stop
ties` (ties: 1.5 + 0.05 + 0.01 s a stop, `slot_ties`), and the same holds against `line_cycle_cost` of the line it
stores (post-`apply_runs` input). Then the slot bound is `best + ties` with no turnaround allowance and no retry.

**Why nothing simpler:** storing the router's price on the line goes stale when a track's speed changes under a kept
line, old saves have none, and base paths and reversed returns (`line_back`) that the router never produced still
need a price. So the store-once here is the rule, not the number. A shared ledger landing first (diag3's L1) is
folded into L1's assertion: a failing assertion prints the term.

## Dwells (T-6361's finding, cycle.rs:368-370): not in this price

`cycle_cost` leaves out mid-stop dwells on purpose. Every comparison it feeds compares routes for the same stations:
D4 slots, E20 re-splits (runs.rs:941), Bridged's 1 s, the detour offer. A flat dwell per stop visit would make
serving a station in only one direction look a dwell quicker, so `settle_lines` would refuse the autofill split
(R50) and a stop click would lean to one-way stops. That is a rule change and a worse game. The tie at runs.rs:941
is E20 working ("no longer"). Two dwell fixes do belong here:
- Term 2: `cycle_cost` and `lap_price` charge `change_ends(true)` (turnaround minus dwell) for a reversal at any node
  of the run's stops (`is_mid_stop`), even out of order where the train doesn't stop and stands the full turnaround.
  The one rule says "at a stop" means where the run stops.
- R21's wording says the price includes dwells. Proposed (Part B row, at most 30 words for `checks/track-rules.mjs`):
  "One router finds each line's quickest full round trip in seconds (running, turnarounds and the listed prices;
  stop dwells left out), and the line stores it once." **Waits on Anita's OK** (ask filed by the orchestrator): the
  L1 worker leaves docs/track-rules.md untouched and puts this wording in notes/T-6348.md.
`real_cost_s` (dwell per stop by count, for loop against open and circle against balloon) stays. It counts passed
stops the sim doesn't dwell at; only fix if L1's check shows it.

## Landings

**L1, one rule for the router and the stored price (Opus, about 75 min).** Waits on t6283b (lands with T-6283 L3)
and t6361 landing: no shared production files, but both trees' tests read `line_cycle_cost` and `resplit_routed`
(sort_stops at lines.rs:184, settle_lines via runs.rs:941), so L1 starts from master after them. t6313 shares no
file or function either; its `lay_input` reads `cost_s` (turns.rs:339), so if t6313 is still open at L1's landing,
the orchestrator reruns turns_tests after the rebase.
1. Test first (fails on master): `cycle_price_tests.rs#t6348_router_price_is_the_stored_price`, the t5348 corridor
   (setup copied from `exact_tests.rs` `t5348_passed_through_return_platform_and_reach_parity`). Adding D to L2
   `[A,C]`: the routed slot `[A,D,C],[C,A]` has `cost_s - line_cycle_cost` within its ties (master: 180 s, one
   `terminus_s`), and the pick is slot 3 bounded and with `Bound::Off`.
2. Second test (fails on master): `cycle_price_tests.rs#t6348_reversal_at_own_stop_out_of_order` on the t5686 line 0
   slot 1 shape (`perdir_tests.rs` `t5686_shift_click_fresh_matches_add_then_one_way`): `cycle_cost` of a run
   reversing at its own stop's node out of order charges the full turnaround (master: 30 s short).
3. `net/cycle.rs#Pass::new#Pass::search`: the `bare` test and the FRESH clear use the current layer's run's own stop
   nodes (run 0 up to `k0`, run 1 after, a lap its own), as `end_turns_on` does (design2's change). Keep two
   per-run node lists in `Pass`; `shunt_walk` takes the same per-run list (term 6, `path_time` already uses it).
   The shunt cache becomes per run (`Successors::shunts` as two parts, indexed by the layer's run, since
   `successors` is keyed by entry only), and the path rebuild after the search passes the same run's list to
   `shunt_walk`.
4. `net/cycle.rs#CycleRuns::is_mid_stop#cycle_cost#lap_price`: a reversal is "at a stop" only where the run stops
   there in order (term 2), found by walking the path against the run's stop list as `build_run`'s `stop_idx`
   does. Term 7 stays as is: `balloon_tests.rs` `t5695_run_end_turnaround_counted_once` must stay green.
5. `net/cycle.rs#route_cycle_search`: under `cfg(test)`, when it searches without candidates, assert the invariant
   against `cycle_cost` of the same input on every return. It goes there, not in `route_cycle`, because
   `route_cycle_bounded` calls `route_cycle_search` directly, so bounded searches are checked too (terms 3, 5, 6, 8,
   9 in every test). `wasm/platforms.rs#price_slots`: under `Bound::Check` assert it against
   `line_cycle_cost(routed)` (term 4). That needs the cycle's `cost_s` carried out: `route_under`/`route_with`
   return it and `route_on_track` passes it on (`route_existing` drops it). On failure print line, slot, both costs
   and the ties.
6. If the full suite passes: `net/cycle.rs#slot_bound#route_with` drop the `2 x change_ends(false)` allowance and
   the `DEFAULT_TURNAROUND_S` margin and its retry; delete `stop_edit_tests.rs` `t6342_near_miss_retries_unbounded`
   with the retry (it pins the retry: `slot_bound(0.0)`, two `RouteCycle` calls; `t6342_bounded_pick_matches` and
   the new tests cover the bound); DECISIONS.md drops T-6342's pricing lie.
7. `net/validate.rs#end_turns_on` doc: it is the router's rule too. R21's wording goes in notes/T-6348.md only (above).
**Stop rule:** if either assertion fails on a term other than 2, 3 or 6, stop and report the line, both costs and
which term; keep the allowance; L2 takes it. Never widen the tolerance.

**L2, one owner in code (Opus, about 60 min).** After L1. Move the reversal rule into one function in
`net/validate.rs` (a fresh run-end turn off the run's own stops at a track end, shunt or station; a lend from a
turnless end on the stretch next to it; else `change_ends(at a stop)`). `end_turns_on` (so the sim),
`cycle_cost`/`lap_price` and `Pass::search`'s `bare`, `lent` and FRESH steps call it; `propose.rs#into_cands` and
the candidate `rev_s` (cycle.rs `Pass::next`) take their price from it. Fixes whatever L1 stopped on (likely term 8,
lends by stretch against `first_in`/`last_out`; term 9, lap kind). L1's assertions are the test. Drop the allowance
here if L1 couldn't. `end_turns` keeps its signature: `balloon_tests.rs` calls it directly at :225 and :333.

**L3 only if needed (Sonnet, about 30 min):** term 10, score proposer slots as `cycle_cost` of their runs plus 20 s a
laid crossover so ties don't rank slots. Skip if L1 or L2 already made it moot.

## What the player will see

A clicked stop always goes on the quickest slot (the rare "a few seconds slower" case T-6342 shipped with goes). A
line whose quickest round trip turns back at a station only its other direction stops at may take that route when it
is next rerouted, up to one turnaround (3 min by default) quicker; trains already stood one turnaround there, the
planner charged two. Stop clicks on big saves get a little quicker (less slack in the bound). Stored lines don't move
on load. No new controls or text.

## Readers, from a search (master)

| Thing | Owner | Readers |
|---|---|---|
| router step price, `cost_s` | net/cycle.rs `Pass::search` (:794 bare, :808, :878, :897) | cycle.rs:263, :1003, :1093, :1155; runs.rs:534 `autofill_in`; detour.rs:98, :113 `check_detour_offer`; platforms.rs:706, :736 `price_slots`; turns.rs:339 `lay_input` (t6313); vias.rs:288, :364 `via_slot`; impact.rs:53 `capture`, :281 `rederive_ops` |
| stored price | net/cycle.rs `cycle_cost` :1188, `lap_price` :1245 | route_search.rs:25 `line_cycle_cost` (platforms.rs:700, lines.rs:184 `sort_stops` t6283b), :33 `line_real_cycle_cost` (:117, :132 `turn_offers`); runs.rs:935, :939 `resplit_routed`; impact.rs:280 |
| reversal rule | net/validate.rs `end_turns_on` :609, `open_end_turns` :670 | service/build.rs:187 (stands 0 at :295); cycle.rs:1218, :1248 |
| `change_ends` | net/cycle.rs `TurnCosts` :319 | cycle.rs:422, :703, :794, :808, :878, :1231, :1233, :1260, :1262; propose.rs:205; order_table.rs:101, :144 (stop-order estimate, stays) |
| slot bound | cycle.rs `slot_bound` :421, `route_with` :260-264 | `route_under` :236 (platforms.rs `route_on_track`) |

## Deletes
- `CycleInput::slot_bound`'s reversal allowance and `route_with`'s turnaround margin and retry (L1 if green, else L2).
- `Pass::stop_nodes` as a whole-cycle set (L1).
- `stop_edit_tests.rs` `t6342_near_miss_retries_unbounded`, with the retry it pins.
- DECISIONS.md's T-6342 pricing-lie paragraph, replaced by one line on the router pricing a turn as the train
  stands it.

## Edit time and derived state

No whole-world scan; the per-run node lists are built once per `Pass` beside today's one. The assertions are test
only. Derived state: none.

## Production files

- L1: `trainworld/sim/src/track/net/cycle.rs#Pass::new#Pass::search#Pass::next#Successors#CycleRuns::is_mid_stop#cycle_cost#lap_price#route_cycle_search#slot_bound#route_under#route_with`,
  `trainworld/sim/src/track/net/validate.rs#end_turns_on` (doc), `trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track#route_existing`,
  `trainworld/sim/src/track/net/cycle_price_tests.rs#*` (new, mod line in cycle.rs; cycle_tests.rs is t6283b's),
  `trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6342_near_miss_retries_unbounded` (deleted; t6283b also
  edits this file, so L1 lands after it), `trainworld/DECISIONS.md`, `trainworld/notes/T-6348.md` (R21 wording).
- L2: `trainworld/sim/src/track/net/validate.rs#end_turns_on#open_end_turns`, `trainworld/sim/src/track/net/cycle.rs#Pass::search#Pass::next#cycle_cost#lap_price`,
  `trainworld/sim/src/track/net/propose.rs#into_cands`.

## Done command and budget

`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move), then the ignored
`belgrade_stop_probe` (scan_tests.rs) bounded against `Bound::Off` in one run, then
`node trainworld/checks/gates.mjs --change fix`. Row: trip figures, sim. The
orchestrator runs the NYC figure diff at landing (lines that move most).

## Estimate

L1 about 75 min, L2 about 60, L3 about 30 if run: about 2.5 h, as filed. Sized on T-5695 (39.7 min Sonnet, a
run-end accounting fix), T-6342's runs (6-15 min each, Opus and Astra) and design2's 45 min Astra guess for step 3
alone. Builder: Opus for L1 and L2 (a quiet wrong price survives), Neon if the orchestrator prefers it for track work.

## For Anita (an ack, not an ask)

"A line can now turn back at a station only its other direction stops at, when that makes the round trip quicker.
Trains already took one turnaround there, but the route planner charged two." Plus the NYC figure diff's numbers.
Separately, an ask (filed): R21's new wording saying stop dwells are left out of the round trip price, as the code
always did. Nothing waits on it except the docs edit.

## Check findings (notes/T-6348-check.md, Neon: PASS WITH FIXES)

All five gaps were real and are folded into L1: the retry test deleted with the retry (step 6), the shunt cache made
per run and the path rebuild given the run's list (step 3), `cost_s` carried out to `price_slots` (step 5), the
invariant assert moved into `route_cycle_search` so bounded searches are checked (step 5), and the gates command
added (done command) with L2 keeping `end_turns`' signature for its two direct test readers. The R21 wording was
taken in a shorter form to fit the 30-word row limit, and moved to an ask; the worker doesn't edit track-rules.md.
None rejected.

## Tasks to file (L2 and L3 as their own)

- **L2**, line track-simplify, P2. Title: "One function prices every reversal". Context: T-6348 L1 makes the router
  and the stored round trip agree by test; the reversal rule still lives in three places (`end_turns_on`,
  `cycle_cost`/`lap_price`, the router's steps). Move it into one function they all call, and fix any term L1 stopped
  on (lends, lap kind). After T-6348 L1. Goal: A turn back has one price in the code, so the route planner and the
  trains can't drift apart again.
- **L3**, line track-simplify, P3. Title: "Proposed crossover slots ranked in train seconds". Context: after T-6348
  L1, a stop click still ranks slots needing a new crossover by the router's own seconds, platform tie-breaks
  included, beside other slots in stored seconds. Score them as the stored price plus 20 s per crossover. File only
  if L1 and L2 leave it open. Goal: Every slot of a stop click is compared in the same seconds.

Check: PASS WITH FIXES, fixes folded. VERDICT: simplest

VERDICT: simplest
Aligning `Pass::search`'s `bare` check and `FRESH` clear ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L752), [cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L853)) with `end_turns_on`'s per-run stop list ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L624-L630), shared by `cycle_cost` and [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L187)) establishes one cycle coster, deletes `slot_bound`'s ad-hoc reversal repair term, and folds T-6348 cleanly. Skipping only `Err(_) if cut` fixes review finding 1 without extra state.

2. edit time ok
Checking `self.c.runs[usize::from(ku > self.k0)].contains(&n)` scans a smaller slice than `self.stop_nodes` (one run instead of both runs plus Auto stand-ins), with no new scan or allocation. Dropping the `2 * change_ends(false)` (360 s) slack from `slot_bound` tightens pruning. Narrowing `_ if cut` to `Err(_) if cut` only invokes the proposer on the rare `Ok(routed)` that fails `on_track_ok`, matching master.

3. derived state: none
T-6342 L1 redo adds no cached or derived state (and removes the reversal-term workaround). (L2's one-entry kept pick is tracked separately in T-6345.)

4. visible: when next rerouted, a line can now turn a run end at a station only its other direction stops at (or an Auto stand-in's `serves`), making its round trip up to one turnaround quicker with trip figures following (ack drafted in [T-6342-design2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6342-design2.md#L50), plus NYC figure diff at landing), alongside E34's rare different slot (already decided 12-11).

4b. limits: ok
Both stop rules compare against `Bound::Off` in the same run ([T-6342-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6342-plan.md#L97-L100)) or assert the admissibility invariant `0 <= cost_s - line_cycle_cost <= tie sum + 1e-6` with no slack added ([T-6342-design2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6342-design2.md#L42-L45)). Removing the router's extra `change_ends(false)` charge is explicitly justified: no train stood that turnaround in [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L187) / [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L295), and it broke R21 and bound admissibility.

5. gaps: none (minor notes for the worker)
- **Readers:** `git grep` matches [T-6342-design2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6342-design2.md#L19-L25) except `route_cycle` omits `detour.rs:95, :112` and `impact.rs:53` (both already appear in the `cost_s` row directly above) and `cost_s` omits `cycle.rs:940` (`route_cycle_under`, already in scope). `end_turns_on` and `cycle_cost` readers match.
- **Done command & callers:** `agent_cargo.py test --full` + Belgrade probe rerun + NYC figure diff at landing (per [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L170)); T-6348 closes with this landing. No edit-pricing step added after edits.
- **Fixture / edge-case watch-outs:**
  - In `t6342_end_turn_at_other_runs_stop_priced_once`, use `platform_stop` on exact L2 (as [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L1966-L1990) does) so `stop_tie == 0.0`; an Auto `add_stop` can carry a 1.5 s `unaimed` tie in `cost_s` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L699)).
  - If any fixture reverses out-of-order (`!at_stop`) at a dead-end mid stop, `Pass::search` charges `change_ends(false)` while `cycle_cost` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1152-L1153)) checks `is_mid_stop` and charges `change_ends(true)` (a `dwell_s` gap); check 1's stop rule will catch it immediately if it occurs.
  - Review nit 4's second item (a dedicated test for `Ok(routed)` failing `on_track_ok` when `cut == true`) relies on `Bound::Check` across the full suite rather than a new unit test.

CHECK: PASS

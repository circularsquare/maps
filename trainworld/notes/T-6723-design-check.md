VERDICT: simplest
Both faults are separate and each is solved in one place with no extra state or repair pass: Landing A (T-6736) runs `Capacity::fill` ([capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L330-L386)) a second time only when a wanted line has a non-capping use (`!caps`), charging that use at its pass-1 rate instead of `net.line_tph`; progressive filling cannot do this in one pass because it cannot take a rate back. Landing B (T-6723) uses one signed 1% probe (`dir` from the already-computed `sign` in [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1048)) through the same `fill_rates` and one signed `rise = (probe - trip) / frac` formula, which handles both sides of the capacity corner without a second probe solve.

2. edit time ok
Landing A adds a second pass over `self.res` inside `Capacity::fill` only when a wanted line crosses a tram (`!self.caps(r, u)` at [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L349)); saves without tram-over-train crossings do no extra work, and `sc.fill` is negligible next to `update_scoped`. Landing B adds no extra solves or scans beyond the tree's `fill_rates` (which already cut World Sandbox edit rounds 407 -> 125).

3. derived state: none
Pass 1's rates in `Capacity::fill` and `dir`/`frac`/probed rates in `settle_counts` are local scratch; no fields are added to `Network`, `Service`, `Capacity`, or `TrackWorld`.

4. visible: as asked
Landing A makes trams at train crossings match the documented T-3032 rule ([track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1298-L1302)); Landing B speeds up edits near full track with unchanged T-517 sharing rules. No new controls or player text.

4b. limits: ok
Both stop rules compare old vs new back to back in the same native binary under a temporary `#[cfg(test)]` toggle (no fixed speed or memory numbers), and no penalty, rule, or existing test expectation is removed or loosened (`FULL_RHO` stays `0.9999` at [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L616)).

5. gaps: two minor items in Landing A:
- **Unlisted `.caps(` readers:** the plan's readers list ([T-6723-design.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6723-design.md#L99-L100)) omits two callers of `Capacity::caps`: [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L764) and [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1267-L1268) (`reshare_full`). Both read stored rates rather than wants, so neither needs to change. All callers of `Capacity::fill` ([settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1135), [settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L1319), [capacity/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/tests.rs#L1099), [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L2032-L2033)), `probe_trips`, and `SETTLE_UPDATES` match the plan.
- **Pass-2 `sides()` check in `Capacity::fill`:** at [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L340-L346), `sides(...)` reads `rate(l)` before the user loop. In pass 2, if a crossing train's pass-1 rate was cut to `0.0`, `sides()` should read its pass-1 rate (not `want[s].1`) so the crossing is treated as inactive per T-3894 instead of still capping the tram.
- Done commands (`agent_cargo.py test --full` and `gates.mjs --change fix`), fixture stop rule (`tram_over_train(true)` in [tram_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tram_tests.rs#L259-L283) is double track so its train limit may exceed 15 tph, which the plan explicitly guards with a stop rule), and edit pricing (untouched) are covered; no off-by-default setting is added.

6. Neither T-6736 nor T-6723 carries a goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L764-L772).
goals: none further away
Track (T1–T9), Lines (L1–L4), and Demand (D1–D5) are untouched; Performance (P1–P3) improves or stays parity-gated by the paired load/edit stop rule.

CHECK: PASS WITH FIXES

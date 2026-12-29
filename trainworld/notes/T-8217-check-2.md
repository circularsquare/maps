VERDICT: simplest

1. **Simpler model & rule:** No simpler model exists — one `MORE_PLACES` (15) counter in [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L365-L415) with no new files, fallbacks, or refusals.
   rule: Placing a waypoint by a free click searches places by least estimate first and stops 15 places after the first full round trip it finds; exceptions: none.

2. edit time ok
   Strictly cuts work in `run_pass1` (down to 12–18% of states in places on the five far cases in [e168.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/track-lead/e168.py#L1-L25) and [T-8217-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8217-plan-2.md#L11-L18)), with no new scans or bypassed gates.

3. derived state: none
   Only a local loop counter in [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L373-L400); nothing is stored or refreshed after edits.

4. visible: as asked
   No new UI, refusal, or warning; only faster far-waypoint placement (within ~1% trip time).

5. limits: ok
   No fixed speed or memory stop rule (uses 1% trip-time comparison against limit-off and `edit-work.mjs` against master); no refusal removed or track rule row rewritten.

6. gaps: four items to fix in the plan before launch
   - **`Bound::Check` conflict ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L417-L439)):** Gating `MORE_PLACES` on `only when bounded` ([T-8217-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8217-plan-2.md#L26)) breaks `on_track`'s standing `Bound::Check` assertion (`run_pass1(true, last)` vs `run_pass1(false, last)`), which panics whenever any test has >15 places and a later place is quicker. Specify how `Bound::Check` should handle `MORE_PLACES`.
   - **`RouteCost::past` (built vs unbuilt track) & post-crossover `on_track(last)` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L396-L400), [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L458-L460), [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L486-L492)):** Counting `MORE_PLACES` from the first `keeps_back` trip cannot lose a `keeps_back` trip, **but** if that first trip has `cost.past == true` (waits on unbuilt track), stopping after 15 places can miss a built-track (`!past`) trip at place 16+. That defeats `may_hide(b.cost.past, near)`'s retry (line 459) and causes `on_track(last).filter(|b| !RouteCost::may_hide(b.cost.past, last))` (line 488) to drop the `past` trip and fall back to laying new crossovers (`best3`) even when a built-track trip existed. (Waiting for `!past` would disable the cap on planned-track waypoints, where every trip is `past`, so state explicitly whether this is accepted as part of the lie or guarded when the waypoint's own track is built.)
   - **Hover vs click, `left_out`, three limits, and entry to crossover pass (all ok):** `Hover::step` ([hover.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/hover.rs#L169-L203)) replays `ViaTripAsk` deterministically and aborts `run_pass1` on pause, `waits_before_trial()` closes `Hover` before `try_places`/`left_out` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L72-L89)), and `reach < last` still continues to the next limit when `quickest.search_limit() + 2 * TIE_S >= reach` (line 402). Entry to the `best3` crossover pass (line 465) is unaffected because `on_track(near)` returns `None` only when no `keeps_back` trip was found at all (so the counter never started).
   - **Worker script path & master baseline:** [count.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8217/count.mjs#L10) hardcodes `.tw-trees/t8217` and writes into `scratch/t8217/`, which [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L684-L697) refuses to run via `node` from any other tree name; instruct the worker to copy/adapt it into its own scratch folder. Also add master's baseline result for `edit-work.mjs` (typical and big) since the plan runs it ([T-8217-plan-2.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8217-plan-2.md#L35)).

## Goals

- No goal id in `T-8217`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L83)).
- goals: none further away (checked all rows in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58); no new refusal or rollback, and a <=1% search-budget approximation documented in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1978-L2001) matches existing `near_limit` detail behind R53).

CHECK: PASS WITH FIXES

VERDICT: simplest

1. Nothing is built twice between [T-8115-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8115-plan.md#L67-L78) and [T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L12-L16): T-8115 owns `near_limit`, `price_vias`'s three-step order, `ViaAsk.auto_crossovers`, and `try_via`'s fallback, while T-7805 adds `cut_off` from a piece's track ([cut_off.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cut_off.rs#L234)) and bounds the crossover step (`best3`, [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L449-L470)), dropping item 2 if the first count shows it isn't needed.
   rule: A waypoint goes in the hop giving the quickest round trip (existing track up to twice the least time, then new crossovers, then existing track without a limit, preferring a trip that keeps the return run), and if no route can reach it, it goes in with the line broken; exceptions: none.

2. edit time risk: first count's stop condition is stale and unclear under T-8115's three-step order.
   Point 1 ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L12)) counts 227:5248 "each step apart" on master with T-8115 in, but "Checks" ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L59)) still refers to the old two-pass split ("If pass 1 is most of it and its `cut_off` says 'may be', item 2 won't help enough: stop and report the two counts"). Under T-8115 there are three steps (bounded existing track `<= 2*least`, crossovers, unbounded existing track), and Point 2 moves `cut_off(None)` to *before* step 3, which doesn't even run on 227:5248 because crossovers find a trip. Fix: state the stop condition for the three steps — stop and report if step 1 (bounded existing track) is most of the work (neither item 1 nor item 2 touches step 1), and state the drop-item-2 threshold on step 2 / total without a fixed second count.

3. derived state: none
   `cut_off` is computed on demand ([cut_off.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cut_off.rs#L226-L269)) and `HopBounds::scoped` is an existing stack-scoped cache dropped on exit ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L358)).

4. visible: as asked
   None of the four points add or change strings, rule rows, or route answers ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L12-L16)).

5. limits: fixed speed number in point 4, and the `1/28` Done ratio breaks once T-8115 is on master.
   - Point 4 ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L16)) uses a fixed time ("If 227 on 5248 is under about 2 s there already, item 2 is dropped"); express it against master's own-way hover on line 227 in the same run instead.
   - Point 4 also keeps "Done" ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L66), `at most 1/28 of master's work`, calibrated from pre-T-8115 `459 G / 16 G`) against post-T-8115 master; if T-8115 already cuts 227:5248 on master, `1/28` becomes arbitrarily tighter than `16 G`. Fix: express both the drop-item-2 threshold and Done for 227:5248 relative to master's own-way hover on line 227 in the same run (matching how 35:4075 compares to line 35's own-way hover).
   - No penalty, rule, refusal, or test limit is removed; 0 track rule rows changed.

6. gaps: three small fit issues in point 2 and Production files (point 3 fits T-8115 cleanly).
   - Point 2 ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L13)) puts `cut_off` on existing track alone "only before the last search without a limit". When `auto_crossovers` is off, T-8115 keeps today's order ([T-8115-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8115-plan.md#L73)), where the unbounded existing-track search is pass 1's `INFINITY` reach *before* crossovers, not the last search; phrase it as "before any unbounded existing-track search (no: skip it)".
   - Point 2 works best if `cut_off` with crossovers runs in `via_slot` before `price_vias` (wrapped in `hover.step`, like `cut_off_step` at [cut_off.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cut_off.rs#L226-L228)), so a disconnected one-way piece doesn't also run the `opposite` `price_vias` call ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L279-L288)). `try_via`'s T-8115 fallback ([T-8115-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8115-plan.md#L76-L78)) does not conflict: `cut_off` with crossovers returns `Unrouted` before `try_via` is called.
   - Point 3 fits T-8115: `propose_cycle_under` ([propose.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/propose.rs#L554)), `cycle_floor` over new crossovers ([aims.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs#L377-L379)), and `without_plats` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L404)) all exist and share `HopBounds::scoped`.
   - Production files ([T-7805-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7805-plan.md#L53)) still names `net/cycle.rs#cut_off`; on master `cut_off` is in [cut_off.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cut_off.rs#L234).

## Goals
No goal tag on [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L91).
goals: none further away

CHECK: PASS WITH FIXES

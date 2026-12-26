1.
VERDICT: simplest
Replaces all three `edge_cost` sums ([crossovers.rs:1439](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/crossovers.rs#L1439), [crossovers.rs:1632](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/crossovers.rs#L1632), [detour.rs:282](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/detour.rs#L282)), the duplicate cash pre-check, and `cash_before` with the single existing pricing engine (`TrackWorld::trial` for offers, `commit(op, EditMode::charged())` for finalization), keeping no old path beside it.
rule: Every price shown for a crossover—in an offer, on the Build tab, when constructing, or in a not-enough-money notice—is the full rise in network cost including its end junctions; exceptions: when finalizing on built track is short of money and also needs to buy trains, the short-money notice includes the trains (keep: `commit_edit` charges construction and trains together, so that is the cash needed to succeed).

2. edit time ok
`price_laid` runs `TrackWorld::trial` only when `verified && !self.auto_crossovers && self.dry.is_none()`, so never on hovers or with automatic crossovers on. `laid.ops` from `lay_input`/`lay_specs` holds only splits, edges, nodes, conns, and laid ops ([manual_crossover.rs:525-527](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/manual_crossover.rs#L525-L527), [ops.rs:5-17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/ops.rs#L5-L17)), which satisfy `has_other_cost_op == false` and `op_moves_linked_station == false` ([history.rs:1908-1929](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1908-L1929)) with `t.stations` empty, taking `Network::partial_cost` ([history.rs:340-359](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L340-L359), [costs.rs:415-444](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/costs.rs#L415-L444)) with zero `Scan::TotalCost` scans. Finalization removes a pre-check and adds no work (`commit` already uses `kept::PriceReader`, [edits.rs:123-127](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L123-L127)).

3. derived state: none
`CrossoverOffer.price` already exists and is transient for the pending modal; no new cached or stored state is added.

4. visible: as asked
Offers, short-money notices, and the "Built" notice (no longer double-counting trains, since `finalizeLineCrossovers` has no `constructionNotice` in [editTraits.ts:142](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/editTraits.ts#L142)) all match T-7899's goal with no new strings or UI controls.

5. limits: ok
No fixed speed or memory stop rules, no removed penalties/rules/test limits, no removed or loosened refusals, and no track rule row changes. The one expected-result update in `t6340_built_automatic_crossover_moves_charged_as_new` ([reach_tests.rs:214](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L214)) is explicitly approved for the double-counted trains fix.

6. gaps: one minor unlisted reader (no breakage)
- **Readers:** `CrossoverOffer.price` is read only by `crossover_offer_info` ([crossovers.rs:1665](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/crossovers.rs#L1665)) -> `clock.worker.ts:766` -> [crossoverOffer.ts:85-89](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/crossoverOffer.ts#L85-L89). For `finalize_line_crossovers`, Section 6 omits `finalizeBeforeSave` ([clock.worker.ts:668-674](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L668-L674)), which reads `res[0]`, `res[5]`, `last_charge()`, and `last_train_charge()`; nothing breaks because the 6-element layout and `last_charge()` ([snapshot.rs:17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L17)) are unchanged. All other Rust test callers of `finalize_line_crossovers` ignore `res[1]`/`res[3]` except `t6340`.
- **Master/tree claims, commands, budget:** Verified `sketch_pending` ([crossovers.rs:1513-1520](file:///C:/Users/anita/projects/maps/.tw-trees/t7892/trainworld/sim/src/track/wasm/crossovers.rs#L1513-L1520)) pushes only to `laid.sketched` (not `laid.ops`), `Scan::TotalCost` exists ([mod.rs:122](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/mod.rs#L122)), `--area track --fix` is valid ([changelog.py:58](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)), all four done commands and `changelog.py add` are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py), and the 1 game run + screenshot + Rust tests fit the App logic / sim budget.
- **Tests:** Only existing tests are extended (`t5055_...`, `t5420_...`, `t6340_...`), so unnamed track test count does not increase. No standing game checks or new off-by-default modes are added.

## Goals

No goal tag in T-7899's head tag ([TASKS.md:698](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L698)).
goals: none further away
Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no new refusal or rollback is added (`commit(op, EditMode::charged())` already refused on short money at the true price), and edit/load/trip performance is unaffected.

CHECK: PASS

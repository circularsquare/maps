No other reader of `CrossoverOffer.price` or `finalize_line_crossovers` is left wrong or inconsistent by the plan.

Checked (all unaffected or already named):
- `finalizeBeforeSave` in [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L666-L675) is an unnamed caller of `finalize_line_crossovers`, but it reads only `res[0]`, `res[5]`, `last_charge()`, and `last_train_charge()`, all of which keep their existing meanings (including cleanup-only refusals, where `edits.rs:377` zeroes `last_trains` and `self.last` keeps cleanup's 0 charge).
- [buildSound.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/buildSound.ts#L64-L66) checks only `a.ok && (a.crossovers?.built ?? 0) > 0`.
- [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L734-L812) and [regionMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionMoney.ts#L63-L83) (`bookTrains`, `bookCharge`, `chargeShares`) are unchanged; the `trainsBought` notice overlap is already noted in the plan.
- [ConstructButton.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/ConstructButton.tsx#L13-L28), `blueprint_quote` / `construct_cost` / `line_costs` ([money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L292-L463)), and manual crossover hover previews ([draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L316-L321)) already go through `trial`/`trial_with_bill`; [TrackInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrackInspector.tsx#L46-L66) reads per-edge `e.cost` ([snapshot.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/snapshot.rs#L707)) like every other track piece.
- Tests and checks (`tram_tests.rs`, `turns_tests.rs`, `reach_tests.rs`, `detour_tests.rs`, `edit_bench.mjs`, `lib.mjs`, `t5495-clock-msg-table.mjs`) only read unchanged slots aside from `t6340`'s `finalized[1]`, which the plan approves changing.
- Buses have no crossovers; trams share the same planners and finalize path.

MISSED: none

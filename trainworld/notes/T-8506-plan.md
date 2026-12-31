# T-8506: monorails cost half as much per train to run

Orchestrator, 2026-12-30. Anita: "okay sure", to: from $4 to $2 a km per train, the $2.50 per car stays. Why: monorail cars hold fewer riders than a Train's at the same cost, and real monorails are often cheaper to run overall. Table and source: the new modes planning session, 12-30 15:19.

- `run_train_km` of `MONORAIL` in `sim/src/track/params.rs`: 4.0 to 2.0. `run_car_km` stays 2.5. Nothing else about monorail changes.
- **What trains pay towards track upkeep is worked out from the running cost** (`wearShare`, `app/src/game/runningCost.ts`; T-8489's plan names it): look whether halving the per-train part moves upkeep for monorail, and keep upkeep per train-km as it is today. Say in the report what you found.
- Every place that states the figure by hand (docs/track-and-service.md, tests, the Modes window's table reads the export). The wiki reads `params.rs`, so its table follows; read the sentence around it.
- Tests with a monorail running cost: the expected number changes from the 4.0 rate to the 2.0 rate (approved); list each, old and new.
- No changelog item if monorail isn't in a published version (it is new in 0.6).

## Production files

- `trainworld/sim/src/track/params.rs#MONORAIL`
- `trainworld/app/src/game/runningCost.ts` (only if upkeep would move)
- `trainworld/docs/track-and-service.md`

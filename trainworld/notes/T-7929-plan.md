# T-7929: a line stores the train type the player picked

This is part A of notes/T-7581-landing4-plan.md: read that plan first. Its rule, "The model", "Saves", section "A: the pick in the sim (T-7929)" and the runs listed for A hold here.
Its check (notes/T-7581-landing4-check.md, 12-26, VERDICT simplest) covers all three parts; its fixes are in the plan.

Build part A only. B (T-7927) and C (T-7928) follow, one after the other, each in its own landing.
Done when: a line keeps the player's pick (Train, Metro, Intercity, HighSpeed) through a save, a load and an undo; a save with neither new type keeps its bytes; no player can pick the two new types yet.
Opus, about 50 minutes. T-7959 (ramps stored on the track) landed just before: net.rs, net/edit.rs, net/store.rs, save.rs and save/decode.rs are newer than the plan's line numbers, so find each place by its name.

## Master's held saves

56ce171d5, 12-27: "11 saves, 407 running lines, 0 failures" (--landing, save level 18). Yours must read the same.

## Production files

- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/app_tables.rs#*`
- `trainworld/sim/src/track/net.rs#LineData`
- `trainworld/sim/src/track/net/edit.rs#*`
- `trainworld/sim/src/track/net/store.rs#*`
- `trainworld/sim/src/track/net/service.rs#*`
- `trainworld/sim/src/track/passing.rs#*`
- `trainworld/sim/src/track/save.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#*`
- `trainworld/sim/src/track/save/decode.rs#*`
- `trainworld/sim/src/track/wasm/touched.rs#line_stamp`
- `trainworld/sim/src/track/wasm/money.rs#*`
- `trainworld/sim/src/track/wasm/rebuild.rs#*`
- `trainworld/sim/src/track/wasm/service.rs#line_mode`
- `trainworld/sim/src/track/wasm/bus.rs#*`
- `trainworld/sim/src/track/bench.rs#*`
- `trainworld/sim/save-levels/T-7929.level` (new)
- `trainworld/sim/src/bin/realsave.rs#*`
- `trainworld/app/src/game/trackSpecs.ts#*` (generated)
- `trainworld/docs/track-and-service.md`

Beyond these: the tests that set the old fast flag (capacity, overtake, track, tram, cycle, save, balloon, built_day, fleet), a rename only.

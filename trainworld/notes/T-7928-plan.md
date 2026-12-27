# T-7928: stop time and turnaround come from the train type

This is part C of notes/T-7581-landing4-plan.md: read that plan first. Its rule, "The model", "Saves", section "C" and the runs listed for C under "For all three" hold here.
Its checks (notes/T-7581-landing4-check.md and T-7581-recheck.md, 12-26) cover all three parts; their fixes are in the plan.

Build part C only. T-7927 is in.
Done when: a line stores neither time, only the older tram lines turn in 2 minutes instead of 3, everything else is as on master, and grep finds no `dwell_s` on a line and no `bump_tram_dwell`.
Opus. Line numbers in the plan are from 12-26: T-7959, T-7983 and the part before this one moved them, so find each place by its name.

## Master's held saves

Master at 362a8556b (T-7929 in), 12-27 03:02: "11 saves, 407 running lines, 0 failures". polska-day-15922 line 24 (41 stops to 22) is pinned and accepted, so it doesn't count as a failure. T-7927 changes no figure, so your tree must read the same.

## Production files

- `trainworld/sim/src/track/capacity.rs#*`
- `trainworld/sim/src/track/gap_pass.rs#*`
- `trainworld/sim/src/track/net/cycle.rs#of#without_plats#line#change_ends#append_layers#real_cost_s#trips#stand#plain_cycle#fixture_path#mirror_of#route_lap`
- `trainworld/sim/src/track/service/build.rs#*`
- `trainworld/sim/src/track/service.rs#*`
- `trainworld/sim/src/track/timing.rs#*`
- `trainworld/sim/src/track/wasm.rs#*`
- `trainworld/sim/src/track/wasm/snapshot.rs#*`
- `trainworld/sim/src/track/net.rs#*`
- `trainworld/sim/src/track/net/store.rs#*`
- `trainworld/sim/src/track/net/service.rs#*`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/bus.rs#*`
- `trainworld/sim/src/track/wasm/ferry.rs#*`
- `trainworld/sim/src/track/wasm/rebuild.rs#*`
- `trainworld/sim/src/track/save/encode.rs#*`
- `trainworld/sim/src/track/save/decode.rs#*`
- `trainworld/sim/src/track/params.rs#*`
- `trainworld/sim/src/track/bench.rs#*`
- `trainworld/sim/src/track/wasm/order_table.rs#*`
- `trainworld/sim/src/bin/frontier.rs#*`
- `trainworld/sim/src/bin/realsave.rs#*`
- `trainworld/app/src/game/newLine.ts#*`
- `trainworld/app/src/workers/clockEdits.ts#*`
- `trainworld/docs/track-and-service.md#Trains and lines`
- `trainworld/wiki/stop-times.md`
- `trainworld/sim/save-levels/T-7928.level` (new)

Beyond these: tests that only follow a rename.

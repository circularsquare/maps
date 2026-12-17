VERDICT: simplest
`LineSvc::carries_on` and `LineSvc::after` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L207), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L451)) are already the single owner; passing an explicit per-`(line, dir)` continuation target removes all four existing circle guesses (`wrapS`, `period_net`, `busmerge::layout`, `Search::new`) and handles split asymmetric lines (`L` -> `L:back`) without extra mapping.

edit time ok
`line_runs_on` is O(1) per line, `packService` ([demandPack.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPack.ts#L149-L165)) builds `on` in its existing line loop, `subNetwork`/`reachView` renumber in O(lines), `build_graph` adds at most one ride edge per carry-on end with the same node count, and L2's second pass runs only on fed runs.

derived state: `DemandNetwork.on`, `Service::on`, `Network::line_on` (transient snapshot copies of `LineSvc::carries_on`/`after` rebuilt on every demand pack; not saved)

visible: as asked
Riders stay aboard through carry-on ends in trips (L1) and train loads (L2), matching Anita's 12-14 words; circles, balloons, and turning-back lines are unchanged; no new UI or player text.

limits: ok
No fixed speed or memory stop numbers (game check compares master and tree in the same run on the Helsinki save); no penalty, rule, or test limit removed.

gaps: four fixes needed before launch (plus minor doc/mem items)
- **L1 — `t3903-view-fields.mjs` will fail:** [t3903-view-fields.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3903-view-fields.mjs#L23-L40) parses `export interface DemandNetwork` in [demandProtocol.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandProtocol.ts) and fails on any field missing from `SHAPE` (`unknown: on`). Add `on` to `SHAPE` and its fixture, and run `node trainworld/checks/t3903-view-fields.mjs` in L1's done command.
- **L1 — missed `wrapS` reader in `demandClientCores.ts`:** [demandClientCores.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientCores.ts#L476) (`toService`) copies `wrapS` from `SnapshotLine` to `Service`. The plan lists only `:195` (`Service` type); update `:476` to copy `runsOn` and `onS` (omitting both when no run carries on so [demandCache.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandCache.ts#L158) preserves keys for other networks).
- **L2 — warm-rerun order breaks circle bit-identity:** Today [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L893-L894) checks `if a.leftover > 0.5` *after* pass 2 (`simulate_with` at [boarding.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1574-L1591)) and reruns both passes with `warm = true`. Running warm reruns only on pass 1 skips the warm rerun when `carry_in` pushes `leftover > 0.5` and can mix `warm = false` `through` timestamps into a `warm = true` pass 2. Run pass 1 + pass 2 at `warm = false`, then rerun with `warm = true` if `leftover > 0.5`.
- **L2 — missed `alight_shares` port in UI:** [TrainStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L29-L84) ports `alight_shares` and checks `loop === "circle"` for `wrap` and `last`; update it in L2 (or note it as a follow-up) so the selected train's disembarking readout matches `boarding.rs`.
- **Minor (L1):** update the `wrapS` mention in [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3290), count `&s.on` in [intercity/mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/mem.rs#L65), and note [api/readers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/readers.rs#L295) initializes `on_in: vec![]` (like `back_in`), not copies it.

goals: none further away
`T-6632` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L829)) has no goal tag in its head line. No track rules added/removed, no new refusals/rollbacks (Track 4/9 unaffected), and no whole-save per-edit work (Performance 1 unaffected).

CHECK: PASS WITH FIXES

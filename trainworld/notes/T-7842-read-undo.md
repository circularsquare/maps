Checked Landing 1 of [T-7842-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7842-plan.md#L72-L89) against master and `.tw-trees/t7789` (both `assign.rs` and `pass.rs` match across lines read).

Landing 1 only changes two demand-solver files — [assign.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/assign.rs#L335-L453) (`DestAssign`) / [assign.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/kernel/assign.rs#L490-L646) (`DestWalk`) and [pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L81) (`pass_window`) — and touches no track, station, route, train, money, blueprint, or undo/redo state (`git grep` finds no `undo`/`redo` in `trainworld/sim/src/demand/`).

- `pass_window` takes `&self` and creates its `DestAssign` instances as locals per call ([pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L315-L329)), returning `Pass` with the same `r_loads` shape ([pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L821)) and mutating no persistent solver state beyond thread-local `WINDOW_STATS` counters ([pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/pass.rs#L810-L818)).
- Callers in [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L172-L186), [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L384-L393), and [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L515-L518) run synchronously per period and keep the existing `Period::r_avg` / `lean_loads` contract, and `undo`/`redo` and Construct live outside this path in the track/clock worker.

No undo/redo miss found in Landing 1.

MISSED: none

VERDICT: simplest
Reuses `LineSvc::end_wait` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L231)) and `timing::own_ends` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L563-L592)) rather than adding a new field or repair pass, widening `own_end_slot` to non-paced, non-daily count lines with `end_wait` in seconds rounded to `STEP_S`, one `end_stand` helper in [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L517-L532), and run 0's stand added in `off_at` ([service/lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L598-L616)).

2. edit time ok
The plan gates `end_waits` on `ls.timed.is_some()` and non-empty variants before calling `svc.lattice` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L604-L612)), keeping untimed count lines O(1). When a count line's `end_wait` moves, `TrackWorld::retime` ([world/load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L425-L444)) already scopes `settle_unpaced(false)` to `sharing_closure(&moved)` and caps rounds at `OWN_END_ROUNDS` (2).

3. derived state: none
`LineSvc::end_wait` already exists ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L231)), is never saved, and is already read by `round_trip_at` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L535)), `boarding/day.rs` ([day.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/day.rs#L106)), `gap_pass.rs` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L543)), `timing::cluster_key` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L231)), and `service/build.rs` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L873)).

4. visible: Count-line round trips grow slightly and rates fall a little where extra end stand is needed (and locals that used to leave service make their next departure), which the plan notes upfront and flags for a capacity-rule ack; no new controls or UI text.

4b. limits: ok
No fixed speed or memory stop rules; no penalty, rule, or test limit removed (`OWN_END_ROUNDS` stays 2; `counted_expresses_never_run_through_locals` is widened to add 11/12 and 10/10); 0 rows added or rewritten in `docs/track-rules.md`.

5. gaps: three small items to fix before launch (readers table, done command, and fixture all check out against master):
- `own_end_slot` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L529-L532)) must require `net.line_trains[l].is_some()` on the count-line arm; without it, a frequency-only line (`line_trains[l].is_none()`, still guarded in [service/lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L609) and [world/settle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L520)) passes `!paced && !daily` and would get `end_wait > 0` without its rate or `off_at` following it.
- `end_waits` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L632)) searches `next.partition_point(|x| x.0 < d + mean - HANDOVER_TOL_S)`. For a count line whose current `ew = ls.end_wait[lev][r] >= hw`, `d + mean + ew - hw >= d + mean`, so searching without `ew` picks the departure one headway earlier than the actual handover `d + mean + ew`. Use `cur_ew = if headway { 0.0 } else { ls.end_wait[lev][r] }`, search at `d + mean + cur_ew - HANDOVER_TOL_S`, and compute the miss against `nd - cur_ew`.
- Add `world_tests.rs` `a_saved_line_held_on_its_circle_loads_as_it_was` ([world_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L240-L255)) to the at-risk tests list: it uses the same 10/12 `shinkansen()` count pair as `a_local_circling_at_its_passing_waits_settles_where_its_fleet_falls_short` and asserts bit-exact `line_tph` and `round_trip` across save/load while `end_wait` is derived on load.

6. goals: none further away
T-7192 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L643). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true, and no refusal or rollback is added.

CHECK: PASS WITH FIXES

VERDICT: simplest
Pulling `run_through`'s next-end step ([ways.rs:446-450](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L446-L450)) into one `single_step` helper shared by `run_through` and `track_trace` ([ways.rs:271-301](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L271-L301)) removes the duplicate single-track walk while keeping `track_trace`'s `joint_slot` check ([net/conns.rs:1356-1379](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/conns.rs#L1356-L1379)), which works at 3-end crossover nodes because it checks only the pair `(cur, oe)` in `node_conns`.

2. edit time ok
`track_trace` runs only on explicit way edits, previews, `agreed_way`, and double-click picks ([wasm/oneway.rs:89](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L89), [:223](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L223), [:229](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L229), [:439](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L439); [ways.rs:310](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L310)), never in a whole-world scan or per-edit loop; `single_step` only runs `crossover_through` at 3-end nodes along the traced single.

3. derived state: none
Set ways stay stored on `TrackRec::way` by `oneway_plan` ([wasm/oneway.rs:394-413](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L394-L413)); `single_step` is a pure read.

4. visible: double-clicking a single track also picks past crossover ends (shared `trace_track` in [blueprintPick.ts:114-125](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/blueprintPick.ts#L114-L125)), and set ways still carry past inline stations as since T-3957 ([docs/track-and-service.md:357-361](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L357-L361)), both matching the one-rail intent and noted in the plan.

4b. limits: ok
No fixed speed or memory stop rules, no penalties/rules/test limits removed, and 0 rows added or reworded in [docs/track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L69) (only R12's Check column gains the new test).

5. gaps:
- **Readers table:** verified by `git grep` across `trainworld/sim/` and `trainworld/app/` — every reader of `track_trace`, `trace_track`, `past_crossover`, `crossover_through`, and `run_through` is accounted for. Pricing is unchanged (`EditMode::free(false)`, [wasm/oneway.rs:383](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L383)), fixtures exist at [wasm/turns_tests.rs:808](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L808) and [:823](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L823), and no new off-by-default setting is added.
- **Fix 1 — `crossover_across(e)` entry guard in `track_trace`:** `run_through` returns `[(e, true)]` immediately when `self.crossover_across(e)` ([ways.rs:435-437](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ways.rs#L435-L437)), whereas the plan only checks `crossover_across` on the *next* piece in `track_trace`. If `e` is an `is_crossover_single` piece whose host continuation was deleted leaving a 2-end node ([stubturn.rs:84-89](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L84-L89)), `track_trace(e, 0)` would step out of the crossover onto the host single. Add `if self.edge_tracks[e as usize] == 1 && self.crossover_across(e) { return vec![(e, slot, true)]; }` at the start of `track_trace`.
- **Fix 2 — wiki regen in Production files / Done command:** plan edits [wiki/tracks.md:21](file:///C:/Users/anita/projects/maps/trainworld/wiki/tracks.md#L21) and mentions regenerating `wiki/read/`, so include `trainworld/wiki/read/tracks.md` in Production files and the wiki regeneration step in Done command.

6. goals: none further away
T-7117 has no `{goal:...}` head tag ([TASKS.md:950](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L950)); T2 is held by T-7128 ([TASKS.md:962](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L962)). No refusal, rollback, or regression against any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44).

CHECK: PASS WITH FIXES

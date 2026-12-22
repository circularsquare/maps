VERDICT: simplest
One owner (`can_add_track` in [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L510-L515)) reading the existing stored `Tracks::is_crossover` mark ([tracks.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L339-L341)), which every crossover writer already sets via `crossover_single_data` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L56)) and `mark_laid_crossovers` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L1045-L1051)). Skipping crossovers in `segments_of` ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L154-L164)) avoids counting or reporting them as skipped segments when picked alongside main track.

2. edit time ok
`is_crossover()` is a single `bool` read (`self.2`, [tracks.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tracks.rs#L340)); skipping crossovers in `segments_of` reduces the segments tried in `add_track_plan` with no new scan or whole-save work.

3. derived state: none
Uses the existing stored `Tracks::is_crossover` mark; adds no new state.

4. visible: as asked
Adding a track beside crossovers leaves them untouched and uncharged and keeps the line's status; picking a crossover alone shows a disabled `+` with existing hover `"Add a track"` / `"A crossover stays single track."` ([TrackPicture.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TrackPicture.tsx#L46), [issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L78), [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L4117)), matching the task goal and the brief's decision.

4b. limits: ok
No fixed speed/memory stop rule, no removed penalty/rule/test limit, and 0 track-rule rows added or reworded.

5. gaps:
- **`segment_step` misses orphaned crossovers**: [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L71-L79) `segment_step` does not check `!self.edge_recs[j].is_crossover()` even though `track_segment`'s doc ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L84)) says it stops at a crossover. Because `segment_ops` ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L451)) only checks `can_add_track(run[0].0)`, picking a single-track continuation meeting an orphaned crossover (host deleted/narrowed) at a 2-port node would walk into the crossover and either widen it (if not `run[0]`) or refuse the whole segment with `"Crossover"` (if `back == true` at [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L98) inserts it at `run[0]`). Fix: add `!self.edge_recs[j].is_crossover()` in `segment_step` and list `sim/src/track/addtrack.rs#segment_step` in Production files.
- **Leading-crossover side flip ignores `segs[0].0[0].1`**: in `add_track_plan` ([crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L178-L182)), `segs[0].0[0]` can have `rev == true` from `track_segment`'s backward walk ([addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L98)), so `segs[0]`'s direction is `b -> a` of `segs[0].0[0].0`. When `edges[0]` is a crossover, flip `left` with `self.same_way(pick0, segs[0].0[0].0) != segs[0].0[0].1` (or compare against the first non-crossover piece in `edges`, which has `rev == false`).
- **Missing fixture reference**: the plan cites `t7329_scene_at` ([T-7345-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7345-plan.md#L55)), which is not on master; use `scenes::straight` + `draw_xo` as in [gap_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap_tests.rs#L187-L193).
- **Scene E `rows()` cost field**: in `.tw-trees/t7341`'s [t3166-quad.mjs](file:///C:/Users/anita/projects/maps/.tw-trees/t7341/trainworld/checks/t3166-quad.mjs#L220), `rows()` omits `cost`; include `cost` there if asserting unchanged crossover cost in Scene E.
- All other readers (`can_add_track`, `segments_of`, `is_crossover()`, `"Crossover"`), the done command (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `t3166-quad.mjs`, `gates.mjs --change fix`), and pricing/edit-step checks match master.

6. goals: none further away
T-7345 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L666)) carries no goal head tag. Per the brief, Track 4 covers drawn track only and refusing a crossover picked alone with the existing text is decided; no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) is made less true.

CHECK: PASS WITH FIXES

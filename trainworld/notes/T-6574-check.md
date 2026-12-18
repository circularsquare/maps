VERDICT: simplest
One pure function `loop_run_out(kind)` = `min_ramp_len(TRACK_PITCH_M, kind.spec().min_radius).ceil()` in [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L17-L26) derives tram 21 m, rail 25 m, and high speed 35 m from the existing single sources of truth ([params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L9-L11), [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L54), [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L359), [lateral.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/lateral.rs#L107-L109)). Replacing `RUN_OUT_M` at loop-laying and loop-recognition sites fixes the root cause instead of patching [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L493-L499) or adding a duplicate field to `TRACK_SPECS`, while leaving `RUN_OUT_M` in place for the two non-loop readers ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L245-L256), [addtrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/addtrack.rs#L400)).

2. edit time ok
`loop_run_out` is O(1) (`sqrt` + `ceil`) with no scans. `loop_reach` in [capacity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity.rs#L395-L405) adds one O(1) `net.d_piece` lookup per already-checked section boundary. No loops over stops, pairs, or lines, and no skipped caches.

3. derived state: none
Run-out length is baked into split geometry at lay time; recognition (`on_loop`, `passing_loop_end`, `loop_reach`) uses `loop_run_out` as an upper bound (>= 20 m for tram/rail/high speed; `wants_loop` excludes busway at [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L57)), so existing 20 m loops and new loops both match with nothing kept in sync.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L913-L915): new loops (station placement, lengthening a loop platform, double-to-single rebuild, and 0.4 drawn loops on load) run 21/25/35 m past each platform end so tracks stay 4 m apart along the whole platform; existing laid loops stay put until lengthened; no new UI or player text.

4b. limits: ok
Stop rules ([T-6574-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6574-plan.md#L148-L153)) use no fixed speed or memory numbers. No penalty or rule is removed; `t6571_passing_loop_keeps_spacing_along_platform` ([passloop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/passloop_tests.rs#L278-L357)) tightens its spacing floor to 3.99 m and adds high speed. Zero rows added, removed, or rewritten in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L47).

5. gaps: minor readers-table omission only (no code impact)
- Verified every reader of `RUN_OUT_M`, `run_out`, `station_windows`, `passing_loop_end`, `loop_cap`, and `min_ramp_len` against the repo; all match [T-6574-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6574-plan.md#L82-L91).
- `on_loop` has one unlisted caller at [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L550) (`lay_old_loops`); its signature is unchanged and its bound only grows, so no code change is needed there.
- In [track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L852-L854), ensure the "dipping slightly at the platform ends" sentence inside the loop paragraph is rewritten along with line 848.
- Done commands, widened fixture, `held-saves.mjs` on load-path change, and existing pricing/charging (no new post-edit step; no new off-by-default mode) all check out.

6. goals: none further away
No `{goal:...}` tag on T-6574 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L913). Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L44): no placed track moves (T1), no new track or station refusal is added (T4, T9 — un-splittable cuts still leave the loop drawn and `extend_loop_op` still falls through in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1627-L1631)), and no rule row is added (T8).

CHECK: PASS

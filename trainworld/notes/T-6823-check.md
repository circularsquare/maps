VERDICT: simplest
- Reuses T-6822's `stub_crossover` ([stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L82-L89)) behind one `path_crossover` predicate in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L178) and [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L732), keeps host rejoin intact in [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L851-L861), and adds no new state or files.
- `orphan_host` ([compile.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/compile.rs#L886-L911)) requires `edge_recs[m].n() >= 2` at line 906, so it returns `None` when both ends sit on 1-track pieces, as the plan expects.

2. edit time ok
- `path_crossover` short-circuits on `edge_tracks == 1` before two small `linked_ends` lookups ([stubturn.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/stubturn.rs#L84-L88)), no slower than `is_crossover_single`.
- `finalize_line_crossovers` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2202)) replaces `crossover(xo)` with two `linked_ends` lookups.
- `drop_turnback_ops` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L851-L861)) calls `unjoin_near` / `unjoin_near_after` ([join.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/join.rs#L115-L154)) with tiny reach (`1e-6`), joining only the single joint at each end node.

3. derived state: none
- Pure read of `edge_tracks` and `stub_crossover`; no new fields, maps, or caches.

4. visible: as asked
- Nothing lays an automatic crossover between two singles yet (T-6889 is landing 2), and every existing host crossover gets the same result.

4b. limits: ok
- No fixed speed/memory numbers; no penalty, rule, or test limit removed.

5. gaps: two small items to tighten before or during the build
- `finalize_line_crossovers` ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L2202)): checking `linked_ends(xo << 1 | w, 0)` must require each end to be non-empty (`!links.is_empty() && links.iter().all(...)`), otherwise a dangling crossover would vacuously read as `host_built = true` and be built/charged.
- Missed `is_crossover_single` reader for automatic blueprint crossovers: `line_plan_info` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L769)) uses `net.is_crossover_single(id)` to report `[_, crossovers_only]` for Construct line. Harmless in T-6823 (nothing lays across-singles crossovers yet), but either switch it to `path_crossover` here or note it for T-6889.
- All production readers of `line_crossovers`, `crossover_users`, `drop_turnback_ops`, and `stub_crossover` match the plan's table (test readers in [reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L144-L365) use straight doubles with no plain singles, so they stay unchanged). Done command, pricing, and fixture ([stubturn_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stubturn_tests.rs#L82-L125)) are sound; no new off-by-default option.

6. goals: none further away
- T-6823 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L865)) has no `{goal:...}` tag.
- No new refusal, rollback, or undone edit (T4, T9 unaffected); Track 1, 2, 8 (0 rules added/changed) and all other goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) stay at least as true as today.

CHECK: PASS WITH FIXES

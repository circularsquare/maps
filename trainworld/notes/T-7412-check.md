VERDICT: simplest
- `Trip::next` and `Trip::next_prof` are already written by `Service::hand_over` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1341-L1343)); adding one `Trip::takes` method and calling it from `move_range` and `build_row` avoids duplicating the direction check and deletes `by_draw` and its half-second tolerance ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L751-L769)) plus the `(t.run, t.dep) != (me.run, me.dep)` workaround ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L146)). No save change and no old path kept.

2. edit time ok
- `line_trips_plain` already sorts trips by `draw` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1396-L1402)), so dropping `by_draw` removes a `Vec` allocation and sort per line in `build_row`. `move_range` keeps the same single pass with a cheaper predicate, and `gap_cache` and its key are unchanged.

3. derived state: none
- `Trip::takes` is a pure predicate over existing `Trip` fields (`next`, `next_prof`, `draw`, `run`). No cache, table, or copy is added.

4. visible: as asked
- Only fixes wrong train pairing when both ends of a line leave together; no new UI, text, or unasked behaviour.

5. limits: ok
- No fixed speed or memory stop rules, no penalties or test limits removed, and 0 track rule rows added, rewritten, or removed.

6. gaps: changelog area typo (`--area schedule` -> `--area scheduling`)
- **Fix needed:** [T-7412-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7412-plan.md#L54) specifies `--area schedule --fix`, but [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58) defines `AREAS = ("track", "demand", "scheduling", "fares", "schematic", "community", "performance", "other", "bug")`. Change to `--area scheduling --fix`.
- **Readers:** Checked all `.next` and `next_prof` readers in `trainworld/sim/src/track/`: `move_train.rs:146`, `gap_pass.rs:751-769`, and `move_train/tests.rs:78,462,573` are the only time-only trip matchers; `timing.rs:893` already keys by `(ls.after(t.run as usize) as u8, nx.to_bits())`.
- **Master claims & commands:** `move_range` refuses `LoopKind::Circle` and exact daily ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L114-L116)); `build_row` marks circles and daily lines `fixed` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L731)); `demand_mem` supports `--gaps` and prints the cited line ([demand_mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/demand_mem.rs#L138), [demand_mem.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/demand_mem.rs#L394)); [docs/track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2290-L2362) already states the rule. Both done commands (`agent_cargo.py test [--full]` and `gates.mjs --change fix`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L585) and match the "Trip figures, sim" budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188)).
- **Tests & fixtures:** All three test files (`gap_pass_tests.rs`, `move_train/tests.rs`, `service/handover_tests.rs`) are exempt under `UNKEYED` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154); `five_stops`, `headway_line`, and `new_line` exist and are visible ([gap_pass_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass_tests.rs#L13), [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L174), [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L1165)); the 2-run stop instruction is present ([T-7412-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7412-plan.md#L80)).

## Goals
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L687) carries no `{goal:...}` tag on T-7412.
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L46); no track/station refusal, map drawing, demand, or performance regression).

CHECK: PASS WITH FIXES

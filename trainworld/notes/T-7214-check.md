1.
VERDICT: simplest
`Trip::var` is already stored once on `Trip` by `Service::line_trips` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1087-L1095)). Changing the two `0`s in rule 1 of `move_range` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L119), [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L127)) to `me.var` and `prev.var` aligns the move limit with `Trip::end` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1105)) and `timing::floor` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L743-L745)) with no repair step.

2. edit time ok
`move_range` already performs two `ls.prof_of(...)` lookups in rule 1 ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L119), [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L127)); indexing by `me.var`/`prev.var` instead of `0` adds no scan, cache skip, or whole-save work.

3. derived state: none
`Trip::var` is owned by `retime` / `Service::line_trips` and only read on each `move_range` call.

4. visible: as asked
Matches Anita's pick A (`a-2026-12-19-69`), plus the symmetric earlier side (`prev.var`) and timed partners through `group`, reusing the existing `Why::Leaves` / `Why::Arrives` hovers with no new UI or player strings.

4b. limits: ok
No fixed speed/memory stop rule, no penalty/rule/test limit removed, and 0 rows added or rewritten in `docs/track-rules.md`.

5. gaps: three small doc/plan fixes
- **Readers, tests, fixture, done command**: Every variant-0 `prof_of` caller and every `move_range` caller in `trainworld/sim/src/track/` matches the plan's Readers table (`gap_pass.rs:720,763`, `move_train.rs:119,127`, `move_train/tests.rs:79,462-463`, `gap_pass_tests.rs:40,356,476`; `timing/tests.rs:13` is a test helper switching on `mean`). The two tests with variants (`a_local_moves_the_express_timed_behind_it` and `a_local_moved_later_keeps_its_runs_other_timetables`) are named; the new test checks the bug before the fix on the same fixture; done command is right.
- **Shared files with T-7213**: Changes read cleanly on top of [T-7213-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7213-plan.md) (`move_range` rule 1 is above T-7213's `Why::Midnight` cap, and the module doc / Range sentence edits don't collide). Fix: also name `trainworld/wiki/scheduling.md` (both plans edit line 21, "Moving one train", plus `wiki/read/scheduling.md`) and `move_train/tests.rs` (both append tests) as shared with T-7213.
- **Overstatement in `docs/track-and-service.md` edit**: [T-7214-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7214-plan.md#L44-L45) proposes writing ``and `floor` never drops it for the move``, which contradicts the plan's own "What this leaves" gaps 1–3 ([T-7214-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7214-plan.md#L84-L92)). Fix: drop that clause and keep "so a slow train's waits for faster trains still fit".
- **`clamp_moves` timing note**: [T-7214-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7214-plan.md#L31) says `clamp_moves` gets the tighter limit for free. Because `clamp_moves` runs before `timing::retime` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L455-L459)), whenever a line's pattern or moves just changed (or on initial load before `retime`), `ls.timed != Some(cur.timing_key(&cur_moves))` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1066)), so `me.var` is `0` during `clamp_moves` and only takes effect on a later pass where `ls.timed` still matches. Worth clarifying in the plan, though not a blocker for T-7214.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1005) carries no goal tag for T-7214. Tightening an existing timetable move limit (`Why::Leaves` / `Why::Arrives`) does not touch Track 4 or Track 9 (track drawing / station placement) or any other goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS WITH FIXES

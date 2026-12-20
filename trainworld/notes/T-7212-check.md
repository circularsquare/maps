VERDICT: simplest

Deleting `REACH_S` ([auto.rs:15](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L15)) and its two clamps ([auto.rs:190](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L190), [auto.rs:413](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L413)) leaves `Model::range` ([gap_pass.rs:187-212](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L187-L212)) as the single owner of auto-space's bounds alongside `clear_shift`. Nothing is added.

2. edit time ok
- Auto-space stays per component, cached in `GapCache` ([gap_pass.rs:432-456](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L432-L456)), and runs only on ticked lines ([auto.rs:101](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L101)).
- On a ticked line with >6 min end waits, `cands` grows from up to 49 to up to 241 steps (±30 min at `STEP_S = 15 s`), which lone trains score via the O(1)-per-gap quadratic difference array ([auto.rs:254-284](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L254-L284)); count lines keep ~2 min room unchanged. No whole-world scan or skipped cache.

3. derived state: none
- `MoveKind::Auto` moves remain derived per pass and never saved ([gap_pass.rs:5](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L5), [gap_pass_tests.rs:290](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass_tests.rs#L290)).
- `Service::move_reach` ([service.rs:863-875](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L863-L875)) already folds `moves_of(l)` (including `MoveKind::Auto`), so lookup windows widen automatically.

4. visible: as asked
- Keeping `SHIFT_MAX_S` (30 min, [gap_pass.rs:37](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L37)) instead of T-7151's 12 h `MAX_MOVE_S` is a sound reading of her yes to `a-2026-12-19-49` ([asks-log.jsonl:2453,2501](file:///C:/Users/anita/projects/maps/trainworld/notes/asks-log.jsonl#L2453)): `GAP_CAP_S = 5400 s` (90 min, [auto.rs:17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L17)) stops favouring the midpoint once a gap exceeds `2 * 5400 / sqrt(2) ≈ 2 h 7 min`, `Seen::new` ([gap_pass.rs:156](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L156)) and `clear_shift` ([gap_pass.rs:234](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L234)) are sized for `SHIFT_MAX_S`, and ±12 h at 15 s steps would blow up search (5,761 steps) for little gain. The plan states the difference plainly at the top and surfaces lifting it under "Not asked for".
- No new UI controls or player strings; trips change only on lines with "Space trains evenly" ticked, covered by the NYC figure diff at landing.

4b. limits: ok
- Stop rules ([T-7212-plan.md:45-47](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7212-plan.md#L45-L47)) check existing test assertions unchanged, with no fixed speed or memory numbers.
- Removing `REACH_S` names what it held up (no basis beyond "a little"; `Model::range` and `SHIFT_MAX_S` already bound end waits and max shift).
- Track rule rows: 0 added, 0 rewritten.

5. gaps: none
- **Readers:** `git grep` confirms every code and live-doc reader of `REACH_S` is in the plan's table ([auto.rs:15,98,190,413](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L15), [track-and-service.md:2319](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L2319)), and all `SHIFT_MAX_S` readers match ([gap_pass.rs:37,156,188,191,234](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L37)). Minor note: `Model::range` (unchanged) also has a caller at [gap_pass.rs:407](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L407) (`unchanged`) not listed in the table, and `wiki_build.py` already supports `/60|0` division (used in [wiki/line-capacity.md:11](file:///C:/Users/anita/projects/maps/trainworld/wiki/line-capacity.md#L11)).
- **Done command & tests:** `agent_cargo.py test` and `gates.mjs --change feature` match the "Trip figures, sim" budget row ([CLAUDE.md:185](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L185)) since routes and capacity don't move. Existing tests in [gap_pass_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass_tests.rs#L276-L342) are watched by stop rules; line 78's `<= 360.0` is gap-only (auto-space off).
- **Fixture:** `five_stops` + `headway_line` at 30/40 min gives >10 min end waits, fails the `> 360 s` check before the edit, and has a single fallback (40/50 min) before stopping. No new off-by-default setting or edit-pricing step.

6. goals: none further away
- [TASKS.md:999](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L999) carries no goal tag.
- No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true: no track/routing changes, no new refusal or rollback, and no step-sized perf regression.

CHECK: PASS

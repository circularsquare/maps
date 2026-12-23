VERDICT: simplest

1. Simplest model: two landings (equal shares in [fill.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/fill.rs#L9-L82), then the panel) with asked headways kept in the save and shown headways computed from `st.rows.tph`/`restTph`. Proportional scaling, `HeadwayCell`'s second line, `headwayPrinted`, `.sched-runs`, `schedule.runsEvery`, and `schedule.limitWait` are all deleted with no parallel old model kept.
   rule: The headway box shows the headway the line runs, `−` stops at the shortest its track allows, and full shared track gives lines equal trains an hour (a line asking for fewer keeps them); exceptions:
   - Planned line shows its set headway: **keep** (runs 0 trains, so otherwise it would show "none" before construction).
   - While a schedule edit is in flight, the box shows what was pressed: **keep** (otherwise fast clicks on big saves lose clicks).
   - First `−` press when a line runs at its exact limit (`shown === asked`) sends one edit and comes back as 8 before later presses shake: **keep** (avoiding it would require duplicating `fill` in TS or a new sim query).

2. edit time ok
   `fill_pass` ([fill.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/capacity/fill.rs#L22-L82)) stays scoped via `read_lines(&lines, ...)` over the same small `res`/`coef` vectors; `headwayRuns` is O(1) arithmetic on snapshot rates already in the page.

3. derived state: none
   `headwayRuns` is computed on render/action from `st.rows.tph`/`restTph` and the asked headway, with no new cache or synced state.

4. visible: as asked
   Matches Anita's words in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L753-L755) ("say 8 min instead of 4 min", "snap", "just say whats limiting the line"); deleting `schedule.limitWait` on count lines too keeps one shared limit hover (count lines already show the held-trains alert). The equal-shares rule change is already flagged as an `Ask Anita:` ack.

5. limits: ok
   No stop rule uses a fixed speed/memory figure. Loosening `a_new_count_or_headway_on_full_track_takes_its_share` ([fleet_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L472-L497)) names what the old assertions held up (proportional scaling's strict monotonicity and 1.3× jump). No track rules or placement refusals are changed.

6. gaps: four small gaps in Landing 2 / Checks:
   - **`−` button hover (`tipDown`):** [T-7517-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L75) says hovering `−` shows the limit, and line 110 drops `refusedRaise` for headway `−` refusal. Today `LevelCells` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L212)) only shows `fullTip` (from `refusedRaise`) on `tipDown`, and `WeekendCells` ([schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L255)) only shows `stepTip(-1)`. Landing 2 should explicitly wire `tipDown` on both to `waitTip` when `−` is blocked.
   - **Typing a shorter headway / leaving the box unchanged:** [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L214) calls `setRowHeadway` (returns `void`, [world.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L589)) and [schedule.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L256) discards `typeRowWeekendHeadway`'s return value, so `Stepper` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L144)) won't shake when typing `4` on a line showing `8` ([T-7517-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L78)). Also `TypedValue.commit` ([widgets.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/widgets.tsx#L171)) always calls `type.set` on blur, so both `type.set` callbacks need an explicit `if (s === shown) return;` guard to keep asked `4` from being overwritten with `8` ([T-7517-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L79)).
   - **Zero-trains (`"none"`) guard in `stepRowHeadway` / `stepRowWeekendHeadway`:** When full track leaves a row 0 trains (`shown === 0`, `asked > 0`, [T-7517-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L81)), `0 < asked` numerically; refusal must treat `shown === 0 && asked > 0` as longer than `asked`.
   - **Game-run stop instruction:** [T-7517-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7517-plan.md#L166) cites "T-7470's two-line setup" without including the `"if it doesn't reproduce in 2 runs, stop and report the shape you need"` rule (which [T-7470-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7470-plan.md#L119) had).
   - Verified ok: all readers of `headwayPrinted` ([format.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/format.ts#L356)), `.sched-runs` ([style-inspector.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style-inspector.css#L65)), `schedule.runsEvery`, `schedule.limitWait`, `rowHeadwayShown`, and `Capacity::fill` match; `t1071_tests.rs` is in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)); all commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L306) and their budget rows; changelog area `scheduling` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)) and IDs `c970`/`c1011` ([next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L54), [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L555)) exist; no existing standing game checks are run.

## Goals
- T-7517 carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L753).
- goals: none further away (no track/station placement refusal, map drawing, performance, or demand goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L46) is affected).

CHECK: PASS WITH FIXES

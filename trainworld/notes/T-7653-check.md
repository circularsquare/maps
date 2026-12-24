### Is A (the 90 s pass change) needed alongside B (the packed table + `MAX_VARS = 255`)?

**Yes — keep A in Landing 2.**

- **Why A alone moved almost nothing on master's saves:** those saves have no `LEK1` waits stored yet (`notes/T-7653.md:4-5`), so round 1 of `retime_with` ([world/load.rs:621-668](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L621-L668)) *already* ran `gap_moves` with `gaps_s == 0`. The 41 extra trains (and the A's 10 gaps) came from `MAX_VARS = 16` merging 47 timetables into 16 during round 1.
- **What a player would still see wrong if only B is built (pass left as-is):**
  1. **Stored end waits disagree with the trains actually running:** round 1 counts `line_end_k` with `gaps_s == 0`, stores it, and round 2 ([world/load.rs:667](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L667)) runs `gap_moves` again *with* the new `gaps_s` added to `room` ([gap_pass.rs:780](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L780)), moving different trains while keeping round 1's `line_end_k` (`end_k_owed` was already taken at [world/load.rs:694](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L694)). On the 7 saves, 6 of 38 lines ended up paying for extra trains they don't need on their running timetable, and **1 line needed 1 more gap** ([notes/T-7653.md:53-54](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7653.md#L53-L54)) — meaning unmoved trains miss their next departure and leave service at the terminal.
  2. **Drifting fleet counts on later edits:** once a save stores `line_end_k`, a later edit that re-owes the line starts round 1 *with* the old `gaps_s` in `gap_moves`, counting a different `k` even though the line's schedule didn't change, and round 2 shifts trains again.
  3. **Wasted gap-pass recompute on round 2:** without A, `line_words` ([gap_pass.rs:553](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L553)) hashes `gaps_s`, invalidating the gap-pass cache whenever `line_end_k` changes.
- **Cost of A:** 2 lines of code ([service.rs:1264](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1264) and [gap_pass.rs:553](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L553)), for 13 more pairs of ~13,600 staying under 90 s (0 in New York). Clearly worth keeping.

---

VERDICT: simplest

1. Replacing the fixed-stride `profile_meta` with a packed per-line table and excluding `gaps_s` from `line_trips_plain` removes both the 16-variant cap and the round-2 feedback loop with no repair loop, no backstop, and no old-model fallback.
   - rule: A line set by headway stands at each end in each period the fewest whole gaps with which every train makes its next trip on its own timetable; exceptions: (1) a train whose next trip is in another period doesn't count — keep (fleet changes at period boundaries anyway); (2) a train moved by the player or the 90 s pass doesn't count — keep (moving a train must not buy a train, T-5536); (3) a line with Space trains evenly on still lets the 90 s pass / auto-space use the stored wait as slack — keep (settled by orchestrator per Anita's 12-20 yes, a-2026-12-19-49 b).

2. edit time ok.
   - Landing 1 shrinks `profile_meta` 3–10x (247 -> 51 KB on NY 511, 680 -> 53 KB on Belgrade, 643 -> 59 KB on Asia 568), cutting work in `Kept::meta` ([wasm/kept.rs:1098-1112](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L1098-L1112)), WASM copy-out, `stateRowsPhases.ts`, and `putTexture("meta")` ([rendererTrains.ts:107](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L107), [L136](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L136)), and changes `stop_dep` ([boarding.rs:1768](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1768)) to a per-period list. Landing 2 lets round 2 hit the gap-pass cache for non-autospace lines and adds no extra timing round or whole-world scan; extra variant builds on lines previously hitting 16 are bounded to those lines and gated by `edit-work.mjs`.

3. derived state: none. (`line_end_k` is already stored in `LEK1`; `Kept::meta` is an existing cache with the same invalidation points.)

4. visible: as asked. (Spare trains return to the depot and unshared passing waits shrink; no new UI, controls, or refusal kinds.)

5. limits: ok. (Stop rules at [T-7653-plan.md:180-183](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7653-plan.md#L180-L183) compare against master; `MAX_VARS` 16 -> 255 explains what 16 held up and keeps `cluster` + `cluster_keeps_every_departure_under_its_variant` ([timing/tests.rs:175](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing/tests.rs#L175)); no track rule rows or refusals change.)

6. gaps: two missed Landing 1 readers in the plan's lists:
   - **Missed Rust test reader ([stop_edit_tests.rs:17](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stop_edit_tests.rs#L17)):** `t7198_list_edits_keep_the_line_broken` computes `a.profile_meta().chunks_exact(4).map(|row| row[1] as usize).sum()` and asserts `count * 4 == a.phases().len()`. With a per-line header at the front of `profile_meta`, `row[1]` of the header entries will be summed and fail the test. Add to Landing 1's test updates (alongside [kept_tests.rs:197](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept_tests.rs#L197)).
   - **Missed TS caller for opaque `ProfileMeta` type ([clockDemand.ts:255](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L255)):** `bayTimes()` passes `a.profile_meta()` (raw `Float32Array`) directly to `profileTimes(...)` in [terminalBays.ts:320](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L320). Giving `meta` a non-indexable type requires wrapping/casting here too; add `trainworld/app/src/workers/clockDemand.ts` to Landing 1's Production files.
   - *(Minor note: [trainFollow.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.test.ts#L7) only uses `profileOf`/`profileRun` and builds no `meta` table, so it needs no edit; in [stateRowsPhases.ts:78](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/stateRowsPhases.ts#L78), remember to skip the header as well as updating lines 132–136.)*
   - **Verified ok:** two-landing split is clean (Landing 1 keeps `MAX_VARS = 16` with zero player-visible change; Landing 2 bundles A + `MAX_VARS = 255` + one `END_GAPS_LEVEL` bump); all other `profile_meta`/`META_PER_LINE`/`PROFILES_PER_LINE`/`stop_dep` readers match; all commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) and the budget rows; master's `held-saves.mjs` result is recorded; `timing/tests.rs` is in `UNKEYED`; 2-try stop instruction is present; [docs/track-and-service.md:1470](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1470) and [:1528](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L1528) match the cited lines.

## Goals

- T-7653 carries no goal tag in [TASKS.md:436](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L436).
- goals: none further away.

CHECK: PASS WITH FIXES

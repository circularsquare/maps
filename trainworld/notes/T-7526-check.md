VERDICT: simplest

1. Storing `RunStop::one = true` once on load (`legacy_04`) reuses the existing one-way mark (`runs.rs:640-642`, `wasm/lines.rs:1084-1153`) instead of keeping a second copy of 0.4's router or repairing on later edits. Placing `keep_leg_stops` right after `autofill_in` + `serve_unserved` in `reload_with` (`world/load.rs:125-134`) is the first point both runs are populated and `store_old_side_ways` (`world/load.rs:65`) has already stored 0.4 split-single directions.
rule: When a 0.4 save loads, a middle stop on one-way track stays one way in the direction that runs along its track, and shift-clicking it sets it both ways; exceptions:
- Ends and closed loops are left alone (matches R49; ends are shared by both runs, loops have no return run) — keep.
- If the chosen direction does not stop at the station's own platform, leave the line alone (prevents dropping a stop from both runs) — keep.
- "On the edge" extra case: a one-sided double-track platform paired with a one-way-track stand-in (`T-7526-plan.md:28`) — keep only if Step 1 shows one of the 18 lines needs it, drop otherwise.

2. edit time ok
`keep_leg_stops` runs only inside `reload_with` when `load && net.legacy_04` (`world/load.rs:53,118-137,177`), never on live edits, previews, trials, or current saves.

3. derived state: none
Uses the existing persisted `RunStop::one` field (`save/blocks/late.rs:380`, `runs.rs:640-642`); no new cache, table, or copy is added.

4. visible: as asked
Lines return to their 0.4 route without long detours, stops show as one way as in 0.4 (`wasm/lines.rs:546`), no conversion-card noise, and no new or changed UI text (`TASKS.md:111-114`).

5. limits: R49 word/sentence/test ceiling
- Stop rules use 0.4's route length (5% detour limit, `T-7526-plan.md:106`), not a fixed speed or memory figure; no penalty or refusal is removed.
- R49 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L106)) is already **26 words** with **1 semicolon** and **5 named tests**. Appending a clause as proposed (`T-7526-plan.md:44`) will exceed `MAX_WORDS = 30` or the 1-semicolon / 1-sentence check ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L10-L11), [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L111-L117)). Rewrite R49 tightly in the plan (≤ 30 words, ≤ 1 semicolon) and resolve the 5-test cap.

6. gaps: 5 fixes needed before launch
- **Invalid changelog area** ([T-7526-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7526-plan.md#L55)): plan specifies `area lines`, which is not in `AREAS` ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58): `track`, `demand`, `scheduling`, `fares`, `schematic`, `community`, `performance`, `other`, `bug`). Change to `track`.
- **New test in keyed file with full R49 row** ([T-7526-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7526-plan.md#L73)): `wasm/conns_tests.rs` is not in `UNKEYED` ([track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154)), so `gates.mjs` (`unnamedNewTests`) requires naming the new `#[test]` in a `track-rules.md` Check cell. R49 already has 5 tests (`MAX_TESTS = 5`). Either name it under R44 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L108), currently 2 tests) or state which of R49's 5 tests it replaces.
- **Missing master result for `held-saves.mjs --landing`** ([T-7526-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7526-plan.md#L3), [T-7526-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7526-plan.md#L97)): the plan ran nothing and does not record master's current result for `node trainworld/checks/held-saves.mjs --landing`.
- **Survey script allowlist & invocation** ([T-7526-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7526-plan.md#L85)): the four main commands (`agent_cargo.py test --full`, `agent_cargo.py wasm`, `held-saves.mjs --landing`, `gates.mjs --change fix`) are allowed for both Claude and Gemini ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L303), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L656-L696)) and fit the sim + save-load budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188-L194)). However, running `.py` scripts from `artifacts/trainworld/scratch/t7503/` is refused for both runners (`py_runs`, line 285), and `node` in another tree's scratch folder is refused for Gemini (`agy_allow`, lines 332–335) and for Claude if given an absolute path (`_node_refusal`, lines 692–695). Specify the exact relative `node artifacts/trainworld/scratch/t7503/oneway_count.mjs ...` / `surveys.mjs ...` commands (Opus/Claude only) or instruct copying into the worker's own scratch folder.
- **S23 L22 unaccounted for** ([T-7526-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7526-plan.md#L63-L69)): [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L112), [old-saves-0.5.md](file:///C:/Users/anita/projects/maps/trainworld/notes/old-saves-0.5.md#L21), and [T-7503.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7503.md#L65) list S23 L22 under T-7526, but the plan omits it from "The lines this doesn't cover" and does not confirm it is one of the 18. Account for it so it doesn't drop out.
- Checked readers/tests: `ones_of` (`runs.rs:924-941`) filters by `can_one_stop` (false for `leg_stop`), so `line_one_stops` stays clean; `t7181_weik_one_way_marks_survive_play` (`wasm/mend_tests.rs:1702-1719`) tests closed loops 108/109 which `keep_leg_stops` skips; `t7360` (`wasm/conns_tests.rs:842`) uses `scenes::legs` and the plan includes the 2-try stop rule (`T-7526-plan.md:83`).

## Goals

goal S1 still untrue: many 0.4 lines still stop after converting ([old-saves-0.5.md](file:///C:/Users/anita/projects/maps/trainworld/notes/old-saves-0.5.md#L16-L40)) and 4–5 detouring lines remain for a follow-up; held by T-7530, T-7508, T-7506 (and T-7497).
goals: none further away

CHECK: PASS WITH FIXES

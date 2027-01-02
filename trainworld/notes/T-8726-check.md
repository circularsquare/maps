1.
VERDICT: simplest
- Adding one pack-level factor per Furness step via Newton's method inside [joint_balance.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_balance.rs#L32-L86) (reusing the pack-by-pack order of `cross` in [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L260-L280)) fixes the slow inter-pack mode directly with no second model, no warm-start fallback (closing T-5848 rather than keeping two starts), and no post-hoc repair step.
- rule: Commutes between neighbouring zones are balanced so that each zone sends as many commuters out as it takes in; exceptions: none.

2. edit time ok
- `demand::joint_balance` and `demand::joint_solve` are native-only (`#[cfg(not(target_arch = "wasm32"))]` in [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/mod.rs#L37-L42)), compiled only into the offline `joint_gravity` binary and never run by the game during edits.

3. derived state: none
- The pack-split sums (`Split`) and pack-level factors (`level`) live only within a single step of `balance` ([T-8726.patch](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/romania/plan/T-8726.patch#L113-L156)); `in_minus_out` is a one-shot report metric computed at the end of `solve` ([T-8726.patch](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/romania/plan/T-8726.patch#L410-L423)). Nothing is cached or kept in sync across edits.

4. visible: as asked
controls: none new
- Players only see cross-pack commutes settle accurately the next time a country is solved; no UI, controls, or in-game strings are added or changed.

5. limits: ok
- No fixed speed or memory stop rule (the India watch table in [T-8726-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8726-plan.md#L73-L79) compares step seconds against the previous solve's figure, and is an operational check for the offline run).
- The one changed test limit—`many_capped_columns_settle_and_match_furness` in [joint_balance.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_balance.rs#L362), from `fast.steps * 3 < slow.steps` to `fast.steps <= 22`—names what it guarded (Anderson mixing slowing down unseen, T-7110) and is stricter than master's 28 steps (with the factor, plain Furness drops from 434 to 57–58 steps and Anderson from 28 to 19, [result3.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/romania/result3.md#L72-L73)). No track rule rows.

6. gaps: none
- **Readers:** `joint_balance::balance` and `Balanced` are read only by [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L514) (plus its test at lines 1179, 1193, 1221) and [joint_balance.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_balance.rs); `in_minus_out` has no repo readers; `max_error` and `iterations` keep their meaning for [intercity.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/intercity.py#L124-L130) and [read_pack.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/read_pack.py#L148-L151).
- **Master claims & allowlist:** [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L483-L488), [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L119-L128), [world-run.md](file:///C:/Users/anita/projects/maps/trainworld/docs/world-run.md#L325-L326), `world_run.solve_staged` ([world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1608-L1630)), and `Run.freeze` ([world_run.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1517-L1520)) all match the plan. `agent_cargo.py check` and `agent_cargo.py test joint_` are allowed for both runners ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279), [L588-L589](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L588-L589)) and fit the `Trip figures, sim` budget row ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L121)). Note: Step 1's `git apply` is allowed for Claude (`GIT_DENY_CLAUDE_EXEMPT`, [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L96-L99), [L574](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L574), [L751-L755](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L751-L755)) and refused for Gemini ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L415)), which matches the plan's choice of Sonnet ([T-8726-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8726-plan.md#L99)).
- **New tests:** Both `pack_levels_settle_with_the_zones` and `levels_of_a_big_unit_are_found` ([T-8726.patch](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/romania/plan/T-8726.patch#L266), [L320](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/romania/plan/T-8726.patch#L320)) cite `docs/demand-runtime.md "Gravity between zones"`, which exists at [demand-runtime.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-runtime.md#L93).

## Goals
- Neither `T-8726` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L690)) nor `T-5848` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L672)) carries a goal tag in its head tag.
- goals: none further away (all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) checked; Demand 6 is helped by accurate cross-pack/cross-border settling, and no new player-facing refusal is introduced).

CHECK: PASS

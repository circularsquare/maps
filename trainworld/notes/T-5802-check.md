VERDICT: simplest
Moving the tested code and its 12 tests into lib modules (`demand::joint_solve` beside `demand::joint_balance` in [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/mod.rs#L30-L41), and three `TrackKind` methods in [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L537-L590)) and refusing `#[test]`/`#[cfg(test)]` under `sim/src/bin/` in `compile_check` reuses `_test_cmd`'s `--lib` model, `DEMAND_PATHS`, and `changed_test_filters` with zero new suite or target machinery. For T-5792, storing `covers` once in `agent-cargo-runs.jsonl` ([agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1047-L1079)) is simpler and more accurate than tracking resumes.

2. edit time ok
No game edit path or WASM build is touched (`joint_solve` is gated `#[cfg(not(target_arch = "wasm32"))]` under `#[cfg(feature = "demand")]` in [lib.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/lib.rs#L16-L17) and [mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/mod.rs#L30-L41)).

3. derived state: none
`covers` is written once per test run in `agent-cargo-runs.jsonl` and read by `streaks()`.

4. visible: as asked
Pure tooling and test-location refactor; no player-visible change or player text.

4b. limits: ok
No fixed speed or memory stop threshold, no removed penalty/rule/test limit, and no track rule rows added or rewritten.

5. gaps: two small fixes needed in `agent_cargo.py`
- **`--exact` and `--ignored` in `covers`:** The plan ([T-5802-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5802-plan.md#L40-L41), [L72-L73](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5802-plan.md#L72-L73)) excludes only `--skip` from broad coverage, deriving `covers` by stripping `_HARNESS_FLAGS`. In [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L819), `_HARNESS_FLAGS` also includes `--exact` and `--ignored`. Stripping them would make a passing `test --ignored` record `covers=[]` (clearing every streak as if `(full)`) and a passing `test foo --exact` record `covers=["foo"]` (clearing `foo::bar`'s streak even though `foo::bar` never ran). Fix: treat `--exact` and `--ignored` like `--skip` (`covers=None`, covering only its own key; `--include-ignored`, `--nocapture`, and `--show-output` do not narrow the set).
- **Missing `src/bin/` in `bin_tests`:** [test_agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py#L130-L142) (`_run_main`) and [L236](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py#L236) (`test_check_first_and_unclaimed`) patch `agent_cargo.SIM` to an empty `TemporaryDirectory`. `bin_tests(sim=None)` must return `[]` when `src/bin/` does not exist (and using `rglob("*.rs")` also catches nested bin modules).
- Everything else in the readers table verified against master: only [joint_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L1178-L1454) (11 tests) and [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L816-L834) (1 test) have bin tests; no `sim/tests/` directory exists; all callers of `edge_kind_for`/`trace_params`/`line_params` are in [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L159-L376); all callers of `compile_check`, `_test_cmd`, `changed_test_filters`, `streaks`, and `log_run` match the plan's table.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L392-L394) has no goal tag on T-5802, and no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true.

CHECK: PASS WITH FIXES

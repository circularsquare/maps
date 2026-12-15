1.
VERDICT: simplest
Deleting the dead `seamless` list, `seams.py`, `seam_record.py`, and [borders.py:51-55](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.py#L51-L55) `line_factor` removes ~1,100 lines of derived state and repair sweeps. Replacing [solve_stage.py:79-81](file:///C:/Users/anita/projects/maps/trainworld/pipeline/solve_stage.py#L79-L81) `_seams_hold` with sha256 hashes of the three hand input files stored once at `make()` and compared at `done()`/`kept()` is the simplest model that still catches hand edits between a fault and a resume; keeping `pipeline/borders.json` in `run_commit.OUTPUTS` (out of `PIPELINE_OUTPUTS`) preserves frozen-code redirection without touching `run_redirect.py` or `simbin.py`.

2. edit time ok
No game or sim edit path is touched. In the pipeline, [solve_stage.py:84-111](file:///C:/Users/anita/projects/maps/trainworld/pipeline/solve_stage.py#L84-L111) hashes 3 small JSON files instead of scanning every member pack's header via `seam_record.check`.

3. derived state: none
Removes the derived `seamless` list in [borders.json:9](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.json#L9) and `seam_pixels.pkl`; the `stage.json` input hashes are stored once at `make()` and compared on resume, never repaired.

4. visible: as asked
All 365 `seamless` entries in [borders.json:9-374](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.json#L9-L374) have `"factor": 1.0` (verified by grep for non-1.0), and `cross::line_factor` returns `1.0` for every country with `commute_reach_default_km` set, so dropping [joint_gravity.rs:266](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L266) changes no solve and nothing visible to the player.

4b. limits: ok
No fixed speed/memory stop rule, and no penalty, rule, or test limit removed (dropping `pipeline/borders.json` from [test_nightly_backup.py:112](file:///C:/Users/anita/projects/maps/trainworld/tools/test_nightly_backup.py#L112) matches its removal from `PIPELINE_OUTPUTS` since it is git-tracked).

5. gaps: two minor omissions in the readers/done-grep check:
- [test_worker_allowlist.py:113](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L113) and [test_worker_allowlist.py:159](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L159) also reference `test_seams.py` (omitted from the plan's Readers table at line 86, though covered by Changes line 65 "its `test_seams.py` examples" — swap those two to `test_solve_stage.py` too).
- [border_slice.rs:311](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/border_slice.rs#L311) has a comment naming `seam_record` (`// ... so seam_record never leaves them stale.`), and [offset_tests.rs:1070](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/offset_tests.rs#L1070) has the unrelated word `seamlessly`; both will hit the plan's done-command `grep` across `trainworld/sim/src` (update the `border_slice.rs:311` comment in the Rust pass, and note `offset_tests.rs:1070` beside `changelog-style.md`). Optionally trim the stale comment mention of `seams` at [world_run.py:393](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L393).
- All other readers, fixtures, tests, and done commands match `git grep` on master.

6. goals: none further away
[TASKS.md:74](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L74) carries no goal tag in its head line, and deleting dead pipeline/seam code affects no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

split: ok, Rust part is a follow-up
In [joint_gravity.rs:1973-1989](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L1973-L1989), `load_seamless` iterates `borders["seamless"].as_array().into_iter().flatten()`: a missing `"seamless"` key yields `Value::Null` -> `None` -> empty `(HashMap::new(), vec![])` with no error; [joint_gravity.rs:227](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L227) prints nothing, [joint_gravity.rs:266](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L266) falls through to `domestic(ca)` (1.0), and [joint_gravity.rs:961-965](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L961-L965) writes an empty `"seamless": {}` header map that nothing reads once `seam_record.py` is deleted. (For the Python-only landing, skip `agent_cargo.py` and omit `trainworld/sim/src` from the done-command grep until the Rust follow-up lands.)

CHECK: PASS WITH FIXES

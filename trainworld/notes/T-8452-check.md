1.
VERDICT: simplest
One command (`agent_cargo.py test --full`), one record (`master-tests.json`) behind one reader that normalises old entries, and one test-name convention (`kept_save`) enforced in `kept_save` itself. No parallel system or old-save fallback.
rule: internal workflow tooling (no player-facing rule); exceptions: none.

2. edit time ok
Only test names, [util.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/util.rs#L480-L489), and Python/JS tooling change; no runtime simulation edit path is touched.

3. derived state: none
`master-tests.json` is keyed by immutable `sim/` git tree hash, so entries never go stale after edits.

4. visible: as asked
No player-visible strings or UI change.

5. limits: ok
No fixed speed or memory stop rule (the 5-minute warm-compile note is reporting-only); no penalty, rule or test limit removed or loosened. [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) only updates test names in the Tests column, so rule row word counts are unchanged.

6. gaps: three small fixes needed (everything else verified)
- **Non-existent `sim/` toolchain file in step 3:** Step 3 refuses `cloud` "when the workflow or sim/ toolchain file isn't master's", but no `rust-toolchain` or `rust-toolchain.toml` exists anywhere in the repo (`git ls-files "*toolchain*"` is empty). Rust `1.99.0` is pinned only in [.github/workflows/sim-tests.yml](file:///C:/Users/anita/projects/maps/.github/workflows/sim-tests.yml#L23), and every file under `trainworld/sim/` is already part of the `sim/` tree hash. Drop the non-existent toolchain file check from step 3.
- **Redundant GitHub push after a cloud pass in `finish`:** [master-tests.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/master-tests.mjs#L31-L35) pushes `master:refs/heads/tw/master-tests` whenever `masterTests().state !== 'green'`. After `master_tests.py cloud` records `elsewhere: []`, `state` is still `'untested'` until `saves` runs, so `testMaster` would still push to GitHub and burn one of the 20/day runs. Have `master_tests.py` report whether `elsewhere` already passed (e.g. `missing: ["saves"]`) and skip the push in `testMaster` when only `saves` is missing.
- **Clarify `--force` vs `--here` in step 4:** [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1554-L1569) uses `--force` only to bypass `rerun_gate` and `note_refusal`, and [master-tests.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/master-tests.mjs#L38) always passes `--force`. Step 4's phrase "otherwise the full run as today, `--force` too" could be misread as `--force` bypassing the `only saves` branch. Clarify that `--force` keeps its current meaning (only `--here` forces a local full run), and that when `from_github(tested_on)` succeeds, `agent_cargo.py` continues into the `only saves` branch rather than exiting 0 early.

Verified items from your brief:
- **`kept_save` reachability:** Traced all direct and transitive callers (`kept_save`, `copied_city_path`, `enriched_nyc`, `copied_city`, `load_fixture_save`, `load_t7112_fixture`, `city_saves`). Exactly the 10 default tests + 5 `#[ignore]` tests in step 1 reach `kept_save`; no other test does. Doc citations of those names exist only in [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md) (7 tests) and [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L76-L77) (4 tests), both in Production files.
- **Thread-spawning tests:** Only three tests spawn threads ([mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L190), [load_timing_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/load_timing_tests.rs#L57), [addtrack_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/addtrack_tests.rs#L1145)); none of them reach `kept_save`, so step 2 breaks nothing.
- **All `[]` / record readers:** Only [master_tests.py](file:///C:/Users/anita/projects/maps/trainworld/tools/master_tests.py#L44-L74) (`passed` L44, `status` L49-56, `record` L65 & L73) and [chain.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/chain.test.mjs#L275-L300) read `master-tests.json` directly (make sure `record` merges per-field so a `saves` failure records after `elsewhere` passed, and L73 `since = ...` uses the single reader). All other callers go through `master_tests.py`.
- **Worker allowlist:** `unittest` (`test_master_tests.py`, `test_agent_cargo.py`), `node --test trainworld/checks/chain.test.mjs`, `agent_cargo.py test kept_save`, and `node trainworld/checks/track-rules.mjs` are all allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L67-L295).

## Goals
No goal tag on T-8452 in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L431-L433).
goals: none further away

CHECK: PASS WITH FIXES

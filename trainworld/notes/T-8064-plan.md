# T-8064 plan: saves leave the repo

Written against master fd009afef. Nothing here was run. Paths are from the maps root.

**Differs from the task text**
- **15 saves are tracked, not 13.** `t1156-all-china.save` and `t1507-all-china-hsr.save` sit at the maps root.
- **A landing does delete the old working copies.** When master moves forward, git removes the untracked-to-be files from the main tree. So every save is copied to its new place first, and "nothing is deleted from disk" holds through the copies.

## Simplest model and invariant
- **Invariant: a save a check or test opens by name is in `artifacts/trainworld/saves/`, and git ignores `*.save` under `trainworld/`.**
- **The folder exists already.**
  - It holds `na-day-491.save`, which `memory-breakdown.mjs` reads, and git ignores all of `artifacts/trainworld/`.
  - Every agent tree has a junction to `artifacts/trainworld` (`LINKS` in `agent-tree.mjs`), so there is no new link and no `twpaths.py` change.
- **The lookups exist already.** JS uses `ARTIFACTS` in `checks/lib.mjs`. Rust uses the walk up the parent folders in `save_size_dir` (`wasm/tests/util.rs`).
- **Skip rule, the one `load_fixture_save` has today:** folder absent, print `skipped: no artifacts/trainworld/saves` and return. Folder there but the file missing, fail and name the path. So a cloud machine skips and a lost save here still fails.
- **Why not the neighbours:**
  - `perfbench/saves/`: `keptSave` creates it on any machine, which would turn the skip into a failure. `convert_legacy_saves.mjs` also converts everything in it.
  - `held-saves/saves/`: that is a checked set with its own reference figures.
- **Why nothing simpler works:** only deleting the tests is simpler, and they guard real bugs.
- **Track rules:** 0 rows added, 0 removed. R9 names `t7209_her_legionowo_split_joins_on_load`, which keeps its name.

## The 15 saves

| Save | Read by code | Goes to `saves/` |
|---|---|---|
| `trainworld/T-007-real-nyc.save` | yes, see readers | yes |
| 7 in `trainworld/checks/fixtures/` | yes, see readers | yes |
| `trainworld/T-6111-helsinki-day105.save` | no, `docs/test-scenes.md` only | yes |
| `trainworld/T-125-northeast.save` | no, only the `export.py` list | yes, kept only so it stays on disk |
| `t1156-all-china.save`, `t1507-all-china-hsr.save` | no, one old probe in `notes/T-1504` | yes, same reason |
| 3 in `trainworld/notes/T-3444-design/saves/` | no | no: identical copies (hashes match) are `ref-amsterdam`, `ref-na383` and `ref-vienna` in `perfbench/saves/` |

## Steps
1. **Orchestrator, before launch:** copy the 12 "yes" files into `artifacts/trainworld/saves/` under the same names and compare hashes. A worker can't: `worker_copy.py` refuses the shared folder.
2. **Worker:** `git rm` the 13 tracked saves under `trainworld/`, plus the edits below.
3. **Orchestrator, after landing:** remove the two root saves in a commit of its own, since a landing only takes `trainworld/`.

## Changes
- **`wasm/tests/util.rs`**
  - New `kept_save(file)`: the walk now in `save_size_dir`, looking for `artifacts/trainworld/saves`, with the skip rule.
  - `save_size_dir` becomes that folder's sibling, so there is one walk.
  - `nyc_save_path` goes. `copied_city_hash` and `enriched_nyc` call `kept_save`.
- **`wasm/mend_tests.rs`:** `load_fixture_save` opens `kept_save(file)`. A whole path must still work, because `stroke_direct_tests.rs` passes one. `city_saves` uses it for New York.
- **`wasm/oneway_tests.rs`:** `t7128_old_fixture_loads_with_branch_marks` returns on a skip. Today it panics where the fixtures are missing.
- **`wasm/scope_tests.rs`:** the three `copied_city` tests return on a skip. `t7314` does so only before its city half.
- **`wasm/places_tests.rs`, `wasm/plats_tests.rs`:** the default path comes from `kept_save`. The env overrides stay.
- **Five Rust comments** name the old path: correct them.
- **`checks/lib.mjs`:** new `SAVES`, and `REAL_SAVE` is built from it.
- **The four JS readers of old paths** (`t1826-saves`, `t3302-player-saves`, `incremental-state-rows`, `t3556-play`) use `SAVES` or `REAL_SAVE`. The fallback in `t3556-play` goes.
- **`smoke.mjs` and `incremental-state-rows.mjs`** print the skip line and don't fail when the folder is absent. Smoke then still runs `phoneLongLines` and the console check. The other browser checks fail naming the path: they need the data packs, so only this computer runs them.
- **`tools/gemini_agent.py` `_resolve_game`:** a bare name looks in `artifacts/trainworld/saves` in place of `trainworld/`.
- **`tools/convert_legacy_saves.mjs`:** `REAL_NYC` points at the new place.
- **`tools/aws/bench.py`:** `code_bundle` takes tracked files only, so it must add the New York save by path. `FUZZ_SAVES` gets the new path; `bench.sh` reads it from there, no edit.
- **`tools/checks_index.py`:** drop the `fixtures/` case, then regenerate `INDEX.md`.
- **`trainworld/.gitignore`:** `*.save`.
- **`docs/test-scenes.md`:** the new folder, the skip rule, and that the orchestrator copies a new test save there before launch.

## Readers, from a search
**T-007-real-nyc**, owner `kept_save` (Rust) or `REAL_SAVE` (JS):
- Rust, every landing: `util.rs:326, :334, :546`, through `copied_city` at `scope_tests.rs:462, :463, :520, :708`
- Rust, `#[ignore]`d: `save_size_tests.rs:69, :82`; `mend_tests.rs:794`; `plats_tests.rs:920`; `places_tests.rs:620, :1090, :2171, :2273, :2374, :2463`
- Rust comments: `boarding/tests.rs:1076`, `capacity/limits.rs:246`, `capacity/places.rs:289`, `capacity/tests.rs:21`, `span/gaps/tests.rs:128`
- JS: `lib.mjs:28`; `smoke.mjs:466`; `t1053-load-check.mjs:89, :91`; `t1174-panic-recover.mjs:25`; `t3556-play.mjs:115`; `memory-breakdown.mjs:21`; `incremental-state-rows.mjs:56`; `t4153-net.mjs:67`; `t4170-one-path.mjs:26`
- Tools: `aws/bench.py:60, :62`; `aws/userdata/bench.sh:96`; `convert_legacy_saves.mjs:21`; `gemini_agent.py:334`; `opensource/export.py:38`
- Docs: `test-scenes.md:107`

**The seven fixtures**, owner `load_fixture_save` (Rust) or `SAVES` (JS):
- Rust: `mend_tests.rs:11, :23, :1428, :1571`; `oneway_tests.rs:907, :947`; `stroke_direct_tests.rs:279` (whole path)
- JS: `t1826-saves.mjs:189`; `t3302-player-saves.mjs:13`; `incremental-state-rows.mjs:56`
- Other: `checks_index.py:31`; `INDEX.md:25-31`; `export.py:50`; `test-scenes.md:66-70`
- `test_rebuildq.py:687` uses made-up fixture names and stays.

## Deletes
- 13 tracked saves here, 2 at the root in the orchestrator's commit
- `nyc_save_path`, the fallback in `t3556-play.mjs`, and the `fixtures/` case in `checks_index.py`
- In `export.py`: the two save lines in `INCLUDE` and `checks/fixtures/` in `EXCLUDE`
- No old path is kept as a second place to look.

## The public copy
- `export.py` reads the commit, so the next sync removes T-007 and T-125 from the public repo. The fixtures were never in it. Its history keeps the old files.
- There, smoke skips the New York save's steps, `incremental-state-rows` skips, and the three `copied_city` tests skip. "Real nyc start" in smoke still opens New York's network, from the published data.

## Cloud builders
- They have only the repo, so these stop running there: the three `copied_city` tests, `t7112_her_*`, `t7118_her_*`, `t7209_her_*`, and the fixture parts of `t7112_ways_after_an_edit_match_a_reload`. The full run at each landing here still covers them.

## What the player will see
Nothing. No strings, no changelog item.

## Not asked for
- **Public copy:** may it lose the New York save, or should `export.py` take that one from disk? I'd let it go.
- **Second copy:** the 12 saves have old versions in git history, but a test save added later exists only on this disk. Should the folder be backed up somewhere?

## Edit time, derived state, goals
- Edit time ok: no game code changes.
- Derived state: none new. The `copied_city` cache is keyed on `util.rs`, so it is rebuilt once.
- Goals: none further away.

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: same tests pass as on master, and no `skipped: no artifacts/trainworld/saves` line here.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test places_nyc_px_steps_and_single_owner -- --ignored`: an ignored test finds the save.
- `node trainworld/checks/incremental-state-rows.mjs`, then again with `4 30 tokyo`: same result as master for each. Run master first; its results are not known here.
- One browser run, `node trainworld/checks/t3302-player-saves.mjs <url>`, about 3 minutes: both Tokyo saves open. The nightly run covers `t1826`.
- `git ls-files "*.save"` prints only the two root files, and nothing after step 3.
- `node trainworld/checks/gates.mjs --change tooling`
- **Orchestrator, after landing:** `bench.py run --fuzz nyc --dry` still builds its bundle. The first cloud run after the push shows the skip lines, the only place they can be seen, since any folder under maps finds the real saves.
- No new test and no new fixture. Stop rule: any test that passes on master and fails here.

## Settled after the check (wins over the text above)
- `sim/src/track/wasm/tests/save_size_tests.rs` calls `copied_city` and `copied_city_path` too: it changes with them.
- `smoke.mjs` skips `no GL error` with the other New York steps when the folder is absent (its page was never opened).
- The orchestrator runs `incremental-state-rows.mjs` on master before launch and puts its figures in the brief; the brief gives the page address for `t3302`.
- That nothing was skipped here is shown by one fixture test run with `-- --nocapture`; a full run hides the line.
- Before launch the orchestrator copies the saves to `artifacts/trainworld/saves/` and compares hashes, the three of T-3444-design with `perfbench/saves/ref-*` too. Nothing lands before that.
- `tools/ops/nightly_backup.py` takes `artifacts/trainworld/saves/` in: later test saves exist nowhere else.
- The public copy loses both saves at its next sync (Anita, 12-27: "would generally rather saves not be in the repo").
- The builder doesn't run ruff or py_compile on tools/aws/bench.py (refused there).

## Production files
- trainworld/sim/src/track/wasm/tests/util.rs#kept_save#save_size_dir#nyc_save_path#copied_city_hash#enriched_nyc
- trainworld/sim/src/track/wasm/mend_tests.rs#load_fixture_save#city_saves
- trainworld/sim/src/track/wasm/oneway_tests.rs#t7128_old_fixture_loads_with_branch_marks
- trainworld/sim/src/track/wasm/scope_tests.rs#t7237b_owed_work_reads_only_changed_lines#t7313_capacity_reads_follow_the_edit#t7314_settle_leaves_other_lines_alone
- trainworld/sim/src/track/wasm/places_tests.rs#places_nyc_px_steps_and_single_owner#places_nyc_woodside_is_one_bundle_until_it_opens#places_real_save_settled_lines_dont_overlap#places_real_save_zoomed_out_lines_keep_their_slots#places_real_save_traffic_covers_less_in_its_own_slots#places_nyc_table_closes_every_joint
- trainworld/sim/src/track/wasm/plats_tests.rs#t6205_real_saves_invariant_every_lit_platform_has_visit
- trainworld/sim/src/track/boarding/tests.rs#t309_real_save_runs_as_before
- trainworld/sim/src/track/capacity/limits.rs#limits_on_the_real_save
- trainworld/sim/src/track/capacity/places.rs#update_on_the_real_save
- trainworld/sim/src/track/capacity/tests.rs#real_save_figures
- trainworld/sim/src/track/span/gaps/tests.rs#real_save_shared_stretches
- trainworld/checks/lib.mjs
- trainworld/checks/smoke.mjs
- trainworld/checks/incremental-state-rows.mjs
- trainworld/checks/t1826-saves.mjs
- trainworld/checks/t3302-player-saves.mjs
- trainworld/checks/t3556-play.mjs
- trainworld/checks/INDEX.md
- trainworld/tools/gemini_agent.py
- trainworld/tools/convert_legacy_saves.mjs
- trainworld/tools/ops/nightly_backup.py
- trainworld/sim/src/track/wasm/tests/save_size_tests.rs
- trainworld/tools/checks_index.py
- trainworld/tools/aws/bench.py
- trainworld/tools/opensource/export.py
- trainworld/docs/test-scenes.md
- trainworld/T-007-real-nyc.save
- trainworld/T-125-northeast.save
- trainworld/T-6111-helsinki-day105.save
- trainworld/checks/fixtures/t3302-tokyo-day60.save
- trainworld/checks/fixtures/t3302-tokyo-day77.save
- trainworld/checks/fixtures/t7112-berlin-day-55.save
- trainworld/checks/fixtures/t7112-berlin-day-56.save
- trainworld/checks/fixtures/t7118-warsaw-day-357.save
- trainworld/checks/fixtures/t7209-warsaw-day-378.save
- trainworld/checks/fixtures/t7253-sao-paulo-day-925.save
- trainworld/notes/T-3444-design/saves/amsterdam-test-day-61.save
- trainworld/notes/T-3444-design/saves/north-america-day-383.save
- trainworld/notes/T-3444-design/saves/vienna-3znpvqx7-rev2-day-337.save

Also the ignore file in trainworld/ (a dot file, which the block above can't name).

## Estimate
- **40-50 min, Gemini Neon.** The nearest task with a stated length is T-8056 (tooling, "about 40 minutes" in `launches.jsonl`). `landings.jsonl` records no run lengths. This one has smaller edits in more files, plus one full Rust run.
- It is one landing. `board-live.json` lists it as trivial with "no code changes", which is wrong: about 20 code files change.

VERDICT: simplest

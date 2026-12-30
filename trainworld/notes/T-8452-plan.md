# T-8452 plan: a full Rust run elsewhere counts once the save tests have passed here

**Call made mid-build, 12-30 13:17 (orchestrator, to t8452):** New plan: C:/Users/anita/projects/maps/trainworld/notes/T-8452-plan.md, checked twice (T-8452-check.md). Your finding made it: a full run elsewhere (GitHub or cloud) counts only once the ten save tests passed here on the same sim/. Do steps 0 to 6. Reuse what fits of your old code (your work is in the tree as a WIP commit on today's master, which now has the Warsaw test's fix); what doesn't fit goes. The computer is full: write everything first, one Rust compile at the end with --min 2. No full suite. Report how long the save tests take with a warm build folder.

**Call made mid-build, 12-30 13:47 (orchestrator, to t8452):** Review by Neon (notes/T-8452-review.md in the main checkout): one fault, the rest passes. After a full run failed here on a sim/, a rerun still pushes to GitHub and waits up to 60 minutes, then runs everything here anyway, since the entry's full list wins. Fix: when full already failed on this sim/ (state red), skip the push and from_github and run here at once (tools/master_tests.py, tools/agent_cargo.py, checks/lib/master-tests.mjs), one test for it. Your tree is rebased onto today's master (T-8314 and T-8401 are in): look whether any new test that needs a kept save came in with them and lacks the name, and that docs/orchestrator/landing.md reads right as a whole with the sentence about trees without sim/ changes that landed meanwhile. Then the Python tests, chain.test.mjs only if you touched what it covers, gates, one compile check --min 2. No full suite. Commit nothing.

Replaces the first plan of 12-30 (git has it; its code in tree t8452 goes, except what the steps below reuse).

**Now.** Ten Rust tests need a player's save from `artifacts/trainworld/saves`, which is not in git. Where the folder is missing,
`kept_save` (`sim/src/track/wasm/tests/util.rs`) returns None and they count as passed: eight do nothing, two skip a part. GitHub and the
cloud builders have no saves. On 12-30 T-8370 landed on a pass from GitHub and master went red three hours later, on
`t7118_her_warsaw_joints_heal_on_load`. Here the ten run in 6 seconds; compiling them is the cost (11 minutes in a cold build folder).

**Rule.** A sim/ is green when a full run passed here, or when a full run passed elsewhere (GitHub or a cloud builder, treated alike) and the
save tests passed here on the same sim/. A failure in either makes it red. A release wants the full run here, once per release.

## Steps
0. **First, the red tests on master.** `chain.test.mjs` fails 5 of 49 (5, 6, 9, 10, 11) since T-8456: its made-up project has no app config, so
   "Vite config" fails there. The tool itself is fine. Give the fixture a tiny one that loads, and one case where it doesn't. No expected result changes.
1. **One name for these tests.** Each test that reaches `kept_save`, directly or through a helper, has `kept_save` in its name. The ten that run
   by default: filters `t7112_her_day`, `t7118_her_warsaw`, `t7209_her_legionowo`, `t7112_ways_after_an_edit`, `t7237b_owed_work`,
   `t7313_capacity_reads`, `t7314_settle_leaves` (the last three in `scope_tests.rs`, through `copied_city`). Five `#[ignore]` ones too:
   `t6592_real_saves_two_track_strokes`, `t6416_her_niigata_parallel_tracks_cross_nothing`, `t7261_her_sao_paulo_hairpin`,
   `t6205_real_saves_invariant_every_lit_platform_has_visit`, `copied_nyc_loads_at_x1_x2_x4`. Names cited in docs change with them (grep;
   `track-rules.md` and `test-scenes.md` have some). One filter runs them, and no list has to be kept.
2. **It can't be forgotten.** `kept_save` stops the test unless the running thread's name contains `kept_save` or is `main` (a run with one test
   thread). A thread without a name stops too, with the message to load the save before starting it. This comes before the look at
   the folder, so it also fails on GitHub and in the cloud.
3. **The record** (`tools/master_tests.py`): per sim/ hash `full`, `elsewhere` and `saves`, each absent, a list of failures, or empty for a
   pass. One function reads an entry, old shapes included (`[]` and a bare list count as `full`), and gives green, red or untested
   by the rule above; `record` and every other place that compares with `[]` today goes through it. GitHub's reader writes `elsewhere`.
   `master_tests.py cloud <commit> --passed <n> --without-demand <n>` writes it for a cloud run. It refuses in a worker run
   (`twpaths.worker_run()`), when the commit isn't on a `claude/` branch of origin after a fetch, when the workflow file
   isn't master's (it pins the Rust version), and below 1,750 passed with demand or 1,400 without (today 1,827 and 1,448).
4. **One command, `agent_cargo.py test --full`.** Where it ends early today because the sim/ passed, it now asks what is missing: nothing, it ends;
   only `saves`, it runs the filter `kept_save` with `--features demand` and `TW_NEED_SAVES=1` and records that (its own branch, since `run_covers`
   refuses a filtered run); otherwise the full run as today. That also holds right after GitHub's pass was read: go on to the save tests, don't end. `--force` keeps
   its meaning (it skips the rerun gate), only `--here` asks for a full run here. `record` merges per field. With `TW_NEED_SAVES` a missing folder fails, and
   a run of fewer than ten tests fails. So `finish` (`checks/lib/master-tests.mjs` `testMaster`) needs no new step: check that its
   path with `--force` after GitHub's pass runs the save tests and finds green, not "not recorded". `status` names what is missing, and `testMaster` pushes nothing to GitHub when that is only `saves` (20 runs a day).
5. **Release.** `deploy.py` asks for `full`. Its refusal names the command that clears it, `agent_cargo.py test --full --here`: `--here` counts only
   a full run on this computer, so a pass elsewhere doesn't end it early.
6. Docs (in `landing.md` also: a landing that changes a file `finish` uses runs `chain.test.mjs` first, about 5 minutes): one line each in `docs/orchestrator/landing.md`, `docs/orchestrator/publish.md`, `notes/cloud-builders.md`; the entry in `docs/code-map.md`.

**What it costs and catches.** One compile of the test build (warm through the shared `_build/` folder, cold 11 minutes); it would
have stopped T-8370 before it landed. If it takes over 5 minutes in a warm folder, say so in the report.

**Tests** (extend `tools/test_master_tests.py`, `test_agent_cargo.py`, `checks/chain.test.mjs`): elsewhere alone isn't green; with `saves` it is;
a failure in `saves` beats a pass elsewhere; `deploy.py` refuses without `full`, and `--here` runs although `elsewhere` and `saves` passed; an old entry reads as `full`;
`cloud` refuses in a worker run and below the counts. `chain.test.mjs` compares the file's old shape and `test_master_tests.py` expects GitHub's pass alone to be green: these two
expected results change with the rule (approved). In Rust none: step 2 is its own check.

**Order.** Starts after the landing of stack147, which changes `mend_tests.rs`. No game runs.

## Production files
- `trainworld/sim/src/track/wasm/tests/util.rs`
- `trainworld/sim/src/track/wasm/mend_tests.rs`
- `trainworld/sim/src/track/wasm/plats_tests.rs`
- `trainworld/sim/src/track/wasm/oneway_tests.rs`
- `trainworld/sim/src/track/wasm/scope_tests.rs`
- `trainworld/sim/src/track/wasm/tests/save_size_tests.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/test-scenes.md`
- `trainworld/tools/master_tests.py`
- `trainworld/tools/test_master_tests.py`
- `trainworld/tools/deploy.py`
- `trainworld/tools/agent_cargo.py`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/checks/lib/master-tests.mjs`
- `trainworld/checks/chain.test.mjs`
- `trainworld/docs/orchestrator/landing.md`
- `trainworld/docs/orchestrator/publish.md`
- `trainworld/notes/cloud-builders.md`
- `trainworld/docs/code-map.md`

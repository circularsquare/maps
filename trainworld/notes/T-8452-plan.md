# T-8452 plan: a full Rust run elsewhere counts once the save tests have passed here

Replaces the first plan of 12-30 (git has it; its code in tree t8452 goes, except what the steps below reuse).

**Now.** Ten Rust tests need a player's save from `artifacts/trainworld/saves`, which is not in git. Where the folder is missing,
`kept_save` (`sim/src/track/wasm/tests/util.rs`) returns None and they count as passed: eight do nothing, two skip a part. GitHub and the
cloud builders have no saves. On 12-30 T-8370 landed on a pass from GitHub and master went red three hours later, on
`t7118_her_warsaw_joints_heal_on_load`. Here the ten run in 6 seconds; compiling them is the cost (11 minutes in a cold build folder).

**Rule.** A sim/ is green when a full run passed here, or when a full run passed elsewhere (GitHub or a cloud builder, treated alike) and the
save tests passed here on the same sim/. A failure in either makes it red. A release wants the full run here, once per release.

## Steps
1. **One name for these tests.** Each test that reaches `kept_save` has `kept_save` in its name (the ten: filters `t7112_her_day`,
   `t7118_her_warsaw`, `t7209_her_legionowo`, `t7112_ways_after_an_edit`, `t7237b_owed_work`, `t7313_capacity_reads`,
   `t7314_settle_leaves`). Names cited in `docs/track-rules.md` or elsewhere change with them (grep). So one filter runs them all, and no
   list has to be kept.
2. **It can't be forgotten.** `kept_save` stops the test when the running test's name (`std::thread::current().name()`, only when it holds
   `::`, since a single-threaded run names the thread `main`) doesn't contain `kept_save`. This comes before the look at the folder, so
   it also fails on GitHub and in the cloud.
3. **`agent_cargo.py test --saves`** runs the filter `kept_save` with `--features demand` and `TW_NEED_SAVES=1`; with that set a missing
   folder fails instead of skipping. It fails when no test ran. It records like `--full` does.
4. **The record** (`tools/master_tests.py`): per sim/ hash `full`, `elsewhere` and `saves`, each absent, a list of failures, or empty for a
   pass. One function answers green, red or unknown by the rule above; landing, the 8800 build and `status` ask it, `deploy.py` asks for
   `full`. GitHub's reader writes `elsewhere`. `master_tests.py cloud <commit> --passed <n> --without-demand <n>` writes it for a cloud
   run, for the orchestrator only, with the refusals already built in t8452 (commit on a `claude/` branch of origin, master's toolchain,
   both counts at a floor). Entries in the old shape are read as `full`: they are older than the next landing and nothing asks for them after it.
5. **`finish`**: when only `saves` is missing it runs `agent_cargo.py --tree <joint> test --saves` itself, beside its other checks, and goes on.
   No other new step and no new gate file.
6. Docs: one line each in `docs/orchestrator/landing.md`, `docs/orchestrator/publish.md`, `notes/cloud-builders.md`; the entry in `docs/code-map.md`.

**What it costs and catches.** One compile of the test build in a tree that has compiled its WASM already, beside the wait for GitHub; it would
have stopped T-8370 before it landed. If it takes over 5 minutes in a warm folder, say so in the report.

**Tests** (extend `tools/test_master_tests.py`, `test_agent_cargo.py`, `checks/chain.test.mjs`): elsewhere alone isn't green; with `saves` it is;
a failure in `saves` beats a pass elsewhere; `deploy.py` refuses without `full`; an old entry reads as `full`. In Rust none: step 2 is its own check.

**Order.** Starts after the landing of stack147, which changes `mend_tests.rs`. No game runs.

## Production files
- `trainworld/sim/src/track/wasm/tests/util.rs`
- `trainworld/sim/src/track/wasm/mend_tests.rs`
- `trainworld/sim/src/track/wasm/plats_tests.rs`
- `trainworld/sim/src/track/wasm/oneway_tests.rs`
- `trainworld/sim/src/track/wasm/places_tests.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/tools/master_tests.py`
- `trainworld/tools/test_master_tests.py`
- `trainworld/tools/deploy.py`
- `trainworld/tools/agent_cargo.py`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/checks/agent-tree.mjs`
- `trainworld/checks/chain.test.mjs`
- `trainworld/docs/orchestrator/landing.md`
- `trainworld/docs/orchestrator/publish.md`
- `trainworld/notes/cloud-builders.md`
- `trainworld/docs/code-map.md`

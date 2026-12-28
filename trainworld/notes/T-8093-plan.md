# T-8093 Full Rust tests run off this computer count for a landing

Read on master, 2026-12-27. **Worth doing only if no test has to be built here afterwards, and only on Anita's yes to two questions (at the end).**

## Present state

- `finish` calls `checks/lib/master-tests.mjs#testMaster`, which runs `agent_cargo.py test --full --force`. That exits at once when
  `master_tests.py#passed` has the exact sim/ tree (its git tree id) on record. So the tie to the exact code exists already; what is missing is a way
  for a run elsewhere to get into that record.
- `--full` is one run, the demand build: its tests include all of the plain one's (`agent_cargo.py#test_suite`).
- **Compiling is most of it.** The six runs on record since 12-27 18:00 that compiled much took 266 to 633 s to compile and 88 to 247 s to run (`sim/target/agent-cargo-runs.jsonl`).
  Running even one leftover test here compiles the whole test program first. A list of "tests that still run here" would
  therefore save little, so there must be none.
- Twelve tests pass without testing anything where their data is missing: eleven through `have_packs` (`demand/intercity/tests.rs`), and `t7617_her_helsinki_strokes`.
- The Linux failure of `t6565_drawn_crossover_on_running_line_owes_nothing` is fixed on master already (cd837d12b): it compares to one part in 10^12, which is
  right, since the two lines add up the same length from different numbers of pieces. Nothing to do.

## Why not a cloud builder's note

A note saying "passed" is written by the one who ran it, so a slip can write it; someone has to ask for each run and fetch the answer, and a cloud builder can't
message the orchestrator without Anita's tap. GitHub's own test machines (a workflow file in the repo) start on a push, and GitHub keeps the
result with the commit. A run that didn't happen has no result, and nobody records anything.

## Rule

A sim/ passes the full tests when a full run of exactly that sim/ passed, here or on GitHub. A run where any test's data is missing is not a pass.

## Change

1. **Missing data fails when it must be there.** `have_packs` and `t7617_her_helsinki_strokes` share one function that says what is missing and, with
   `TW_DATA_REQUIRED=1`, panics with it. Without it they skip as today (the open-source copy). `agent_cargo.py test --full` outside a worker sets it too.
   So there is no list to keep: a new test whose data GitHub lacks fails there by name, that run is no pass, and the tests run here as today.
2. **`.github/workflows/sim-tests.yml`**, on a push to `master` or `tw/**` that touches `trainworld/sim/**`: a shallow checkout of `trainworld/`, rustc 1.99.0 (ours),
   the four packs the tests name (`tyo`, `gnm`, `suo`, `mtn`) as `<id>.market.json` from the live game's public data folder, whose address is the `tw-data` line of the game's
   page, then in `trainworld/sim`: `cargo test --profile agent --features demand --lib`, with `TW_DATA_REQUIRED=1` and `TW_NEXT_RULES=0`. Read-only permissions, no secrets, no pull request trigger, a time limit of 60 minutes.
3. **`master_tests.py`**: `from_github(sim)` lists the workflow's newest 50 runs (`gh run list --json headSha,status,conclusion,url`) and keeps those whose commit has exactly this
   sim/ (`_sim`). Success: `record(sim)` and print the run's address. Still running: wait for it, a line a minute. Failed, none, or no
   answer from GitHub: say so and return, and the tests run here. **A failure there is never recorded**: the run here decides, so a fault of Linux or of the network can't turn master red.
4. **`agent_cargo.py`**: the early exit of `test --full` also asks `from_github`, outside a worker.
5. **`master-tests.mjs#testMaster`**: before the run, `git push origin master`. If it is refused, say so and go on.
6. **`docs/orchestrator/landing.md`**, the two points on full runs: before a merge, push the rebased `tw/` branch, then `agent_cargo.py test --full` in it waits for GitHub instead
   of using cores. The line in landing.md that the landing agent never pushes gets this exception.

What a landing checks stays the same or gets stricter (step 1). Unchanged gap, here and there: the record goes by sim/ alone, though a few tests read files of `app/` and `pipeline/`.

## Checks

`test_agent_cargo.py`, `node --test trainworld/checks/chain.test.mjs`, and in `master_tests.py`'s tests one case with a faked `gh` answer: success on the same sim/ counts; on another sim/,
failed or unreadable does not. Then one real push of a `tw/` branch: the run is green, its log shows the twelve tests ran, and `test --full` here answers from it. No game run, no player text.

## Stop if

- Anita says no to either question.
- With its cache warm, GitHub's run takes over twice a full run here on free cores: report both times.
- A test other than the twelve fails on Linux: name it, don't loosen it.

## Ask Anita (both needed)

1. May GitHub run the Rust tests of the public maps repo on its own machines, and may each landing push master so they start? Free for a public repo as far as I know (from
   memory, to be checked on GitHub's pricing page before building). The runs and their logs are public, like the code.
2. One test reads your Helsinki day 308 save, 140 KB. May it go into the public repo as a test file? If not, that test has to be rebuilt on hand-laid track first.

(`.github/workflows/sim-tests.yml` is new and outside trainworld/, so the block below leaves it out. The save goes beside the test, under `sim/`.)

## Production files

- `trainworld/sim/src/demand/intercity/tests.rs#have_packs`
- `trainworld/sim/src/track/wasm/stroke_direct_tests.rs#t7617_her_helsinki_strokes`
- `trainworld/tools/master_tests.py`
- `trainworld/tools/agent_cargo.py`
- `trainworld/checks/lib/master-tests.mjs#testMaster`
- `trainworld/docs/orchestrator/landing.md`

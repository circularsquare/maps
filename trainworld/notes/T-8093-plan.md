# T-8093 Full Rust tests run off this computer count for a landing

Read on master, 2026-12-27. **Worth doing only if no test has to be built here afterwards.** Anita, 12-27: "yes let us keep a limit and enforce it. and if it goes fine for a few days we can consider doing more."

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

A sim/ passes the full tests when a full run of exactly that sim/ passed, here or on GitHub. A run where any test's data is missing is not a pass, nor is one that was refused, cancelled, stopped by its time limit or still going.

**The limit:** at most 10 runs a day (New York time), whoever pushed. The workflow itself refuses the rest.

## Change

1. **No test reads a save.** Anita, 12-27: she'd rather have no saves in the repo. `t7617_her_helsinki_strokes` holds two rules: a stroke between two curves of different size is the direct one
   with the right speed labels, and trains are held to what the labels say. Elsewhere the first is tested only on parallel track (`check_direct`) and the second only on other curves (`ramp_speed_tests.rs`), so it is rebuilt and not dropped, as
   `t7617_strokes_at_an_angle_hold_trains_to_their_labels`, on track laid in the test:
   - Run the old test once here and note, relative to node 1378, the place and heading of the rail it starts on and of the ends at nodes 1379 and 1382.
   - Lay that much track with `add_route`, each target on a map of its own, and draw the same two strokes with the same expected radii and labels ([319, 288] m, [67, 64] km/h; [72, 82] m, [32, 34] km/h) and the same limits.
   - Delete the old test. No expected value changes.
2. **Missing packs fail when they must be there.** `have_packs` panics with what is missing when `TW_DATA_REQUIRED=1`; without it the tests skip as today (the open-source copy).
   `agent_cargo.py test --full` outside a worker sets it too. So there is no list to keep: a new test whose data GitHub lacks fails there by name, that run is no pass, and the tests run here as today.
3. **`.github/workflows/sim-tests.yml`**, on a push to a `tw/**` branch that touches `trainworld/sim/**`, on the standard machine `ubuntu-24.04` (never a larger one, those cost money): a shallow checkout of `trainworld/`, rustc 1.99.0 (ours),
   the four packs the tests name (`tyo`, `gnm`, `suo`, `mtn`) as `<id>.market.json` from the live game's public data folder, whose address is the `tw-data` line of the game's
   page, then in `trainworld/sim`: `cargo test --profile agent --features demand --lib`, with `TW_DATA_REQUIRED=1` and `TW_NEXT_RULES=0`. Read-only permissions, no secrets, no pull request or manual trigger, `timeout-minutes: 45`.
   - **Not on master.** The orchestrator pushes master often, and a sim/ that passed on its `tw/` branch would use up a second run there. The cloud builders push `claude/...` only, so they start none.
   - **One job, its first step the limit** (before the checkout, so it answers in seconds). It asks GitHub for this workflow's runs created since midnight in New York and counts those with a run number up to its own. More than 10, a rerun of an old run (`run_attempt` over 1), or no answer: it says so and fails.
     Nothing keeps a count of its own: GitHub's list of runs is the count. Two pushes at once can't both slip in, since each has its own number. Refused and cancelled runs count too. The number stands once, as `MAX_RUNS_A_DAY: 10` at the top of the file, and changes only on Anita's word (a comment says so).
   - **`concurrency`** by branch, with `cancel-in-progress: true`: a newer push to the same branch cancels the older run.
   - No `continue-on-error` and no `if:` on any step, so the run is a success only when the limit, the data and every test were fine.
4. **`master_tests.py`**: `from_github(sim)` lists the workflow's newest 50 runs (`gh run list --json headSha,status,conclusion,url`) and keeps those whose commit has exactly this
   sim/ (`_sim`). Only a `conclusion` of exactly `success` counts. Success: `record(sim)` and print the run's address. Waiting or running: wait for it, a line a minute, 60 minutes at most. Failed, refused, cancelled, none a minute after the push, or no
   answer from GitHub: say so and return, and the tests run here. **A failure there is never recorded**: the run here decides, so a fault of Linux or of the network can't turn master red.
5. **`agent_cargo.py`**: the early exit of `test --full` also asks `from_github`, outside a worker.
6. **`master-tests.mjs#testMaster`**: before the run, `git push origin master:refs/heads/tw/master-tests`, which starts a run on master's own commit. Never forced. If it is refused, say so and go on. This happens only when that sim/ has no pass yet, so a landing never pushes master itself.
7. **`docs/orchestrator/landing.md`**, the two points on full runs: before a merge, push the `tw/` branch once, after its last rebase (a second rebase needs a new branch name, never a forced push), then `agent_cargo.py test --full` in it waits for GitHub instead
   of using cores. The line in landing.md that the landing agent never pushes gets this exception, for `tw/` branches only. A line there says what the limit is and where it is set.

What a landing checks stays the same or gets stricter (step 2). Unchanged gap, here and there: the record goes by sim/ alone, though a few tests read files of `app/` and `pipeline/`.

## Checks

`test_agent_cargo.py`, `node --test trainworld/checks/chain.test.mjs`, and in `master_tests.py`'s tests one case with a faked `gh` answer: success on the same sim/ counts; on another sim/,
failed, cancelled, still going or unreadable does not. Then, with `MAX_RUNS_A_DAY` at 0 on a trial `tw/` branch, one push: refused within a minute, and `test --full` doesn't count it. Then one real push of a `tw/` branch: the run is green, its log shows the eleven pack tests ran, and `test --full` here answers from it. No game run, no player text.

## Stop if

- The two strokes on laid track don't give the old test's radii and labels: say what they give. Don't write new numbers in.
- With its cache warm, GitHub's run takes over twice a full run here on free cores, or over the 45 minutes: report both times.
- Any test fails on Linux with its data there: name it, don't loosen it.

## Cost and what comes after

Free: GitHub's billing page says standard machines are free and unlimited for public repositories (checked by the orchestrator, 12-27). The runs and their logs are public, like the code.
What the limit can't stop: a `tw/` branch that changes the workflow file itself, since GitHub runs the file as it is on the pushed branch. A landing's file list shows such a change.
After a few days the orchestrator looks at `gh run list` (runs a day, refusals, times) and asks Anita about more.

(`.github/workflows/sim-tests.yml` is new and outside trainworld/, so the block below leaves it out.)

## Production files

- `trainworld/sim/src/demand/intercity/tests.rs#have_packs`
- `trainworld/sim/src/track/wasm/stroke_direct_tests.rs`
- `trainworld/tools/master_tests.py`
- `trainworld/tools/agent_cargo.py`
- `trainworld/checks/lib/master-tests.mjs#testMaster`
- `trainworld/docs/orchestrator/landing.md`

## Mid-build call, 12-27 (orchestrator)

The live game's packs don't fit master's code, so the 11 tests read a copy in sim/fixtures/market/. This replaces the pack download and
TW_DATA_REQUIRED. A test compares the copy's field names with today's rule and rows. The landing waits for Anita's OK on the landing.md
text (notes/T-8093-landing-text.md), since the landing command then pushes master to `tw/master-tests` by itself.

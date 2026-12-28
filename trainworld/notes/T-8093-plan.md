# T-8093 Full Rust tests run off this computer count for a landing

Read on master, 2026-12-27. **Worth doing only if no test has to be built here afterwards, and only on Anita's yes to the question at the end.**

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

1. **No test reads a save.** Anita, 12-27: she'd rather have no saves in the repo. `t7617_her_helsinki_strokes` holds two rules: a stroke between two curves of different size is the direct one
   with the right speed labels, and trains are held to what the labels say. Elsewhere the first is tested only on parallel track (`check_direct`) and the second only on other curves (`ramp_speed_tests.rs`), so it is rebuilt and not dropped, as
   `t7617_strokes_at_an_angle_hold_trains_to_their_labels`, on track laid in the test:
   - Run the old test once here and note, relative to node 1378, the place and heading of the rail it starts on and of the ends at nodes 1379 and 1382.
   - Lay that much track with `add_route`, each target on a map of its own, and draw the same two strokes with the same expected radii and labels ([319, 288] m, [67, 64] km/h; [72, 82] m, [32, 34] km/h) and the same limits.
   - Delete the old test. No expected value changes.
2. **Missing packs fail when they must be there.** `have_packs` panics with what is missing when `TW_DATA_REQUIRED=1`; without it the tests skip as today (the open-source copy).
   `agent_cargo.py test --full` outside a worker sets it too. So there is no list to keep: a new test whose data GitHub lacks fails there by name, that run is no pass, and the tests run here as today.
3. **`.github/workflows/sim-tests.yml`**, on a push to `master` or `tw/**` that touches `trainworld/sim/**`, on the standard machine `ubuntu-24.04` (never a larger one, those cost money): a shallow checkout of `trainworld/`, rustc 1.99.0 (ours),
   the four packs the tests name (`tyo`, `gnm`, `suo`, `mtn`) as `<id>.market.json` from the live game's public data folder, whose address is the `tw-data` line of the game's
   page, then in `trainworld/sim`: `cargo test --profile agent --features demand --lib`, with `TW_DATA_REQUIRED=1` and `TW_NEXT_RULES=0`. Read-only permissions, no secrets, no pull request trigger, a time limit of 60 minutes.
4. **`master_tests.py`**: `from_github(sim)` lists the workflow's newest 50 runs (`gh run list --json headSha,status,conclusion,url`) and keeps those whose commit has exactly this
   sim/ (`_sim`). Success: `record(sim)` and print the run's address. Still running: wait for it, a line a minute. Failed, none, or no
   answer from GitHub: say so and return, and the tests run here. **A failure there is never recorded**: the run here decides, so a fault of Linux or of the network can't turn master red.
5. **`agent_cargo.py`**: the early exit of `test --full` also asks `from_github`, outside a worker.
6. **`master-tests.mjs#testMaster`**: before the run, `git push origin master`. If it is refused, say so and go on.
7. **`docs/orchestrator/landing.md`**, the two points on full runs: before a merge, push the rebased `tw/` branch, then `agent_cargo.py test --full` in it waits for GitHub instead
   of using cores. The line in landing.md that the landing agent never pushes gets this exception.

What a landing checks stays the same or gets stricter (step 2). Unchanged gap, here and there: the record goes by sim/ alone, though a few tests read files of `app/` and `pipeline/`.

## Checks

`test_agent_cargo.py`, `node --test trainworld/checks/chain.test.mjs`, and in `master_tests.py`'s tests one case with a faked `gh` answer: success on the same sim/ counts; on another sim/,
failed or unreadable does not. Then one real push of a `tw/` branch: the run is green, its log shows the eleven pack tests ran, and `test --full` here answers from it. No game run, no player text.

## Stop if

- Anita says no to the question below.
- The two strokes on laid track don't give the old test's radii and labels: say what they give. Don't write new numbers in.
- With its cache warm, GitHub's run takes over twice a full run here on free cores: report both times.
- Any test fails on Linux with its data there: name it, don't loosen it.

## Ask Anita

May GitHub run the Rust tests of the public maps repo on its own machines, and may each landing that changes the simulation push master so they start? It is free: GitHub's billing page says standard
machines are free and unlimited for public repositories (checked by the orchestrator, 12-27). The runs and their logs are public, like the code.

(`.github/workflows/sim-tests.yml` is new and outside trainworld/, so the block below leaves it out.)

## Production files

- `trainworld/sim/src/demand/intercity/tests.rs#have_packs`
- `trainworld/sim/src/track/wasm/stroke_direct_tests.rs`
- `trainworld/tools/master_tests.py`
- `trainworld/tools/agent_cargo.py`
- `trainworld/checks/lib/master-tests.mjs#testMaster`
- `trainworld/docs/orchestrator/landing.md`

# T-6687 plan: Rust test runs take less time

**Call made mid-build, 12-15 19:04 (orchestrator, answering t6687's question 1):** Try master's command once, as the plan says. If it is refused, don't look for another spelling: finish everything else, then report with the refusal's exact text and the timing pair left for a builder. Question: "L1 requires master agent_cargo.py --tree t6687 test t5674_resplit_invariant_across_leg_flips after the second blank line. Only my tree command can reach the ledger per the brief. Should I try the master command here and stop on refusal, or have your builder run it as planned? I recommend the builder if the master command cannot claim cores. My first test is underway now."

Written 12-15 against master 82567a62a, from notes/T-6687-measure.md (b6687), notes/T-5738.md (the profile A/B: opt-level
0 rebuilds in 112-132 s where opt-level 1 takes 275 s, and runs the track suite in 1489 s instead of 245 s; 256 code
units bought nothing) and notes/rust-test-trim-2026-12-03.md. Nothing here was built or run. Tooling only.

## Simplest model and invariant
- **Each sim/ state is compile-checked in full once; a test run compiles only what it runs, at the opt-level that makes
  compile plus run shortest for it.**
  - Today every `agent_cargo.py test` re-runs all three checks (`CHECKS`: track features with every target, demand with
    every target, demand-only), 68 s after an edit, 226 s in a fresh tree. The brief line (brief.py `TEST_LINE`) also
    tells workers to run `check` first, so a worker's edit cycle runs the three checks twice: about 408 s, not 340.
  - A one-test run is 99% compile (271 s compile, 0.05 s running). Compile at opt-level 0 is about 2.3x faster (T-5738),
    and for one small test the 6x slower running costs under a second.
  - The `tw-sim-checked` stamp already stores "this sim/ passed the full check". Making the test runs honour it (skip
    when it holds) and stop pretending to be a full check removes the repeats without a new state.
- Nothing simpler: the levers people suggest first are already in or measured useless. lld is in (agent_cargo.py
  `_find_lld_link`, `_cargo_env`). Tests already build only the lib (`--lib`, T-5423), so the 20 bins are only in
  `check`, front end only. 256 code units: measured equal (T-5738). sccache skips incremental crates, and the crate's
  only dependency is wasm-bindgen. A shared target folder was ruled out (T-4672: cargo takes one tree's sources as built
  by another). Splitting the crate: tests are unit tests on private items, so the track code and its 60k test lines
  stay one crate; the split would save part of the front end only (about 20 s of an edit rebuild). Not worth a
  restructure.
- Track rules: none touched; rows added 0, removed 0.

## Options, minutes per run (one-test run today 5.7 min; full run 14.6 min in a fresh tree)
| Change | One-test run | Full run | How sure | Work |
|---|---|---|---|---|
| L1 test runs check only the feature sets they build; every check skips when the stamp holds | -0.75 min (68 -> about 23 s); a worker following today's brief also drops its own `check`: -1.9 min (about 408 -> 295 s, 28%) | fresh tree: 0 (full still checks everything); at landing after the worker's `check` on the same sim/: -1.1 to -3.8 min | high: the three check times are measured separately | about 50 min |
| L2 named-test runs at opt-level 0 | -2.6 min after L1 (compile 271 -> about 115 s: 295 -> about 140 s, 53%); first run in a fresh tree: 446 -> about 140 s compile, -5 min | 0 (stays opt-level 1) | medium: T-5738 measured 112-132 s on a smaller crate (scale 446/382: about 130-155 s) | about 60 min |
| L3 the warm seed may be thrown away by rustc (probe in L1) | first run in a tree: up to -5 min at opt 1 | up to -5 min (446 s -> an edit-sized rebuild) | low: suspected, not shown | probe: in L1; fix: an Opus spike, about 90 min, only if shown |
| Landing's `--full` claims up to 6 cores when free | 0 | -2 to -4 min when 6 are free | low: the ledger read 14 of 14 claimed today | about 20 min; the orchestrator's call, not planned |
| `(changed)` runs at opt-level 0 too | | | decide from L1's log: worth it while the changed modules' tests run under about 30 s at opt-level 1 (155 s compile saved / 5 extra runs of the test time) | after L2 |

After L1+L2 a one-test run is about 2.3 min instead of 5.7 (about 60% off; 6.8 min with today's check-first habit).
A full run is unchanged in a fresh tree: its 446 s cold compile and 204 s of tests are L3's and the cores' to cut.

## Landing 1 (T-6687): checks run once per sim/, and the log splits compile from running
- `trainworld/tools/agent_cargo.py`
  - `compile_check`: takes which entries of `CHECKS` to run; returns at once when `tw-sim-checked` holds the current
    sim/ hash (the same `stamp_matches` the `--full` skip uses); writes the stamp only after all three passed.
  - `_run`: `test --full` checks all three (as today, so the landing step `rustStep` in checks/agent-tree.mjs and the
    tested-stamp skip keep their meaning). Any other test run checks only the entries for the suites `test_suites` will
    run: track suite -> `CHECKS[0]`, demand suite -> also `CHECKS[1]`. It still runs before the core claim (T-5755).
    `check` with no arguments runs all three, as today.
  - `log_run` (and the worker record in `_run`): two more optional fields, `compile_s` and `run_s`, summed over the
    suites a run builds (a `--demand` run has two cargo calls: each suite's compile is its start to its own first
    `Running` line, seen by the parse callback, and its run is the rest). Optional keyword arguments, so the existing
    callers stay as they are. `cargo_progress` keeps working with no arguments (test_progress.py calls it so). L2 and
    the `(changed)` decision read the fields.
  - Docstring: `test` lines say what it checks now.
- `trainworld/tools/brief.py`: `TEST_LINE` becomes "agent_cargo.py test while you work (it checks what it builds
  first); agent_cargo.py check once before you report (the report is held until it passes)", tools/ part as today. The
  "Code written first" line (`brief.py` near :407) keeps `check` but after the filtered test: "once one filtered test of
  your own case passes and agent_cargo.py check is clean".
- `trainworld/CLAUDE.md` "Rust" bullet: one clause, "`check` once before reporting".
- **Seed probe (no code):** right after this tree's first `agent_cargo.py test`, with the seed stamp's sim equal to the
  tree's merge-base sim (else say "inconclusive"), count the `.o` files in the new session folder under
  `sim/target/agent/incremental/trainworld_sim-*` that still share a hard link with the seed (`st_nlink > 1`), against
  all of them. Zero shared means rustc threw the seed's cache away. The suspect: the seed is built in another folder
  (main tree, or a kept tree like t6544), and rustc's incremental cache is keyed on the working directory, so every
  tree's first build is a full one (the measure's 446 s). One-off script in the scratchpad; result and figures go in
  notes/T-6687.md.
- **Stop rule (against master, same session, same tree):** a blank line in track/runs.rs `open_ends`, then the tree's
  `agent_cargo.py test t5674_resplit_invariant_across_leg_flips`; then a second blank line there and master's copy on
  the same tree (`<maps>/trainworld/tools/agent_cargo.py --tree <name> test t5674_resplit_invariant_across_leg_flips`).
  Each run follows its own fresh edit, so both checks start equally stale. L1 holds if its check step is shorter than
  master's and the test step is the same within noise. If a worker run refuses master's copy with `--tree`, the builder
  stops and the orchestrator's builder runs that one command. Revert both blank lines by hand.

## Landing 2 (T-6687b, after L1): named-test runs build at opt-level 0
- `trainworld/sim/Cargo.toml`: `[profile.agent-quick]`, inherits `agent`, `opt-level = 0`, with a one-line why
  (T-5738's figures). Release, wasm and agent unchanged; the shipped WASM's code does not change.
- `trainworld/tools/agent_cargo.py`
  - New `test_profile(key, harness, test_env, runs)`: `agent-quick` for a run with test names; `agent` for `--full`,
    `(changed)`, `--ignored` (in `harness`), and `--save` or `--secs` (these reach only `test_env` as `T6179_SAVE` and
    `T6179_SECS`, from `parse_test_opts`): the real-save probes, heavy by construction. A named key whose last
    `agent-quick` run in `agent-cargo-runs.jsonl` spent more than `QUICK_MAX_RUN_S` running goes back to `agent`. Its
    value comes from T-5738: opt-level 0 saves about 155 s of compile and makes running about 6x slower, so past about
    185 s of running at opt-level 0 the quick build loses. This is what catches the two tests over 60 s
    (t3651_passing_tracks_click_order_never_matters, t5280_long_line_stop_tiers_and_platform_reach_match) and
    real-save tests run by name.
  - `_test_cmd` takes the profile; `run_cargo_captured` gets it so a corrupt incremental folder is cleared in the
    right profile (`incremental_dir`); `log_run` stores `profile`.
  - `seed_parts`: the `agent-quick` folder too; `seed_target`'s "already have it" test per part, not on `agent` alone.
  - `warm_seed` `warm_cmds`: one more line, the quick lib test build with `--no-run` (about 140 s more in the
    background refresh); its freshness check (`has_agent`) also wants the quick folder.
- `trainworld/checks/agent-tree.mjs`
  - `keepSeed`: when the kept tree has no `agent-quick` folder, carry the old seed's over, as it already does for
    `wasm32-unknown-unknown`; otherwise a tree that ran only `--full` wipes it from the seed.
  - `seedFresh`: fresh only with both `agent` and `agent-quick`, so `maybeWarmSeed` rebuilds a seed missing the quick
    folder.
- `trainworld/tools/test_agent_cargo.py`: `test_test_cmd_*` take the profile; `test_main_filtered_run_never_stamps_tested`
  now expects `--profile agent-quick` for its named run `t5418_`; a new test shows `test_profile` picks quick for a
  named run, agent for full, changed, `--ignored`, a `test_env` with `T6179_SAVE` or `T6179_SECS`, and a named key
  whose last quick run ran longer than the limit; `test_parts_never_include_debug` also expects `agent-quick`.
- **Stop rules (against master, same session, same tree):** after the Cargo.toml change both profiles are cold. Run
  master's copy (`<maps>/trainworld/tools/agent_cargo.py --tree <name> test t5674_resplit_invariant_across_leg_flips`,
  opt-level 1) and the tree's (opt-level 0) back to back: the cold pair. Then a blank line in track/runs.rs `open_ends`
  and the tree's run; a second blank line and master's run: the warm pair. Compare `duration_s` within each pair (the
  test itself runs under a second). L2 holds if both quick runs are shorter. Revert by hand. Same fallback as L1 if
  `--tree` is refused.
- **What it costs:** the Cargo.toml edit makes every tree's next build a full one until `warm-seed` refreshes (the
  landing triggers it). A tree gains a second incremental folder (about 1 GB; the 60 GB guard is unchanged). A worker
  that ran only named tests reaches landing with no opt-level 1 build, so the landing's `--full` compiles cold: about
  +3 min there, against about -15 min over a worker's 6.5 test runs. If a named test overflows its stack at opt-level 0,
  that is the frame size, not the test: raise `RUST_MIN_STACK` for quick runs in `_cargo_env`, and say so.

## Readers (grep, master 82567a62a)
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `CHECKS` | agent_cargo.py:90, :638-641; test_agent_cargo.py:112-115 | agent_cargo.compile_check |
| `compile_check` | agent_cargo.py:633, :1576; test_agent_cargo.py:80, :132, :230; test_worker_allowlist.py:712 (a mock) | agent_cargo._run |
| `log_run`, `read_runs`, `runs_log` (L1 adds optional fields) | gemini_agent.py:653-654; test_builder.py:383-386; test_gemini_agent.py:673-719; test_worker_allowlist.py:653-755 | agent_cargo.log_run |
| `cargo_progress` (stays callable with no arguments) | agent_cargo.py:732; test_progress.py:52-68 | agent_cargo |
| "check first" wording | brief.py:34 (`TEST_LINE`), :407 ("Code written first") | brief.py |
| seed folders (L2) | agent-tree.mjs:139-144 (`seedFresh`), :199-256 (`keepSeed`, wasm carried over at :239-241) | agent-tree.mjs / agent_cargo.seed_parts |
| `tw-sim-checked` stamp | agent_cargo.py:95, :573, :645; twpaths.py:50 | agent_cargo.compile_check |
| `checked` (report gate) | gemini_agent.py:629 (`report_held`), called by builder.py:422, claude_agent.py:488, codex_agent.py:399, gemini_agent.py:593, :691 | agent_cargo.checked |
| `test --full` at landing | checks/agent-tree.mjs:672 (`rustStep`), :699, :986 | agent-tree.mjs |
| profile name "agent" | agent_cargo.py:366, :384, :444, :463, :641, :687, :729, :753, :1263, :1370-1373, :1651 | sim/Cargo.toml `[profile.agent]` |
| `agent-cargo-runs.jsonl` | agent_cargo.py:1004 (`runs_log`), :1012 (`read_runs`), :1028 (`log_run`), :1043 (`streaks`), :1059, :1070 | agent_cargo.log_run |

## Deletes
- L1: the second check pass a test run makes after a worker's `check` (by the stamp skip); `TEST_LINE`'s "check first".
- L2: none.

## What the player will see
Nothing. No game code, text, figures or WASM change; no changelog item.

## Not asked for
None.

## Edit time
No game code changes. No whole-world scan, cache skip or per-edit work.

## Derived state
- The existing `tw-sim-checked` and `tw-sim-tested` stamps, now read by every check. Both hash sim/ before the run, so
  an edit during a run leaves a stamp that does not match.
- L2: a second build folder per tree and in the seed, kept by cargo; the log's `profile` field drives `test_profile`.

## Production files
- L1: `trainworld/tools/agent_cargo.py#compile_check#_run#log_run#cargo_progress`, `trainworld/tools/test_agent_cargo.py#*`,
  `trainworld/tools/brief.py#TEST_LINE#build`, `trainworld/CLAUDE.md`
- L2: `trainworld/sim/Cargo.toml`, `trainworld/tools/agent_cargo.py#test_profile#_test_cmd#_run#run_cargo_captured#log_run#seed_parts#seed_target#warm_seed`,
  `trainworld/checks/agent-tree.mjs#keepSeed#seedFresh`, `trainworld/tools/test_agent_cargo.py#*`

## Done command and tests
- `venv/Scripts/python.exe -m unittest discover -s trainworld/tools -p "test_agent_cargo.py"`; in L1 also
  `test_gemini_agent.py`, `test_claude_agent.py`, `test_builder.py` (the report gate and the run log), `test_brief.py`,
  `test_progress.py` and `test_worker_allowlist.py`, each with the same command and its own `-p`.
- L1 tests show: a non-full test run calls `compile_check` with only the track entry (and the demand one when the demand
  suite runs); `compile_check` returns 0 without calling cargo when the stamp holds; a non-full run never writes
  `tw-sim-checked`; a full run still checks all three and stamps both. Copy the mocks of
  `test_check_first_and_unclaimed` and `test_main_full_run_stamps_tested`.
- `node trainworld/checks/gates.mjs --change tooling`.
- Budget: the stop-rule runs only (L1: two named runs, the tree's own and master's; L2: four, two cold and two warm).
  No game checks, no benchmarks.

## Plan check answers (notes/T-6687-check.md)
- Stop rules now time master's agent_cargo.py on the same tree in the same session, each run after its own fresh edit.
- All five gaps were right and are fixed above: `test_profile` reads `test_env`; `keepSeed` and `seedFresh` are in L2;
  brief.py's "Code written first" line is in L1; `test_main_filtered_run_never_stamps_tested` changes in L2; the extra
  readers, the per-suite sum of `compile_s` and `run_s`, and the wider done command are in L1.
- No goal tag: right as stated, and none is added. GOALS.md's goals are about the game (its one speed goal is loading
  and editing within 20% of 0.4.7), and agents' test runs serve none of them.

## Tasks to file
- **T-6687b [P2] {L:checks} {after:T-6687} Tests run by name build unoptimised, compiling faster**
  - Context: Landing 2 of notes/T-6687-plan.md. A named test spends 99% of its wait compiling (271 s compile, 0.05 s
    running). A new agent-quick profile at opt-level 0 compiles in about 115 s. Runs that are full, changed-module,
    real-save, or slow last time stay at opt-level 1. The seed keeps both folders. About 60 min, Claude Sonnet.
  - Goal: A worker's run of one named test waits about 2.3 minutes, down from 5.7.

## Estimate and builder
- L1 about 50 min, L2 about 60 min (T-3664's profile landing: 21 min with no measuring; each adds one or two
  4-8 min builds). Claude Sonnet for both: files known, success is a logged figure. L3's fix, if the probe shows it, is
  an Opus design spike (nobody has worked out a stable build path that keeps the seed usable on stable Rust).

VERDICT: simplest

# T-7775 plan: builders wait far less for Rust builds

Written 2026-12-26 against master fcb38e6b0. Nothing was built, run or changed. This follows `build-waits-2026-12-24.md`; its fixes A, B, D, E and F are in. Nothing here changes the shipped game or any player text.

## What was measured
12-23 18:00 to 12-26 18:50 (3.03 days), from the timestamps in the Claude and Astra agents' own transcripts (1,613 Rust commands in 127 trees) and 263 `finish-*.log`. Gemini agents are missing: their logs keep no output. Waits are read from progress lines, so up to half a minute off per run. Scripts: `artifacts/trainworld/scratch/t7775/` (`collect.py`, then `an.py`, `an7.py`; `fin.py` for landings).

| Agents' commands, minutes in all | Runs | Total | Median | Waiting for cores | Compile check | Compile and link | Tests running |
|---|---|---|---|---|---|---|---|
| Filtered tests | 568 | 3,028 | 3.6 | 334 | 2 | 2,454 | 226 |
| `test --full` (some refused or skipped) | 140 | 1,036 | 4.3 | 128 | 126 | 520 | 262 |
| WASM | 248 | 1,355 | 4.3 | 190 | - | 1,150 | - |
| `check` | 312 | 688 | 1.5 | 11 | 670 | - | - |
| Several in one command | 193 | 1,607 | 4.4 | 108 | 116 | 1,229 | 153 |
| Figures, refused runs, compile errors | 152 | 348 | - | 8 | 1 | 335 | 4 |
| **All, about 2,660 a day** | 1,613 | **8,062** | 3.0 | **779 (10%)** | **915 (11%)** | **5,695 (71%)** | **645 (8%)** |

- **Compiling is the wait, cores are not.** Linking isn't logged apart. A rebuild after a comment edit took 27 s in all, link included (T-5738), and there is one test binary per suite, so fewer binaries win nothing.
- **From asking to the first test, evenings (18:00 on):** median 4.6 min, 39% within 3 min. The first run in a tree: 8.0 min, none within 3. Later runs: 2.9 min, 51% within 3.
- **The same code compiled again:** 185 warm copies went into 105 trees and saved only the three small dependencies. Our own crate was compiled whole each time.

| Compile time only, one command at a time | Cold (first of its kind after a warm copy) | Warm |
|---|---|---|
| Filtered test | 104 runs, median 7.8, mean 9.1 min | 346 runs, median 2.9, mean 4.0 |
| `check` | 103 runs, median 3.4, mean 3.6 | 195 runs, median 1.1, mean 1.5 |
| WASM | 111 runs, median 4.5, mean 5.0 | 136 runs, median 3.0, mean 4.4 |

- **Landings:** 89 changed sim/. `finish` ran the full tests 101 times (48 before the merge, until T-7780; 53 after it) and skipped 34 already recorded as passed. So a landing causes about 1.1 full runs of its own, on top of the builder's (57 trees ran one). A run after the merge: median 12.9 min, 758 min in all. **3 of the 53 failed, so they stay.**

## Why the warm copy does nothing
rustc puts the folder it was started in into the key of its saved work (`working_dir: RealFileName [TRACKED]` in rustc 1.99's `options.rs`). When the key differs, `rustc_incremental/persist/load.rs` drops all of it. The seed is built in one folder and used in another, so it is always dropped. T-6687 saw 0 of 16 units kept and didn't know why. `--remap-path-prefix` doesn't help: it is in the key too.

Two folders already keep one path from task to task, and their work is reused although every build brings another task's change: the main tree's WASM after a landing takes a median 2.3 min for both modules, and `round-bench` 1.2 min a module. A new tree takes 3.7 min a module.

## The rule
**rustc sees the same few folders forever; trees come and go behind them.**

## Changes, by minutes saved per day
| | Saves a day | Work |
|---|---|---|
| 1. Trees build in six fixed build folders instead of a copy each | **about 275 min** of agents' waiting (10% of all their Rust time; a tree's first test compile 7.8 to about 2.9 min, 63% less) | Opus, 60-90 min, mostly waiting for its proof builds |
| 2. One suite per test run: the demand one when demand is needed, never both | **about 130 min**: 74 of agents' waiting, 56 of landings' full runs (22% of those) | Sonnet, about 20 min |
| 3. `wasm` ends at once when the tree's WASM is already this sim/ | **about 24 min**, about half of it once 1 is in | Sonnet, about 15 min, with 2 |

Land 2 and 3 together first: small, and nothing depends on 1. Then 1 alone.

After all three the first run in a tree should be like a later one, so about 2.9 min on an evening, near half of them within 3. That meets the goal at the median, barely. What is left is the front half of the compiler on one 265,000-line crate.

## Landing A (changes 2 and 3)
1. **`agent_cargo.py#test_suites`** returns one suite: `--features demand --lib` when demand is needed (as decided now), else the plain one. The loop over suites in `_execute` goes.
   - The demand build holds every track test. In t7757's full run tonight the plain suite listed 1,472 tests, the demand one 1,816, and all 1,472 names are among them. In `src/`, every `not(feature = "demand")` is for WASM only, so natively it is the same code.
   - The plain build must still compile: `--full` runs `check` first, whose first entry is the plain feature set with its tests, and a landing runs the same check before the merge.
   - One test in `test_agent_cargo.py`: no `cfg` under `sim/src` has `not(feature = "demand")` without `target_arch = "wasm32"`, `src/heap.rs` aside (itself WASM only). That is what keeps the claim true.
2. **`agent_cargo.py wasm`** without `--demand`/`--all`: when `.sim-tree` equals `sim_tree()`, both modules exist, and none of the three files outside sim/ that `snap_wasm.py#INPUTS` names is newer than them, print "already built from this sim/" and exit 0. Import that list, don't copy it.
3. **`agent-tree.mjs new`** copies the game json before the WASM, and writes `.sim-tree` when `mainWasmFresh()` and the tree starts at master. Today it copies fresh bindings without the stamp. 11 builders' first WASM builds (73 min) came before any logged edit, script or rebase, in trees whose copy was fresh.

**Prove it:** `venv/Scripts/python.exe -m unittest trainworld/tools/test_agent_cargo.py`; in the new tree `agent_cargo.py wasm` ends in seconds, and after a one-character change in sim/ it doesn't. The next landing's log has one `test result:` line, with demand's count (1,816 or more, ignored included).

## Landing B (change 1)
**First, a probe, about a minute, before any other code:** a 10-line crate in the scratch folder, copied to two folders with different text. Build both with `incremental = true` through one junction and one `CARGO_TARGET_DIR`, touching `lib.rs` between, with a `RUSTC_WRAPPER` that prints its folder. It must print the junction's path (not the real one), and the second build must keep saved units. The same once through `npm run` and `wasm-pack`. If cargo gives the real path, stop: this landing falls. If only `wasm-pack` does, WASM still gets the build folder but no reuse, and that costs 24 of the 275.

1. **Build folders** `.tw-trees/_build/1` to `6`, each with `target/` (kept), `tree` (a junction to the tree using it), `last` (that tree's name) and `lock`.
2. **`build_folder()` in `agent_cargo.py`**, a context manager around everything that runs cargo for a tree under `.tw-trees/`: check, test, wasm, figures, `cargo`. The main tree keeps its own target: its path never changes.
   - Takes a free folder: the one this tree used last, else the one unused longest. All taken: waits, with a progress line. The lock is the system's (`cores.os_lock`), so a killed run frees it.
   - Taken after the core claim, so nobody holds a folder while waiting for cores. Held until the tests end, since the test program sits in it and finds its files through `tree`.
   - When `last` is another tree: writes `last`, then `touch_crate_roots`. Cargo compares only file times and would otherwise run the other tree's program (why T-4672 refused a shared folder). rustc itself compares contents.
   - **Guard:** after such a switch the first cargo call must print `Compiling` or `Checking trainworld-sim`. If not, the run fails with "this build folder still holds <tree>'s build".
   - cargo and npm start in `<folder>/tree/...` with `CARGO_TARGET_DIR=<folder>/target`. The junction goes with `os.rmdir`, never a recursive delete.
3. Logs, stamps, `agent-cargo-runs.jsonl` and `master-game-json` stay in the tree's own `sim/target`.
4. **`twpaths.py#writable`**: `_build/` replaces the seed's lock and readers. `disk.py#rust` prunes `_build/*/target` as it does the seed's.

**What it could break**
- **A tree tested with another tree's program.** The worst case, because it would be silent. The touch prevents it and the guard catches it.
- A build killed halfway leaves its folder to the next tree. The clear-and-retry in `run_cargo_captured` covers that, as today.
- A long test or figure run keeps a folder for up to 50 min. More than six Rust commands ran at once 2% of the time, so six is enough. It is one constant.
- Disk: 5-6 GB a tree today plus 15 GB for the seed; after, about 8-10 GB a folder, so 50-60 GB in all whatever the number of trees. An estimate.

**Prove it**
- Unit tests: two trees never share a folder; a killed holder frees it; a switch touches the roots, a repeat doesn't; no `Compiling` line after a switch fails the run.
- Two trees with one test whose expected number differs, run in turn in the same folder: each gets its own answer.
- A count, not a time: in the second tree's new session folder, the `.o` files with more than one hard link, against all of them. Today 0. Must be over 80% (a one-task edit kept 704 of 728).
- Two days later `collect.py` and `an7.py` again (a few minutes, one core): cold and warm medians within a minute of each other.

**Switching over:** trees made before it keep their own copy of `agent_cargo.py` and go on as now; without a seed they compile three small dependencies more. After the landing the orchestrator deletes `.tw-trees/_seed` (15 GB), and `sim/target/agent` and `sim/target/wasm32-unknown-unknown` in trees that have rebased.

## What is deleted
- A: the second suite, its loop, and "runs both" in the script's header and tests.
- B, about 500 lines: `seed_paths`, `read_seed_stamp`, `master_sim_info`, `_register_reader`, `_unregister_reader`, `_live_readers`, `_cleanup_old_dirs`, `SEED_*`, `seed_file_action`, `_link_seed_files`, `seed_parts`, `seed_target`, `warm_seed` and its command; in `agent-tree.mjs` everything from `seedRoot` to `maybeWarmSeed`, and `warm-seed`; `disk.py#_seed_available`; their tests. `_acquire_lock` stays for the full run's lock.
- Later, when no old tree is left: parking of build folders in `park.mjs`, which then has only small files to delete.

## Left out, and why
- **Taking a builder's full pass as the landing's.** 19 of 47 landings of one tree reran the suite within 4 hours of a builder's pass: at most 80 min a day. A worker's pass covers only the track tests when demand is untouched, and no builder waits for this run.
- **Two landings sharing a full run.** `--and` does this already, for up to four trees. Each pair saves 12.9 min of computer time and nobody's waiting.
- **Keeping the compile check's pass across trees:** 17 min a day.
- **Opt-level 0 for filtered runs:** a second set of builds in every folder; tests ran six times slower (T-5738). Look again if warm builds stay over 3 min.
- **sccache:** it skips incremental crates. **Splitting the crate:** days of work. **More cores a build:** the slow half runs on one.
- **Waiting for cores (10%):** T-7931 changed that today; measure it again first.

## Production files
Landing A:
- `trainworld/tools/agent_cargo.py#test_suites#_execute`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/checks/agent-tree.mjs#main`

Landing B:
- `trainworld/tools/agent_cargo.py#*`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/checks/agent-tree.mjs#keepSeed#maybeWarmSeed#seedFresh#removeTree#finishRound#main`
- `trainworld/checks/park.mjs#parkVerdict`
- `trainworld/checks/park.test.mjs`
- `trainworld/tools/twpaths.py#writable`
- `trainworld/tools/worker_allowlist.py#AGENT_CARGO_REFUSED`
- `trainworld/tools/test_worker_allowlist.py`
- `trainworld/tools/ops/disk.py#rust#_seed_available`
- `trainworld/tools/ops/test_disk.py`
- `trainworld/tools/ops/worktrees.py#ALWAYS_SKIP`
- `trainworld/board/build.py`
- `trainworld/docs/ops-checks.md`

# T-7775 plan: builders wait far less for Rust builds

Written 2026-12-26 against master fcb38e6b0. Nothing was built, run or changed. This follows `build-waits-2026-12-24.md`; its fixes A, B, D, E and F are in. Nothing here changes the shipped game or any player text.

**This task builds landing A only.** Landing B, the build folders, is T-7947: notes/T-7947-plan.md. Sonnet, about 35 min. Its check: notes/T-7775-check.md (Neon, 12-26: PASS WITH FIXES, all taken in or answered).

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

## The rule, for landing B
**rustc sees the same few folders forever; trees come and go behind them.**

## Changes, by minutes saved per day
| | Saves a day | Work |
|---|---|---|
| 1. Trees build in six fixed build folders instead of a copy each | **about 275 min** of agents' waiting (10% of all their Rust time; a tree's first test compile 7.8 to about 2.9 min, 63% less) | Opus, 60-90 min, mostly waiting for its proof builds |
| 2. One suite per test run: the demand one when demand is needed, never both | **about 130 min**: 74 of agents' waiting, 56 of landings' full runs (22% of those) | Sonnet, about 20 min |
| 3. `wasm` ends at once when the tree's WASM is already this sim/ | **about 24 min**, about half of it once 1 is in | Sonnet, about 15 min, with 2 |

2 and 3 are landing A: small, and nothing depends on 1. 1 is landing B, alone, after it.

After all three the first run in a tree should be like a later one, so about 2.9 min on an evening, near half of them within 3. That meets the goal at the median, barely. What is left is the front half of the compiler on one 265,000-line crate.

## Landing A (changes 2 and 3)
1. **`agent_cargo.py#test_suites`** returns one suite: `--features demand --lib` when demand is needed (as decided now), else the plain one. The loop over suites in `_execute` goes.
   - The demand build holds every track test. In t7757's full run tonight the plain suite listed 1,472 tests, the demand one 1,816, and all 1,472 names are among them. In `src/`, every `not(feature = "demand")` is for WASM only, so natively it is the same code.
   - The plain build must still compile: `--full` runs `check` first, whose first entry is the plain feature set with its tests, and a landing runs the same check before the merge.
   - One test in `test_agent_cargo.py`: no `cfg` under `sim/src` has `not(feature = "demand")` without `target_arch = "wasm32"`, `src/heap.rs` aside (itself WASM only). That is what keeps the claim true.
2. **`agent_cargo.py wasm`** without `--demand`/`--all`: when `.sim-tree` equals `sim_tree()`, both modules exist, and none of the three files outside sim/ that `snap_wasm.py#INPUTS` names is newer than them, print "already built from this sim/" and exit 0. Take the list from `snap_wasm.py`, imported inside this check: `snap_wasm.py` imports `agent_cargo` at its top, so an import at the top here would be circular.
3. **`agent-tree.mjs new`** copies the game json before the WASM, and writes `.sim-tree` when `mainWasmFresh()` and the tree starts at master. Today it copies fresh bindings without the stamp. 11 builders' first WASM builds (73 min) came before any logged edit, script or rebase, in trees whose copy was fresh.

**Prove it:** `venv/Scripts/python.exe -m unittest trainworld/tools/test_agent_cargo.py`; in the new tree `agent_cargo.py wasm` ends in seconds, and after a one-character change in sim/ it doesn't. The next landing's log has one `test result:` line, with demand's count (1,816 or more, ignored included).

## What is deleted
The second suite, its loop, and "runs both" in the script's header and tests.

## Left out, and why
- **Taking a builder's full pass as the landing's.** 19 of 47 landings of one tree reran the suite within 4 hours of a builder's pass: at most 80 min a day. A worker's pass covers only the track tests when demand is untouched, and no builder waits for this run.
- **Two landings sharing a full run.** `--and` does this already, for up to four trees. Each pair saves 12.9 min of computer time and nobody's waiting.
- **Keeping the compile check's pass across trees:** 17 min a day.
- **Opt-level 0 for filtered runs:** a second set of builds in every folder; tests ran six times slower (T-5738). Look again if warm builds stay over 3 min.
- **sccache:** it skips incremental crates. **Splitting the crate:** days of work. **More cores a build:** the slow half runs on one.
- **Waiting for cores (10%):** T-7931 changed that today; measure it again first.

## Files of landing A (in since 12-25)
- `trainworld/tools/agent_cargo.py#test_suites#_execute`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/checks/agent-tree.mjs#main`

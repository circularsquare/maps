# T-7947: trees share six fixed Rust build folders

This is landing B of notes/T-7775-plan.md: read that plan first, for what was measured, why the warm copy does nothing, and what is left out.
Its check (notes/T-7775-check.md, Neon, 12-26: PASS WITH FIXES, all taken in or answered) covers both landings.

**The rule: rustc sees the same few folders forever; trees come and go behind them.**
Saves about 275 min of agents' waiting a day, by estimate: a tree's first test compile goes from 7.8 to about 2.9 min, 63% less. That takes a build after a switch to be as fast as a later build in one tree. `round-bench` and the main tree's WASM come close to that today.

**After T-7775 and after T-7938** (tree t7938): both change files this one does, T-7938 `tools/ops/disk.py` and its test. Start from a master that has both.
Opus, 60-90 min, mostly waiting for its proof builds.

## First: the probe, about a minute
Write the switch (step 2) and its test `BuildFolderCargoTest` in `test_agent_cargo.py` before anything else. The test runs real cargo on a 10-line crate in its own temp folder. The builder may run it (raw `cargo` is refused to workers, unittest isn't), from its tree:

    ../../venv/Scripts/python.exe -m unittest -k BuildFolderCargo trainworld/tools/test_agent_cargo.py

Two copies of the crate that print different words, the second with older file times, built in turn through one junction and one target folder:
- A `RUSTC_WRAPPER` that notes its folder sees the junction's path both times, never the real one.
- The second build prints its own word, although its files are older.
- The second build keeps saved work: some `.o` files in its new session folder have more than one hard link.
- The switch is cut short after each of its steps in turn, by an exception. The next run still prints its own word.

**If rustc sees the real path or no saved work is kept, stop and report: this landing falls.** The test stays afterwards, since a wrong program would be silent. It should take under 20 seconds.

## Steps
1. **Build folders** `.tw-trees/_build/1` to `6`, each with `target/` (kept), `tree` (a junction to the tree using it), `last` (that tree's name) and `lock`.
2. **`build_folder()` in `agent_cargo.py`**, a context manager around `check`, `test`, `wasm` and `figures` for a tree under `.tw-trees/`. The main tree keeps its own target, since its path never changes.
   - **Tie first:** `win_pin.tie()` moves into it, before the lock. Today `compile_check` runs before the tie, so a killed check leaves cargo running. Here that cargo would go on writing into a folder another tree has taken.
   - **Lock:** `cores.os_lock` on `lock`, opened `a+b`. Windows frees it when the process dies. It takes the folder this tree used last if free, else the one unused longest. All taken: waits, with a progress line.
   - **Switch,** when `last` is missing or names another tree, in this order:
     1. delete `last`;
     2. remove the junction with `os.rmdir`, passing over `FileNotFoundError`, and make it point at this tree;
     3. delete every `.fingerprint/trainworld-sim-*` folder under `target/*/` and `target/*/*/`;
     4. write `last`.

     Killed anywhere in this, `last` is missing and the next run does all of it again.
   - Step 3 is what keeps trees apart. Those small folders are how cargo knows a build is up to date; without them it must compile the crate, whatever the file times and for every kind of build. rustc's saved work is elsewhere (`incremental/`) and stays; rustc compares contents.
   - `os.rmdir` also removes a junction whose tree is gone, and refuses a real folder with files in it. Never a recursive delete.
   - cargo and npm start in `<folder>/tree/...` with `CARGO_TARGET_DIR=<folder>/target`.
3. **When it is held.** `compile_check` takes a folder and gives it back by itself, before `claim()`. Tests, WASM and figures take one after the claim and hold it until their program ends, since that program sits in it. Nobody waits for cores while holding a folder.
4. **`agent_cargo.py cargo ...` keeps the tree's own `sim/target`.** Its programs are run later, after any lock is gone (`frontier.py` does), and by then a shared folder may hold another tree's.
5. Logs, stamps, `agent-cargo-runs.jsonl` and `master-game-json` stay in the tree's own `sim/target`.
6. **`twpaths.py#writable`**: `_build/` replaces the seed's lock and readers.
7. **`disk.py#rust`** prunes `_build/*/target`. It tries each folder's lock without waiting, skips a folder in use, and holds the lock until its deletes end.
8. `ALWAYS_SKIP` in `worktrees.py` names `_build`. `resolve_tree_dir` needs no name for it: a folder without `.git` is refused already, so `_seed` leaves its list. `touch_crate_roots` moves to `snap_wasm.py`, its only user left.

## What it could break
- **A tree tested with another tree's program**, silently: why T-4672 refused a shared folder. Steps 2.1 to 2.4 prevent it, and the test above cuts them short at every point.
- A build killed halfway leaves half-written saved work to the next tree. The clear-and-retry in `run_cargo_captured` covers that, as today.
- A long figure run keeps a folder for up to 50 min. More than six Rust commands ran at once 2% of the time. The number is one constant.
- Between a full run's check and its tests another tree may take the folder. That costs a switch, never a wrong result.
- Disk: 5-6 GB a tree today plus 15 GB for the seed; after, about 8-10 GB a folder, so 50-60 GB whatever the number of trees. An estimate.

## Prove it
- The probe test, then unit tests with cargo faked: two trees never share a folder; a killed holder frees it; the same tree again doesn't switch; a junction to a removed tree is replaced; `compile_check` has given its folder back before `claim()`.
- On the real crate, a count: after the second tree's first test build in a folder, the `.o` files in its new session folder with more than one hard link, against all of them. Today 0; must be over 80% (a one-task edit kept 704 of 728). The same after its first `wasm`. If only WASM fails, it still lands: that costs about 24 of the 275 minutes; say so in the report.
- The orchestrator runs before landing, from the maps root, since workers may not run `tools/ops/`: `venv\Scripts\python.exe .tw-trees\<tree>\trainworld\tools\ops\test_disk.py`
- Two days later `collect.py` and `an7.py` in `artifacts/trainworld/scratch/t7775/` again (a few minutes, one core): cold and warm medians within a minute of each other.

## Switching over
Trees made before it keep their own copy of `agent_cargo.py` and go on as now; without a seed they compile three small dependencies more. After the landing the orchestrator deletes `.tw-trees/_seed` (15 GB), and `sim/target/agent` and `sim/target/wasm32-unknown-unknown` in trees that have rebased.

## What is deleted, about 500 lines
- `agent_cargo.py`: `seed_paths`, `free_disk_gb`, `read_seed_stamp`, `master_sim_info`, `_register_reader`, `_unregister_reader`, `_live_readers`, `_cleanup_old_dirs`, `SEED_*`, `seed_file_action`, `_link_seed_files`, `seed_parts`, `seed_target`, `warm_seed` and its command. `_acquire_lock` stays for the full run's lock.
- `agent-tree.mjs`: everything from `seedRoot` to `maybeWarmSeed`, and `warm-seed`. `disk.py#_seed_available`. `_seed` in `park.mjs`, `worktrees.py` and `board/build.py`. `warm-seed` in `AGENT_CARGO_REFUSED`. The tests of all of these.
- Parking in `park.mjs` stays for step 4's builds and old trees.

**Left for after t7790 lands** (orchestrator, 12-26: that tree holds both files): `warm-seed` leaves `AGENT_CARGO_REFUSED` in worker_allowlist.py, with its test. Until then the word refuses a command that no longer exists, which harms nothing. Don't edit those two files.

## Production files
- `trainworld/tools/agent_cargo.py#*`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/tools/snap_wasm.py#touch_crate_roots`
- `trainworld/checks/agent-tree.mjs#keepSeed#maybeWarmSeed#seedFresh#removeTree#finishRound#main`
- `trainworld/checks/park.mjs#parkVerdict`
- `trainworld/checks/park.test.mjs`
- `trainworld/tools/twpaths.py#writable`
- `trainworld/tools/test_codex_agent.py`
- `trainworld/tools/ops/disk.py#rust#_seed_available`
- `trainworld/tools/ops/test_disk.py`
- `trainworld/tools/ops/worktrees.py#ALWAYS_SKIP`
- `trainworld/tools/test_worktrees.py`
- `trainworld/board/build.py#build_running`
- `trainworld/docs/ops-checks.md`

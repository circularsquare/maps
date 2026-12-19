# T-7081 plan: 8800 rebuilds take a full WASM already built for the same sim/

Written against master a22b5eb57 (12-18). Tooling only. Nothing here was run except reads of logs and folders.

## The task's premise is half wrong
- **A landing's WASM can't be reused for 8800.** Since T-5762 a landing builds the main tree's WASM light (`npm run wasm:agent`,
  profile `agent`: opt-level 1, no LTO, 16 codegen units). 8800 builds the shipped profile `wasm` (opt 3, fat LTO, one codegen
  unit) through `tools/snap_wasm.py`. Copying the landing's modules would serve a slower, different game, against the Goal's
  "same files served". The publish path also trusts `.tw-snap`'s modules as full (freeze.py `build`, `--if-light`).
- **Reusing 8800's own last build rarely helps.** `app/src/wasm/` is gitignored, so it survives the checkout in `.tw-snap`, and
  `--if-light` would skip the build when the sim inputs match. But nearly every landing touches sim/ (about 40 sim/ commits on
  12-18), and all five 8800 builds that day followed a sim/ change.
- **Where the 12 minutes go** (21:19 build, file times in `.tw-snap/trainworld/app/src/wasm/`; same shape in
  `artifacts/trainworld/scratch/orchestrator/snapbuild-2300.log`): demand is done in about 4 min; track's rustc runs about 8 min
  (one rustc process, one core: fat LTO, one codegen unit), then its wasm-opt about 3.8 min on 2 threads. The two modules build
  side by side, so track is the whole wait.
- **CARGO_BUILD_JOBS doesn't matter.** Dependencies are cached in `.tw-snap-target`; the crate itself is one rustc whatever the
  jobs count. snapbuild.cmd's `set CARGO_BUILD_JOBS=2` is dead anyway: snap_wasm sets each module's env from its claim
  (`_mod_env`). Only `BINARYEN_CORES` (wasm-opt threads) follows the claim usefully: the 3.8 min.

So the build has to happen; what can change is when. "About 3 minutes" needs the full build done before the 8800 rebuild asks.

## Simplest model and invariant
- **Invariant: a full WASM build is made at most once per build key, kept in one store, and any folder whose sim inputs have
  that key takes it from the store instead of building.** The key is the hash of every byte the build reads (sim/ sources,
  the three included JSON files) plus the toolchain versions (`rustc -vV`, `wasm-pack -V`) and the two wasm-pack command lines.
  A wrong key can only miss, never hand over a module built from other sources.
- **The store is filled ahead of time.** A sim/ landing starts one background runner that builds master's sim/ full into the
  store on spare cores. When 8800 is rebuilt later, its WASM step is a copy (seconds), then tsc, Vite and the swap (about 2.5
  min, the other part of today's 14.5).
- **Why nothing simpler works:** a light build is a different module; 8800's own last build almost never has the same sim/;
  a landing that builds full undoes T-5762 and adds about 10 min to every sim landing's rebuild, which agents' typechecks and
  world-run gates wait on. More cores shorten only wasm-opt (at most about 3 of the 12 min).
- **On the edge:** the runner spends about 12 min of 2-4 cores per sim/ landing (about 40 on a busy day), most of them never
  served. It runs only on cores the ledger has free at once (`--timeout 0`), pinned low priority as snap_wasm is today, and
  one runner at a time picks up the newest master, so a burst of landings costs one build at a time. When it can't start,
  8800 builds itself as today. This is the orchestrator's call (tooling, her "use idle compute"), not Anita's.
- Track rules: none touched; adds 0 rows, removes 0.

## Places that change
- **tools/snap_wasm.py**
  - `INPUTS`: one list of the files and folders the build reads, used by `source_hash` and by the runner's export (today
    source_hash's list is hand-kept, and T-6708's note asks agents to keep it in sync).
  - `source_hash`: hashes `INPUTS` with carriage returns left out (as sim/build.rs does), so an export and a checkout agree.
  - `build_key` (new): source_hash plus toolchain versions and the TRACK and DEMAND command lines.
  - Store root from `twpaths.maps()`, never from `__file__` (`TREE` is the worktree's when edit_bench, perf_bench or freeze.py
    run a tree's copy), so every tree shares the main checkout's store and a test's `TW_TEST_ROOT` reaches it.
  - Store (new, `.tw-snap-target/wasm-store/<key>/`, under a folder git already ignores): `take` copies a stored build into an
    app folder and stamps `full.json`, verified by `built_full`; `put` copies a fresh build in (written to `<key>.part`, then
    renamed; an existing key is left alone), keeping the newest 8 keys.
  - A per-key build lock (`<key>.lock`, pid, `shared_lock.lock_file_live` as snap8800's `take_lock`; shared_lock is in
    `trainworld/pipeline`, so snap_wasm puts that folder on `sys.path` beside tools/): a caller that finds the
    key being built waits on it with a progress line a minute, then takes the result, or builds itself if it failed.
  - `main`: with `--if-light`, a folder already full for the key returns as today; else the store; else build, then `put`.
    The corridor file (`corridor_file.mjs`) runs after every successful exit, taken or built, since the market rows can change
    without sim/ changing; it runs with `cwd=app_dir`, since today's `os.chdir(app_dir)` comes after the `--if-light` return
    and `../tools/corridor_file.mjs` would not resolve on the already-full or store exits. The track exports check (`check_track_exports`) runs on every path, as it does now.
  - `prebuild` subcommand (new): one runner at a time (a runner lock in the store folder). Loop: export master's `INPUTS`
    with `git archive` into `.tw-snap-target/prebuild/src/`, compute the key, stop if stored, else claim cores itself
    (`claim_cores` with `--timeout 0`; no cores: exit quietly) and build with its own target dirs
    (`.tw-snap-target/prebuild/track`, `/demand`), `put`; then look at master again. No corridor step (no app there).
  - Module docstring: say what `--if-light` now covers and what `prebuild` is.
- **checks/snapbuild.cmd**: pass `--if-light` to snap_wasm.py; drop the dead `CARGO_BUILD_JOBS` line; the run-time comment says
  "about 3 minutes when the full WASM for this sim/ is stored, about 15 when it is built here".
- **tools/ops/snap8800.py**: `CLAIM_WANT` 4 -> 8 (with `CLAIM_MIN` 2 the ledger still grants what is free), so a build that
  misses the store gives track's wasm-opt up to 4 threads (split_jobs halves the claim).
- **tools/ops/snaptrack.py** `main`: pass `--if-light` too, so the track build and 8800 at the same sim/ share one build.
- **checks/agent-tree.mjs** `endLanding`: when `needsWasm` (a sim/ landing, where `oweWasm` writes its marker), start
  `snap_wasm.py prebuild` hidden in the background as `afterLanding` starts the board build, with `TW_CORES` and
  `TW_CLAIM_PID` left out of its env so its claim is its own row in the ledger. A failure only warns. Nothing is started when
  `TW_TEST_ROOT` or `TW_NO_BOARD` is set (checks/landings.test.mjs runs `runLandingRound` -> `endLanding` under a test root)
  or when `trainworld/tools/snap_wasm.py` is not under `maps`.
- **docs/code-map.md** (the snap_wasm line): the store and the prebuild runner.
- **docs/orchestrator/publish.md** "8800 and WASM": one line: a sim/ landing starts the full WASM prebuild, so an 8800 rebuild
  started after it ends skips the WASM build; its log says which.

## Readers (grep, 12-18)
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `--if-light` reuse | pipeline/freeze.py:849, tools/edit_bench.mjs:1168; new: checks/snapbuild.cmd:17, tools/ops/snaptrack.py:92 | snap_wasm.py#main |
| unconditional full build (unchanged) | tools/perf_bench.mjs:216 | snap_wasm.py#main |
| `source_hash` / key | tools/snap_wasm.py:160, :215 | snap_wasm.py#source_hash |
| `full.json` (MARK) | tools/snap_wasm.py:46, :70, :217; tools/test_snap_wasm.py:34-40; copied with the bindings by agent-tree `new`/`refreshWasm` (notes/T-5762.md) | snap_wasm.py#built_full |
| corridor file after a build | tools/snap_wasm.py:220; app/package.json:11 (`wasm:agent:demand`); checks/agent-tree.mjs:1287 | tools/corridor_file.mjs |
| `CLAIM_WANT`, `build_env` | tools/ops/snap8800.py:37, :41, :183; tools/release/riders_check.py:80 (`claim_cores(name="riders")` takes `CLAIM_WANT` as its want, so the riders check asks for 8 too, still `CLAIM_MIN` 2: fine), :87 (build_env, unchanged) | snap8800.py |
| `shared_lock.lock_file_live` | pipeline/shared_lock.py:295; tools/ops/snap8800.py:95; new: snap_wasm.py key lock | shared_lock.py |
| `endLanding` under a test root | checks/landings.test.mjs:32-38 (`TW_TEST_ROOT`, then `runLandingRound`) | agent-tree.mjs |
| `CARGO_BUILD_JOBS` in snapbuild | checks/snapbuild.cmd:7; overridden per module at tools/snap_wasm.py:144 | snap_wasm.py#_mod_env |
| `endLanding(true)` | checks/agent-tree.mjs:1235-1237 (called from runLandingRound) | agent-tree.mjs |

## Deletes
- snapbuild.cmd's `if not defined CARGO_BUILD_JOBS set CARGO_BUILD_JOBS=2` and its wrong "about 2.5 minutes" comment.
- source_hash's own hand-kept file list (folded into `INPUTS`); notes/T-6708.md's last line ("keep the three external JSON
  inputs in sync"), now a test.

## What the player will see
Nothing. No game code, strings or changelog item. Anita gets 8800 sooner after a round: about 3 min instead of 15 when the
prebuild for the snapped sim/ is done (about 80% off the wait, 12 of 14.5 min), the same as today when it isn't.

## Not asked for
- Idea, not in this build: an 8800 profile with more codegen units, or thin LTO, would make every miss faster too, but it
  changes the shipped module's size and speed (T-051 picked one unit for 2-5% smaller). Only with a perf_bench run and her yes.

## Edit time
No game edit path is touched. No whole-world scan, no cache skipped, nothing per edit or preview.

## Derived state
The store is a cache keyed by content; nothing to keep in sync. The one way it could lie is a build input missing from
`INPUTS`, which the include-scan test below catches.

## Production files
- trainworld/tools/snap_wasm.py#INPUTS#source_hash#build_key#take#put#prebuild#main
- trainworld/tools/test_snap_wasm.py#SnapTest
- trainworld/checks/snapbuild.cmd#*
- trainworld/tools/ops/snap8800.py#CLAIM_WANT
- trainworld/tools/ops/snaptrack.py#main
- trainworld/checks/agent-tree.mjs#endLanding
- trainworld/docs/code-map.md
- trainworld/docs/orchestrator/publish.md
- trainworld/notes/T-6708.md

## Done command and tests
- `venv\Scripts\python.exe -m unittest trainworld/tools/test_snap_wasm.py` and
  `node trainworld/checks/gates.mjs --change tooling`, and `node trainworld/checks/landings.test.mjs` (it must still start
  nothing). Fixture: test_snap_wasm.py `test_guard`'s temp tree, with `testroot.make(self)` for the store tests, since the
  store root comes from `twpaths.maps()`.
- Tests must show: (1) a build `put` under a key is taken into a second app folder with the same inputs (CRLF in one copy,
  LF in the other) and `built_full` holds there; one changed input byte misses. (2) Every `include!`, `include_str!` and
  `include_bytes!` path in the real sim/src outside test files (`*tests.rs`, `tests/`) that leaves sim/ is in `INPUTS`; the
  failure names the path and says to add it to `INPUTS`.
- Workers can't run snap_wasm.py (worker_allowlist), so the real check is the orchestrator's, after landing: the next sim/
  landing shows a `snap-wasm-prebuild` row in `python cores.py list` while it builds; the 8800 rebuild after it says the WASM
  came from the store, and its minutes compare with master's 14.5 (the 12-18 21:19 rebuild). Stop rule: those two figures
  from the same day's logs, nothing invented.

## Estimate and builder
About 50 min of one agent: similar finished tooling tasks were T-6708 (snap_wasm guard, 55 lines, 11 min) and T-4881
(agent-tree WASM rebuild hand-off, 32 min); this one is about 150 lines over snap_wasm, two scripts and one agent-tree hook.
Builder: Sonnet through builder.py, or Astra (tooling, not track work, so not Neon). If it must split: landing 1 the store,
key and `--if-light` callers; landing 2 the prebuild runner and its hook (landing 1 alone rarely speeds up 8800).

VERDICT: simplest (the task's own model, copying the landing's WASM, is simpler but serves a different module)

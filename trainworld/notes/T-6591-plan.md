# T-6591 plan: every long run writes its progress to its log

Written against master 14b5526e8. Paths are under `trainworld/`. Tooling only, no game code. Nothing here was run.

## Plan check findings (Neon, notes/T-6591-check.md: PASS WITH FIXES)
1. Two more agent_cargo tests reach real cargo/npm: folded. `_run_main` (test_agent_cargo.py:134) and the
   `main(["wasm"])` recovery test (:595) patch `subprocess.run` only; both now also patch `agent_cargo.progress.run_child`.
2. agent-tree.mjs `run()` leaves the WASM rebuilds blind in LOG (:824 `rebuildTreeWasm`, :1160 `rebuildWasm`): folded,
   narrower than proposed. Only those two calls take a `live` option. Sending every `run()` to the fd would mix stderr
   into the stdout that `moveChangelog` parses (:1340-1341) and into the git callers' error text; the git calls are short.
3. smoke.mjs runs `pack_gate.py --browser-only` (multi-minute) through a buffered `spawnSync` (:345-347): folded,
   it becomes `runChild`.

## Simplest model and invariant
- **Invariant:** a run that can last over a minute has a line in its log at least every 60 s saying what it is on,
  n of total where known, and time so far. A child's progress reaches the parent's log while the child runs.
- **One marker, two small helpers.** A progress line starts with `progress ` (no line in checks/, tools/ or pipeline/
  starts that way today). One helper per language prints those lines on a 60 s timer and runs a child so its
  progress passes through:
  - Node: new `checks/lib/progress.mjs`. `progress(what, {total, every})` gives `step(label)`, `note(label)` and
    `done()`; a timer (unref'd) repeats the last label with time so far. `runChild(name, cmd, args, opts)`: async,
    `windowsHide`, child stdout/stderr piped; marker lines are printed at once with the child's name added, the rest
    kept for the caller's tail; while the child prints nothing for 60 s, a marker line says it is still running and its
    last progress line. Prints through `console.log` (mcp/server.mjs:91 sends that to stderr; stdout there is JSON-RPC).
  - Python: new `tools/progress.py`. `Progress(what, total, every)` with a daemon timer thread, `flush=True` always;
    `run_child(cmd, *, log=None, echo=False, parse=None, every=60, **popen)` streams the child line by line: every
    line to `log` as it arrives, every line to stdout when `echo`, marker lines always; `parse(line)` may set the
    label (cargo's counts below). Returns a `subprocess.CompletedProcess` with the whole output, so callers keep
    their tail and summary code.
- **Sync callers need no helper:** a `spawnSync` that must stay sync passes the run's log file descriptor as the
  child's stdout and stderr, so its lines land in the log as written; the failure message reads them back.
- **Why nothing simpler:** inheriting stdio everywhere would also work, but smoke's children print bundled-code
  `data:` lines on failure and `agent_cargo.py test` deliberately keeps cargo's output out of agents' context
  (T-5210). Only marker lines pass, so the logs stay short. A gates.mjs lint for dropped child output is not added:
  the mistake happened once, in a scratch script no gate reads. The written rule is already in CLAUDE.md "Waiting".

## Survey: which runs already show progress
| Run | Today | Change |
|---|---|---|
| `agent_cargo.py test` (default, and the landing's `--full`) | blind: `run_cargo_captured` buffers all of cargo; agent-test.log is written only at the end | `run_child`, log written live, counts as progress |
| `agent_cargo.py wasm` | blind: same buffer, printed at the end | `run_child`, crate count as progress |
| `agent_cargo.py figures` | already: inherits stdio; demand_mem prints a line per stage and period (Rust stdout flushes by line) | none |
| `agent-tree.mjs` land/finish quick checks (`runSteps`) | blind: `spawnSync` buffered, appended to LOG after each step (minutes for rust tests) | child writes to LOG's fd directly |
| `agent-tree.mjs` WASM rebuilds (`rebuildTreeWasm`, `rebuildWasm`, through `run()`) | blind in LOG for minutes: buffered, appended at the end | the same fd path, `run(..., {live: true})` |
| smoke.mjs (release smoke) Node checks and the `pack_gate.py` browser check | blind per check: `runNode` pipes and keeps output; pack_gate through buffered `spawnSync` | `runChild` |
| smoke.mjs browser part, every play-lib check, edit_bench quiet pass, load-invariants, the probe's `wait.final()` | blind during `demandFinal` (up to 5 min, edit_bench 15 min) | ticker inside `demandFinal` |
| perf_bench `runOnce` (release bench, 40 min) | blind up to 20 min a run: the 30 s ticker prints only with PERF_VERBOSE | ticker prints a marker line each 60 s |
| perf_bench build, `riders_check.py` | already: stdio inherit | none |
| edit_bench | mostly: one line per edit through `note`; pass header lacks "k of n" | header says pass k of n |
| world_run.py run/join, rebuildq.py | already: `flush=True` per city and step, steps log to their own files, rebuildq ticks | none |
| scratch one-offs (hotfix0503/check.mjs) | blind: `spawnSync` with stdout ignored | not edited (T-6551 is done); the next one imports `checks/lib/progress.mjs` per the CLAUDE.md rule |

## Changes
- **checks/lib/progress.mjs** (new): `progress`, `runChild`, `MARK` as above.
- **tools/progress.py** (new): `Progress`, `run_child`, `MARK`, and `line_buffered()` (reconfigures stdout to line
  buffering, so a run's own prints keep their order beside the flushed marker lines when stdout is a file).
- **checks/wait.mjs:** marker lines never match the wanted pattern or `--fail` (a label must never end a wait), and
  the timeout and `--pid` messages add the last marker line and how many seconds ago the file last grew.
- **checks/lib.mjs `demandFinal`:** keeps its signature and promise. While it waits, a `progress('waiting for trips')`
  ticker reads round, view version and newest solve from the page each 60 s (errors ignored), stopped in `finally`.
  Prints nothing on waits under a minute.
- **checks/smoke.mjs `runNode`:** becomes `runChild(file, ...)`; `tail(out)` is unchanged on the kept output. The
  `pack_gate.py` browser check in the main block becomes `await runChild('gate browser check', ...)` with the same
  env and cwd; its report line and tail are unchanged.
- **checks/agent-tree.mjs:** one local function `runToLog(cmd, args, opts)`: with LOG set, take the log's size,
  open it for append, pass the fd as the child's stdout and stderr (sync), and on failure throw with the part read
  back from that offset. Used by:
  - `runSteps` (the rust-tests filter at its failure message drops marker lines);
  - `run()` when called with `live: true`, which returns ''. Only `rebuildTreeWasm` and `rebuildWasm`'s npm build
    pass it; every other `run()` caller keeps today's buffered stdout. Without LOG, all as today.
- **tools/agent_cargo.py:**
  - `main` calls `progress.line_buffered()` first.
  - `run_cargo_captured` runs `once()` through `progress.run_child`, with a `log` and `parse` passed in; the retry
    on a corrupt incremental cache is unchanged.
  - `test`: open `target/agent-test.log` once before the suites and pass it, so it grows live; the write of
    `combined` at the end goes. `parse` counts `Compiling` lines ("compiling, 23 crates"), then after
    `running N tests` the `test ... ok|FAILED|ignored` lines ("tests 812 of 1934, 3 failed"). Labels carry counts
    only, never test names.
  - The `--verbose` branch's own Popen loop goes: it is `run_cargo_captured` with `echo=True`.
  - `wasm`: the same, crate count as label.
- **tools/test_agent_cargo.py:** the places that patch `subprocess.run` for `run_cargo_captured` (:452-461,
  :503-512, :532-538) patch `agent_cargo.progress.run_child` instead. `_run_main` (:134-142) and the wasm recovery
  test through `main(["wasm"])` (:576-598) patch `run_child` too and keep `subprocess.run` patched (the cores
  release at agent_cargo.py:1609); `_run_main` reads the `cargo test` commands from the `run_child` mock. Expected
  results unchanged.
- **tools/perf_bench.mjs `runOnce`:** the 30 s ticker also prints a marker line every second tick: save, run k of
  n, round, final, loads got/n, time so far. PERF_VERBOSE keeps its full JSON and screenshot. `measure` passes k of
  n in.
- **tools/edit_bench.mjs `main`:** the pass header says "pass k of n".
- **CLAUDE.md "Waiting":** "(T-6591 gives a shared helper)" names it: `checks/lib/progress.mjs` for Node,
  `tools/progress.py` for Python. **docs/code-map.md:** add both to the checks/lib and tools lists.

## Readers, from a search
- **`run_cargo_captured`:** agent_cargo.py:1549 (test), :1585 (wasm); test_agent_cargo.py:152, :461, :512, :538.
  Owner: agent_cargo.py.
- **agent_cargo's stdout:** agent-tree.mjs:676 (`runSteps`, the landing's rust tests), :682 (failure filter
  `\berror\b|panicked|^ {4}\S+::\S+$`; marker labels hold no such words); Astra and Claude workers read it as tool
  output (one marker line a minute). **agent-test.log:** written at agent_cargo.py:1555-1558; read by people and
  audits only (notes/T-5414-test-audit.md). `summarize_test_output` reads the returned text, not the file.
- **`demandFinal`:** owner checks/lib.mjs:174. Through `g.waitDemand` (checks/lib/play.mjs:219): checks/play.mjs:407,
  tools/edit_bench.mjs:1131, mcp/session.mjs:390 (console.log goes to stderr, mcp/server.mjs:91), and about 40
  checks/t*.mjs; directly: smoke.mjs, load-invariants.mjs, memory-breakdown.mjs, settings-matrix.mjs. Return value
  and timeouts unchanged, so none needs an edit.
- **wait.mjs:** every waiter in docs and briefs; only marker lines (none exist today) behave differently.
- **perf_bench ticker:** perf_bench.mjs:509, `rec.last` read in the run's failure record only.
- **smoke `runNode`:** smoke.mjs:330, its only caller. **pack_gate browser check:** smoke.mjs:345-347.
- **agent-tree.mjs `run()`:** :86 `gitLoud`, :473, :515, :1825 (git), :824 (`rebuildTreeWasm`, live), :1155
  (corridor_file, seconds), :1160 (`rebuildWasm` npm, live), :1340 (`moveChangelog`, parses stdout), :1581, :1592,
  :1598 (tasks and reports, seconds). Owner: agent-tree.mjs.

## Deletes
- agent_cargo.py: the `--verbose` branch's hand Popen loop in `main` (folded into `run_cargo_captured`, echo).
- agent_cargo.py: the end-of-run write of `combined` to agent-test.log (the log is written live).
- smoke.mjs: `runNode`'s own spawn and buffering (now `runChild`).

## What the player will see
Nothing. The game is untouched; no player text and no changelog item.

## Not asked for
- Ideas, none in this build: should `wait.mjs` get `--quiet <s>`, failing when a log has not grown for that long, so
  an agent waiting on a hung run learns it in minutes instead of at its own timeout?
- Should gates.mjs flag a new `spawnSync`/`spawn` of node or python in checks/ or tools/ whose output is ignored or
  buffered, if a blind run happens again inside trainworld/?

## Edit time and derived state
- Edit time: not touched (no game code). Each ticker costs one `page.evaluate` a minute.
- Derived state: none.

## Production files
- checks/lib/progress.mjs#* (new)
- tools/progress.py#* (new)
- checks/progress.test.mjs#* (new)
- tools/test_progress.py#* (new)
- checks/wait.mjs#*
- checks/lib.mjs#demandFinal
- checks/smoke.mjs#runNode (and the pack_gate call in the main block)
- checks/agent-tree.mjs#run#runToLog#runSteps#rebuildTreeWasm#rebuildWasm
- tools/agent_cargo.py#run_cargo_captured#main
- tools/test_agent_cargo.py#_run#_run_main#test_wasm_rust_lld_recovers_and_clears_only_wasm_incremental#test_wasm_non_incremental_error_does_not_retry (and the `main(["wasm"])` recovery test at :595)
- tools/perf_bench.mjs#runOnce#measure
- tools/edit_bench.mjs#main
- CLAUDE.md (Waiting), docs/code-map.md
- Read only: mcp/server.mjs, checks/lib/play.mjs, tools/release/riders_check.py, pipeline/world_run.py.

## Tests and done command
- **checks/progress.test.mjs** (`node trainworld/checks/progress.test.mjs`): a child that prints a marker line, then
  waits 2 s, then exits: the parent sees the line before the child exits; a silent child with `every` 0.5 s gives a
  still-running line; non-marker lines are in the returned output and not printed.
- **tools/test_progress.py:** the same two claims for `run_child`, plus: the `log` file holds the first line while
  the child still runs; the cargo `parse` turns `running 3 tests` and two `test x ... ok` lines into "tests 2 of 3".
- Done when all pass:
  - `node trainworld/checks/progress.test.mjs`
  - `venv/Scripts/python.exe -m unittest trainworld/tools/test_progress.py trainworld/tools/test_agent_cargo.py`
  - `node --check` on every changed .mjs
  - in its fresh tree, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test polylines > <scratch>/t.log 2>&1`
    in the background, waited on with wait.mjs: t.log shows marker lines at most 60 s apart through compile and
    tests, and agent-test.log grows before the run ends. Quote three of the lines in the report.
  - `node trainworld/checks/gates.mjs --change tooling`
- Not in the tree (CLAUDE.md budget): smoke, perf_bench, edit_bench. The orchestrator reads their logs at the next
  post-landing smoke and the release bench; a missing marker line there is a follow-up, not a revert.

## Estimate and builder
- About 320 lines with the tests. Recent Astra tooling landings: T-6262 (+57/-30) 7.6 min, T-6520 (+74/-33)
  7.1 min, T-6572 22.1 min; plus one cargo compile in a fresh tree. **About 45-60 min of one worker: one landing.**
- If the orchestrator wants it smaller, split by landing: first the two helpers, wait.mjs, agent_cargo.py and
  agent-tree.mjs `runSteps` (the landing's rust tests and agents' test runs, used most); then demandFinal, smoke,
  perf_bench and edit_bench (the release runs).
- **Builder: Astra** (codex_agent.py). No track work.
- Overlap: agent-tree.mjs is at 1881 of 2000 lines (this adds about 12); check open trees on agent_cargo.py and
  agent-tree.mjs at launch.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing for players; long runs' logs gain a `progress ` line at least each minute
gaps: smoke, perf_bench and edit_bench are proven only at their next real run (not allowed in a worker tree)

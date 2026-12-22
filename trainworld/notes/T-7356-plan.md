# T-7356 plan: count an edit's work in two builds and compare

**Call made mid-build, 12-21 12:00 (orchestrator, answering t7356's question 1):** 1) Move the test to checks/wasm-count.test.mjs and run it there. 2) I am running edit-work.mjs master from your tree now; its output goes to C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7356/master-run.log. t7348 is landed and its tree gone, so skip that one. 3) Yes, do the deliberate change now, since it is the proof that matters: add the temporary clone in Service::before_edit, build with agent_cargo.py wasm, and ask with question.py as soon as it is built, so I can run edit-work.mjs t7356. Do not edit sim/ while that runs. Then take the clone out and rebuild before you report. Question: "All code for T-7356 is written, Step 0 passed with 0 diffs across 3 runs including heap shift (22s per build), edit-size.mjs worker() matches all 1053 reach-known.json rows, ruff and test_agent_cargo.py and gates.mjs --change tooling all pass. Remaining plan Tests and Done items need commands outside this worker allowlist: (1) node --test trainworld/checks/lib/wasm-count.test.mjs was refused because allowlist only permits checks/<name>.test.mjs one level deep (like chain.test.mjs and progress.test.mjs); should I keep it at checks/lib/wasm-count.test.mjs for you to run or move it to checks/wasm"

**Call made mid-build, 12-21 12:07 (orchestrator, answering t7356's question 2):** Done, and it works: C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7356/clone-run.log. It names Service::before_edit as copying 35 KB more, in 46 of 67 steps. Leave the old checks/lib/wasm-count.test.mjs where it is and name it in your report; another worker deletes it before landing. One wording fix: the verdict line begins with less in 0 and more in 0 steps although bytes changed in 46. Make its first words say what changed, so nobody reads only that half. Then take the clone out, rebuild, run your closing steps and report. Question: "Built t7356 track WASM with the temporary per-line node_s clone in Service::before_edit (sim/src/track/service/eras.rs). Please run node trainworld/checks/edit-work.mjs t7356 from t7356 and tell me the log path. Also: wasm-count.test.mjs passed 7/7 at checks/wasm-count.test.mjs, and master-run.log passed in 24s with VERDICT: same work in all 67 steps. Please also remove the old untracked trainworld/checks/lib/wasm-count.test.mjs in t7356 (no rm in worker allowlist) or let me know if I should ignore it."

Written 12-21 by a read-only planner against master e99972aa1. No build, count or timing was run; figures marked "est." are estimates.
Revised the same day after Neon's check (notes/T-7356-check.md): its five gaps and the time limit, all right, are fixed below.

**Differs from the task as filed.** The task suggests adding a one-size, two-build run to `checks/edit-size.mjs`, whose simulation half is a
special Rust coverage build. This plan counts the WASM both sides already have instead, so no build is made for counting. It is a new command
beside edit-size.mjs, sharing its edits. No goal gets less true, no refusal a player meets, 0 track rule rows added, removed or rewritten.

## The command
`node trainworld/checks/edit-work.mjs <tree>` from the maps root or the tree, for example `edit-work.mjs t7316`. It compares master with that tree.
`edit-work.mjs master` compares master with itself and must print "same" (the test that counts repeat).

## Simplest model and invariant
**The same edits on the same New York save, run through each build's own WASM with counters written into it, give one pair of numbers per
simulation function and edit step: instructions run, and bytes copied. The same WASM always gives the same numbers.**
- **Counters go into the finished `.wasm` file, in memory, as the run loads it.** A small rewriter adds, at the start of each straight stretch of
  code, "add this many instructions to the current function's counter". The files on disk are not touched. Nothing in `sim/` changes.
- **Bytes:** before each `memory.copy` and `memory.fill` it adds the length to a second counter. That answers the copying question below.
- **Library work is charged to the game function that asked for it.** Of 25,201 functions, 4,929 are ours; the rest are Rust's lists, sorts and
  hash maps. Each of our functions sets one "current function" value on entry and puts the caller's back on every way out. Library code never sets it, so a list cloned inside
  `Service::before_edit` counts as `before_edit`, also after the clone has called our own `clone` or `eq` for an item. Closures and type variants fold into their function's name.
- **Why nothing simpler works:**
  - *The coverage build of edit-size.mjs at one size, in two trees:* two extra Rust builds, with master's needing a tree of its own; the test
    code has already stopped compiling on master once unnoticed; it sees copies only as one total per edit, and that total changes between runs.
  - *Counting only calls:* a function called once that copies 26 lists looks free. *Counters placed by hand* see only what someone thought to name.

## Can it see a copy inside a function called once?
Yes. A whole list cloned in one go (T-7316's and T-7343's timetable lists) shows as bytes under the function that cloned it. A list copied item by
item, or a filter over every line (T-7313), shows as instructions. A table of lists, one small copy per line, shows as both. An item copied by our own `clone` shows under that `clone`.

**What it can't see:** memory reserved and never written; the cost of cache misses; copies that happen when the allocator moves a growing list
(allocator work goes to the unreported slot, next section). TypeScript in the page and workers is not in this landing. T-7343 is meant to change nothing, so
its expected answer is "same". T-7316 and T-7313 should show less, mostly in `running-stop`, `construct`, `delete-line` and the new `busy-stop` step.

## Counts that repeat exactly
| What could vary | What is done |
|---|---|
| Hash map seeds. Rust's WASM takes them from two memory addresses, so they differ between two builds | the rewriter replaces the body of `hashmap_random_keys` (its own function, two numbers written to one address) with two fixed numbers |
| The clock | `performance.now` returns a fixed value in the counting process; the game clock is already set by `set_now` |
| The allocator, whose own searching depends on what was freed before | functions of `dlmalloc`, `heap::` and `__rust_alloc*` / `__rust_realloc` / `__rust_dealloc` set the current function to 0, a slot that is never reported, and put it back on the way out. So the helpers they call, and the bytes a resize moves or clears, stay out of the caller's count too |
| Threads | none: one Node process runs one build's module on one thread, and settling runs to the end inside the step |
| A busy machine | changes how long the run takes, not the counts |

If two runs of one WASM ever differ, that is a bug in the tool. There is no "unstable" list and no tolerance. Demand workers do have threads and
solve in varying rounds (T-7306 saw 2 or 3 solves on one build): that is why they are a separate landing with one fixed solve.

**What repeats but isn't the change:** the compiler may inline a function differently after an unrelated edit, which moves a few instructions
between functions. So the verdict is per edit step, in whole percents of that step's work; a step that rounds to 0% is "same". The list of
functions shows raw changes, so a small one is still visible.

## The two builds, and who may run it
- **Tree:** its `app/src/wasm/track/`, built by `agent_cargo.py wasm` (allowed for workers; the last five logged rebuilds took 215-320 s). An edit-speed
  worker needs it anyway for its one game run. The stamp `.sim-tree` must equal the tree's `sim/` as it is now, or the tool stops and names that command.
- **Master:** the main tree's `app/src/wasm/track/`, which each landing rebuilds. `data/work/wasm-rebuild/built.json` says which `sim/` it is from.
- **Same starting point:** that `sim/` must be the one the tree branched from. If master has moved on, the tool stops and prints
  `agent-tree.mjs rebase <tree>` and `agent_cargo.py wasm`. Otherwise other people's landings would count as this change. The landing needs both steps anyway.
- **Function names:** only the light build keeps them; the shipped build strips them, and is optimised differently. The tool stops on either side without names. For the tree it
  names `agent_cargo.py wasm`; for master `node trainworld/checks/agent-tree.mjs wasm`, the orchestrator's. A main-tree rebuild in progress is also a stop.
- **Permission:** nothing to change in `tools/worker_allowlist.py`. `checks_scripts()` lists every `checks/*.mjs` but two, and both runners use it.
  A worker launched before this lands keeps its old list: the orchestrator runs it for that one. It reads the main tree and writes only its result file.
- **Cores:** claimed through `corePlan` in `checks/cores.mjs` (asks for 3, takes 2). An agent whose sandbox can't claim asks the orchestrator.

## What a run does
1. Check both builds as above. If a tree's `.wasm` equals master's, print "same build" and stop. `edit-work.mjs master` never stops here: it runs both children.
2. Start one child per build, side by side. Each rewrites its WASM, loads `T-007-real-nyc.save` (before any counting) and runs edit-size.mjs's 63 worker steps: open track, extend,
   branch, station, crossing, crossover, flyover, merge, busway, drag, delete, planned and running lines, each with hover, undo and redo.
   Each step includes the train work owed after the answer and the reads the clock worker makes for its patch, through that build's own TypeScript.
3. One step is added, **`busy-stop`**: take a middle stop off the busiest running New York line that has at least 3, with hover, undo and redo. The existing line steps use a new
   line on its own track, which hides work that grows with shared track. It is edit-work's own step, so edit-size's stored list doesn't change.
4. Compare, print, and write everything to `artifacts/trainworld/edit-work/<tree>-<time>.json`.

**Time:** est. 40 s on two cores, 60-70 s on a busy machine. Basis: the coverage run did 14 city-sizes' worth of these steps in 117-127 s, so
about 9 s each, doubled for WASM with counters, plus loading 17 MB of WASM and bundling the worker code. Don't cut steps to make it faster.

## How the output reads (at most 30 lines)
```
Edit work on NYC: master c1150e2 -> t7316 88529559   (67 steps, 41 s)
Steps that changed          instructions            bytes copied
  running-stop              18.2M -> 11.3M  -38%     4.1 MB -> 0.6 MB  -85%
  ... (8 at most, largest first, then "and 14 more")
Functions doing less (share of the step where it changed most; 6 at most)
  world::RunSnap::capture   -21% of running-stop    -3.4 MB
Functions doing more (6 at most; "new" or "gone" where only one build has it)
All of it: C:\...\artifacts\trainworld\edit-work\t7316-....json
VERDICT: less work in 22 of 67 steps (most: running-stop -38%), more in 0. Bytes copied: less in 9, more in 0.
```
- The figures above are made up, to show the layout. The verdict states facts; it is not a pass or fail, and nothing lands or stops on it (her 12-20: by hand, no gate).
- Exit 0 when the count finished, 1 when it could not be made. "Same" prints as "VERDICT: same work in all 67 steps."

## Places that change
- **checks/lib/wasm-count.mjs (new):** `countedWasm(bytes)` returns the rewritten module and the list of counter names. It reads the sections, names, types and
  every instruction's length (with the SIMD ones, which the build uses). An instruction it doesn't know is an error that names the function, never a skip.
  Counters live in a second WASM memory, so the game's own memory and addresses stay as they were. A function that sets the current function keeps the caller's in a new local; its body
  goes inside one block, so existing jumps to its end still land right, and the caller's value is put back after that block and before each `return`.
- **checks/lib/edit-steps.mjs (new, moved out of edit-size.mjs):** `bundleWorker` (given which app folder) and `runCity` (given the API, the save, the
  bundle and a `measure` callback). One copy of the edits for both tools.
- **checks/edit-size.mjs:** `worker` calls them. Its V8 counting, `makeLocator` and comparison stay, and its results must not change.
- **checks/edit-work.mjs (new):** the command, the child mode, the comparison and the print.
- **checks/agent-tree.mjs:** `export` on `readStamp` and `wasmMarkers`, no other change.
- **tools/agent_cargo.py:** `main` gets a `sim-tree` command that prints `sim_tree()`, so the hash rule keeps one owner. It is answered right after the worker refusal, before the core ledger is touched.
- **Docs:** the "Edit speed" and "Trip figures, sim" rows of trainworld/CLAUDE.md name the command (the "until it lands" words go); one line in
  docs/code-map.md; checks/INDEX.md is generated by `tools/checks_index.py`.

## Readers, from a search (search again at the start)
| What | Readers (file:line) | Owner after |
|---|---|---|
| `bundleWorker` | edit-size.mjs:102, called :149 | lib/edit-steps.mjs |
| `runCity` | edit-size.mjs:181, called :492 (twice), :513 | lib/edit-steps.mjs |
| `takeCounts` | edit-size.mjs:166, called :308, :312 | edit-size.mjs, passed in through `measure` |
| `makeLocator`, `copiedCityHash` | edit-size.mjs:55, :131; :40, :156 | edit-size.mjs |
| `readStamp` | agent-tree.mjs:841, :1319 (body), :1361 | agent-tree.mjs |
| `wasmMarkers` | agent-tree.mjs:840, :875, :1302 (body), :1317, :1341, :1352, :1846 | agent-tree.mjs |
| `sim_tree` | agent_cargo.py:517 (body), :589, :680, :1715, :1810 | agent_cargo.py |
| `.sim-tree` | agent_cargo.py:1824 (writes); agent-tree.mjs:835 (`WASM_STAMP`, writes and reads) | unchanged |
| `checks_scripts` | worker_allowlist.py:289 (body), :299, :497 | unchanged |

## Deletes
- **This landing:** nothing: the steps move, so there is one copy. `perf_bench` and `edit_bench` stay for the timed check before a release (her 12-21).
- **Follow-up landing A, "The save-size guard counts the built WASM" (est. 60 min, after this):** edit-size.mjs runs the same counter at one, two and four
  New Yorks. It deletes the whole second build system: `mod count` in `wasm/tests/save_size_tests.rs` (about 310 of 406 lines), `save_size` and the `save-size`
  command in agent_cargo.py, the `tw_save_size` line in sim/Cargo.toml, the `TW_SIZE_*` variables and the unstable lists. `copied_nyc_loads_at_x1_x2_x4` stays: it makes the copies.
  `checks/reach-known.json` is written again; the sites T-6567 looks for in it must still be there. It loses line numbers inside a function.

## Second landings
Simulation only here. The demand worker is a **separate landing B** (est. 75 min, after this): its WASM goes through the same rewriter and has names
too, but it needs a driver that does one fixed New York solve in Node, which doesn't exist. The clock worker's TypeScript belongs there as well: it already runs inside these
steps and edit-size.mjs can count it, but in a different unit (times a block ran), so it needs its own lines in the output.

## Step 0 (20 min; stop and report if one fails)
On master's bindings as they are today, cheapest first, before writing the comparison:
1. With the steps moved to their own file, the untouched module loads `T-007-real-nyc.save` and takes all 67 steps, `busy-stop` included. The rewritten module compiles.
2. The rewritten module gives the same answers (0, or the same issues text) as the untouched one.
3. Two runs agree on every counter. A third run that reserves some memory before the first call, so that addresses shift, agrees too.
4. Time is a warning, not a stop: if one build takes over 2 minutes, report where it goes.

## Tests and Done
- **checks/lib/wasm-count.test.mjs**, on small hand-made modules: a loop of 1,000 turns counts 1,000 times its body; one copy of 4,096 bytes shows 4,096 under the
  caller; library work called from two functions is split between them, and stays with the caller after the library calls one of ours; allocator work
  and its helpers' bytes show under nobody; an early return and a jump to the end both put the caller back; an unknown instruction is an error.
- **edit-work.mjs master** prints "same work in all steps".
- **One real pair:** master against `t7348`, a tree with its own light build from the same starting point. If its folder is gone or has moved on, take another
  tree that passes the checks. Put the output in the report, with the steps that changed and whether the functions named fit that tree's diff.
- **One deliberate change** in the worker's own tree, taken out after: a clone of one per-line list in `Service::before_edit`. It must show as bytes under `before_edit`. Costs two WASM builds.
- **edit-size.mjs's worker half is unchanged:** `worker()` before and after the move returns the same rows (the copied saves are cached). Don't run `--write`.
- `python trainworld/tools/checks_index.py`; `node trainworld/checks/gates.mjs --change tooling`. No benchmarks, no Rust tests (sim/ doesn't change).

## What the player will see
Nothing, no changelog item. **Not asked for:** nothing. **Edit time:** no game code changes, nothing is added per edit or preview.
**Derived state:** none. Each run counts both builds afresh; nothing reads the result files.

## Production files
- trainworld/checks/edit-work.mjs#* (new), trainworld/checks/lib/wasm-count.mjs#* (new), trainworld/checks/lib/edit-steps.mjs#* (new)
- trainworld/checks/lib/wasm-count.test.mjs (new), trainworld/checks/edit-size.mjs#worker#bundleWorker#runCity
- trainworld/checks/agent-tree.mjs#readStamp#wasmMarkers, trainworld/tools/agent_cargo.py#main
- trainworld/CLAUDE.md (two table rows), trainworld/docs/code-map.md (one line), trainworld/checks/INDEX.md (generated)

## What was checked
Read from the files on 12-21: master's, t7348's and t7363's track WASM have function names (7.8 MB of them), t7316's of 09:35 has none (a full build), so it rebuilds first;
`hashmap_random_keys` is its own function there; 6,066 `memory.copy` sites are inline; Node 22 accepts a module with two memories; the only clock the module imports is
`performance.now`. Not checked: that the rewritten module runs, its speed, and that `T-007-real-nyc.save` takes every step (edit-size uses an enriched copy of it).

## Estimate and builder
**85 min**, Gemini Neon, about 550 new lines (est.) and 300 moved. Similar: T-6558's simulation guard 43 min for its last run (Astra), its worker half landed 526 lines.
If step 0 takes more than its 20 minutes, land the rewriter and its tests alone and leave the command as the rest of T-7356.

VERDICT: simplest

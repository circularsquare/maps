# T-6627 plan: Astra runs its own bench hold and puts files back; with T-7225 (bench builders' dev runs)

**Call made mid-build, 12-20 08:45 (orchestrator, to t6627):** Your own reading is right: test_twpaths.py:105 expects a refusal outside the WASM store but builds its path under a temporary folder, which the guard already allows. Fix the test setup, not its expected result: pick a path the guard refuses (outside the tree, scratch, temp and the WASM store), then rerun the Python suites and gates and report with Fate. The Neon permission review was done in the plan check (notes/T-6627-check.md); the post-landing probe is mine.

Written against master a3a11b762. Paths are under `trainworld/`. Nothing here was run. Tooling only: no sim/, no app/.

## Plan check
Neon's check (notes/T-6627-check.md, PASS WITH FIXES) is right on all four gaps and on its permission review's required
guard. Each is folded in below:
- the sandbox-roots test's exclusion;
- bench_hold's quoting and script path;
- restoreFiles' path hygiene and the landings test's message match;
- two more test files in the done command.

## Differs from what was asked (read first)
- **The Goal's "as a Neon or Claude worker can" is not true today for git.** `checkout` and `restore` are in
  `GIT_DENY_VERBS` for all three runners. Reports show Claude (b6687b, b4442, b6623, publish-gate, t1898run), Neon
  (turnback-fix, t5935) and Astra (t6518, t6611, t6948, rel0502) all refused. So this plan doesn't copy an ability the others have.
  It gives all three one supported restore: `node trainworld/checks/agent-tree.mjs restore <own tree> <path>...`, which
  puts the paths back to the tree's HEAD. The others get it too, which is new for them.
- Already uniform, nothing here: rebase conflicts (`agent-tree.mjs continue` stages them; Astra's old `git add` gap). Left
  refused for Astra: `edit_bench --show` (Codex forbids edit_bench by prefix and can't carve out one form; it reads the file).

## Simplest model and invariant
- **Invariant:** a command the allowlist grants a worker runs to the end on all three runners. Anything it writes outside the
  tree goes through one self-checking entry point (bench_hold.ps1, agent-tree.mjs, agent_cargo.py). Astra runs that entry
  point outside its sandbox, and the venv's write guard lets it write the shared files it needs.
- **Why nothing simpler works:**
  - **Widening Astra's sandbox** to the git folder, the hold's lock or the store was turned down in T-6242-check. The hold
    also has to read the CPU layout and move other processes. Inside the sandbox it saw `hold: -1 physical cores` and an
    unopenable lock, and waited 30 minutes four times.
  - **A Codex allow rule alone** matches only a word prefix, so `-Run "<anything>"` would run unsandboxed. The hold checks
    its own call with `worker_allowlist.verdict`, the one judge Gemini's and Claude's rules already use.
  - **Raw `git checkout <path>`** needs a bare `--`. That breaks Codex's PowerShell match, so it runs sandboxed and can't
    write `.git/worktrees/<t>/index.lock` (T-6242 spike; t6518, t6948).
  - **Skipping the store in worker runs** would be more code and lose both the shared cache and its lock. Granting the folder is one line.
- **Store once:** the WASM store's path moves to twpaths (writable() needs it). The hold's command words become one
  constant in worker_allowlist, where they are typed three times today.
- **T-7225 folds in:** once Astra's hold runs, its dev runs meet b6806's and b7139's snap_wasm refusal (t6560 too).
- Track rules: 0 rows added, 0 removed.

## Changes
- **tools/worker_allowlist.py**
  - New `HOLD_WORDS`: the hold's command words, rendered by `bench_forms`, `claude_allow`, `prompt_lines` and `codex_rules`.
  - New `TREE_RESTORE = "restore"`, with paths after the tree name.
  - `codex_rules` gets allow rules for the hold's words, both slash spellings, and for `node agent-tree.mjs restore <tree>`.
  - `agy_tree_allow` adds the restore form: one or more `trainworld/...` paths, no `..`.
  - Claude needs no new rule (node is allowed), and agent-tree.mjs decides.
  - `prompt_lines` (Gemini's and Astra's prompts) and the module docstring gain one line for restore.
- **tools/ops/bench_hold.ps1**
  - **Worker check, first, before any other step.** It runs in a worker run (`TW_WORKER_RUN`):
    - A `"`, CR or LF in -Run is refused.
    - It rebuilds its own command line from every bound parameter (-Restore, -Name and -Interval too).
    - It runs `python (Join-Path $maps 'trainworld/tools/worker_allowlist.py') "<line>" --tree <leaf of TW_WORKER_TREE>`.
      The path is resolved like cores.py is. The line's `"` is escaped as `\"`, because PowerShell 5.1 strips unescaped
      inner quotes from a native call's argument.
    - Any nonzero exit prints the verdict and exits 2: no lock, no claim. With no tree it refuses too.
  - **Topology:** when it reads fewer than 2 physical cores (core 0 is never held), exit 2 at once and say so.
  - **`Lock-Hold`:** only a sharing violation counts as another hold. Any other open error exits 2 at once and names the
    error, instead of waiting out -Timeout.
  - The header comment gets both points.
- **tools/twpaths.py**
  - New `wasm_store()` (maps/.tw-snap-target/wasm-store).
  - `writable()` in a worker run adds that folder. edit_bench's and perf_bench's full WASM build takes the store's index
    and key locks and puts its build there.
    `test_sandbox_roots_covers_writable_worker_folders` adds `wasm_store()` to its `excluded` set, beside `_seed/readers`,
    because only unsandboxed entry points write it. `sandbox_roots` stays as it is. This is decided here, so it is not a test question for her.
  - New `safe_output(stream)` sets a strict text stream's errors to `backslashreplace`, as stderr already is.
    `guard()` calls it on stdout. It reaches every venv start through the existing .pth, with no reinstall.
    agent_cargo.py wasm's emoji crash came from its own `sys.stdout.write` of wasm-pack's output. About 20 tools patch this one by one today; they stay as they are.
- **tools/snap_wasm.py:** `store()` goes. `build_lock`, `take`, `put` and `prebuild` call `twpaths.wasm_store()`, and
  `seed_target`'s ignore name comes from it.
- **checks/agent-tree.mjs**
  - `workerRefusal` also passes `restore` on the worker's own tree with at least one path. Its message names restore.
  - New exported `restoreFiles(dir, rels)`:
    - turns `\` into `/` first, for both the checks and the record's keys;
    - refuses an absolute path, a `..`, or a path outside `trainworld/`;
    - refuses a path that is a link or sits under one (`isLink` on the path and on each folder above it);
    - then runs `git checkout HEAD -- <rels>` in the tree, the `--` inside node;
    - drops the restored paths from the copy record (`copiedFile`).
  - `main` gets a `restore` branch; the header usage gets one line.
- **docs/orchestrator/agents.md** "Worker permissions": one line: workers restore with agent-tree.mjs; Astra holds itself.

## Readers, from a search (owner in bold)
- **Hold command words (worker_allowlist HOLD_WORDS):** worker_allowlist.py:351 (bench_forms), :566 (claude_allow),
  :598 (prompt_lines), new codex_rules; test_worker_allowlist.py:414, :447, :492, :499; the rebuilt line in bench_hold.ps1, a
  PowerShell copy pinned by the test below.
- **bench_forms / verdict (worker_allowlist):** worker_allowlist.py:328 (agy_allow), :822 (_part_refusal), new caller
  bench_hold.ps1 through the CLI (:902-913).
- **TREE_SUBCOMMANDS / workerRefusal (worker_allowlist / agent-tree.mjs):** worker_allowlist.py:37, :310, :498;
  agent-tree.mjs:1812, :1821; landings.test.mjs:204-208, :212 (the message match). agent-tree's own ['rebase','continue'] is a second copy across
  the JS/Python line, named and not folded.
- **codex_rules (worker_allowlist):** codex_agent.py:131, :242; test_codex_agent.py:105-106, :121.
- **WASM store path (twpaths.wasm_store):** snap_wasm.py:91-92 (goes), :97, :129, :137, :233, :295, :317; callers
  edit_bench.mjs:1135, perf_bench.mjs:215; docs/code-map.md:538 (still true).
- **writable() (twpaths):** twpaths.py:216, :269, :287; agent_cargo.py:611; test_worker_allowlist.py:868-891.
- **guard() (twpaths):** its only caller is the .pth line, twpaths.py:303; docstring :16.
- **Copy record tw-copied-game-json.json (agent-tree.mjs writes, overlap.mjs reads):** overlap.mjs:37, :39, :40-42, :45-48,
  :51, :317; agent-tree.mjs:369, :373-382, :604, :831, :949, :965, :978, :1842; test_overlap.py:155; remove.test.mjs:34.
- **bench_hold.ps1 callers:** CLAUDE.md:189, test_bench_hold.py:12, test_win_pin.py:25 and :217 (the script must still parse).

## Deletes
- `store()` in tools/snap_wasm.py (now `twpaths.wasm_store()`).
- The three typed copies of the hold's command words in worker_allowlist.py (now `HOLD_WORDS`).

## What the player will see
Nothing. No player text, no changelog item.

## Not asked for
None for the player. Its three permission changes (Astra's hold outside the sandbox, restore for every worker, worker builds
writing the WASM store) get a Neon review before they go in and one line to her after (agents.md "Worker permissions").

## Goals, edit time, derived state
- Goals: none made less true; the new refusals meet workers, never players.
- Edit time: no game code. A worker's hold gains one Python start (about 1 s); nothing per edit, no scans, no caches skipped.
- Derived state: the tree's copy record; `restoreFiles` drops what it restores (agent-tree.mjs, its only writer).

## Production files
- trainworld/tools/worker_allowlist.py#HOLD_WORDS#TREE_RESTORE#bench_forms#claude_allow#prompt_lines#agy_tree_allow#codex_rules
- trainworld/tools/ops/bench_hold.ps1#Lock-Hold#(top: worker check, topology)
- trainworld/tools/twpaths.py#wasm_store#writable#safe_output#guard
- trainworld/tools/snap_wasm.py#store#build_lock#take#put#prebuild#seed_target
- trainworld/checks/agent-tree.mjs#workerRefusal#restoreFiles#main
- trainworld/docs/orchestrator/agents.md
- Tests: trainworld/tools/test_codex_agent.py, trainworld/tools/test_worker_allowlist.py,
  trainworld/tools/ops/test_bench_hold.py, trainworld/tools/test_twpaths.py, trainworld/checks/landings.test.mjs,
  trainworld/checks/remove.test.mjs

## Tests (what each shows)
- **test_worker_allowlist, new:** for a hold line with -Cores 4 and an edit_bench -Run, and for a restore line, verdict
  allows it, and some Codex allow rule from codex_rules is a word prefix of it. A non-worker -Run (`--baseline`) is refused by
  verdict. This pins the invariant across the three runners.
- **test_codex_agent:** the existing rules test also expects the hold and restore allow rules. The forbidden list is unchanged.
- **test_bench_hold.** Fixture: its temp copy with a held lock, plus a stub `trainworld/tools/worker_allowlist.py` that
  writes the line it got and exits by an env value. With TW_WORKER_RUN and TW_WORKER_TREE set:
  - stub exit 1: exit 2, nothing in benchhold/ but the test's lock;
  - a -Run holding `"`: exit 2 before the stub is called;
  - stub exit 0: the hold reaches the lock and says another hold is running;
  - the stub got exactly the line test_worker_allowlist checks;
  - with hold.lock made a folder and -Timeout 30: exit 2 naming the error, with no "waiting for".
- **test_twpaths:** in a worker run, writable() covers a lock file under wasm_store(); safe_output on a cp1252
  TextIOWrapper writes an emoji without raising (in process: a child Python would load the main tree's twpaths).
- **landings.test.mjs:** restore with a path on the own tree passes; restore with no path, or on another tree, is refused.
  The :212 match follows the new message.
- **remove.test.mjs, copying fake():** restoreFiles does the following:
  - puts an edited tracked file back to HEAD;
  - refuses `../x`, an absolute path and a path through a link, changing nothing;
  - takes a restored copied game json, given with `\`, out of the copy record.

## Done command
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_worker_allowlist.py trainworld/tools/test_codex_agent.py
  trainworld/tools/test_twpaths.py trainworld/tools/ops/test_bench_hold.py trainworld/tools/test_snap_wasm.py
  trainworld/tools/test_win_pin.py` (the last two cover snap_wasm's locks and the hold script still parsing)
- `node --test trainworld/checks/landings.test.mjs trainworld/checks/remove.test.mjs`
- `node trainworld/checks/gates.mjs --change tooling`
- **Stop rules:** verdict raising inside a worker run (a Refused from twpaths.main()): stop and report, don't skip the
  check. The stub test's line still unlike test_worker_allowlist's after two fixes: report both lines.
- **After landing (orchestrator):**
  1. `codex_agent.py run <probe> --dry-run` shows the new rules.
  2. One short Astra probe on a scratch tree runs `bench_hold.ps1 -Cores 2 -Run "node <scratch>/hold.mjs"` (prints
     TW_CORE_HOLD) and an `agent-tree.mjs restore` of one edited file. The hold must print a nonzero mask.
  3. If it still prints `-1 physical cores`, the rule didn't match. Check with `codex execpolicy check -r` and report; no new
     spellings by guess.
  4. T-7225's check is b6806's pending dev run: `edit_bench --save nyc --runs 1 --only station --steps` on t6806 gets past the full WASM build.

## Estimate and builder
- **Builder:** Astra (tooling, no sim/), then a Neon permission review. About 180 lines with tests.
- Similar finished work, launch to landing: T-7085 168/69 lines 37 min; T-6649 202/81 about 25 min; T-6643 89/5 50 min.
- **About 45 min, 60 with the review.**
- **If it runs long, split:** `restore` (agent-tree.mjs, its rule renderings and tests) becomes its own task, and the hold
  plus T-7225 stays T-6627.
- **Same family, not folded:** T-6744 (agent_cargo forms with a bare `--` fall into the sandbox), T-6678 (bench game json).

VERDICT: simplest

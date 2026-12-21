# T-7272 plan: resume notes get their closing steps from the tool (T-7274 folded in, own section)

Written 12-20 against master 577698307, read-only. Nothing here was run. One landing, `--task T-7272,T-7274`.

**Differs from the task text (her 12-19 rule):**
- The closing steps depend only on the tree's changed paths and the task's notes, not on the task's kind. The kind fed only the `--change` label, and gates.mjs's CLI ignores it ("--change only labels the landing's ledger row", gates.mjs top).
- A worker that changed sim/ is told to run the full Rust suite (`agent_cargo.py test --full`, about 8 min) before it reports, not only for a route or capacity change. The landing already runs it on every sim/ change. Its pass stamp then lets the landing skip its own run while sim/ is unchanged, so the total time stays about the same.

## Simplest model and invariant
- **Invariant: a worker's closing steps are the landing's own check rows for its tree, read from the one table the landing runs them from.** brief.py words them once (`closing_lines`). The brief, every resume and a builder's resume message all print that function's output.
- Today the landing's checks are hand-built in three places in agent-tree.mjs: `quickChecks`, `testBeforeLock` and `heldSaves`. brief.py, the resume notes and docs/orchestrator restate them by hand. That is how a note asked for all 40 held saves (the landing runs `LANDING`, 10, and only when `saveLoadReason` finds a load change) and left out the full suite (the landing runs it on every sim/ change).
- **Why nothing simpler works:**
  - A Python copy of the triggers in brief.py would be a second owner. The landing is JS, and its held-save trigger is `saveLoadReason` in held-saves.mjs.
  - Only the landing knows what it runs, so the table lives beside it.
  - agent-tree.mjs is 1,999 lines (limit 2,000), so the table moves out into a new module. That leaves agent-tree.mjs shorter.
- **Each table row has:**
  - a label;
  - `when`, in plain words;
  - `why`, the concrete reason for this tree, or '' when the row doesn't apply;
  - the worker's command(s), typed from the tree root;
  - the landing's argv beside them.
- **Rows, in the order the landing runs them:**
  1. **gates:** always. Worker runs `node trainworld/checks/gates.mjs`, plus `--deletes trainworld/notes/<T>.md` when that task's notes have a `## Deletes` block. This is the same default finish applies today (agent-tree.mjs:1607-1608), which moves into the module.
  2. **rust tests:** when sim/ changed. Worker runs `agent_cargo.py test --full`. The landing adds `--force`, which `_run` refuses in a worker run (agent_cargo.py:1643).
  3. **typecheck:** when app/ changed. Worker runs `npm run check --prefix trainworld/app`, after `agent_cargo.py wasm` when sim/ changed too. The landing keeps its direct `tsc --noEmit`, which is the same program.
  4. **ruff:** when a .py file under pipeline/ or tools/ changed. Worker runs `python -m ruff check <those files>`. The landing keeps `ruffOwn`, which blocks only on diagnostics the change added. The worker line says so.
  5. **pipeline tests:** when a .py file under pipeline/ changed. One argv from the tree root for both the worker and the landing.
  6. **held saves:** when `saveLoadReason` gives a reason. Worker runs `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --landing`. The landing keeps `heldSaves` (pins, review, WASM refresh), and that function takes its trigger from this row.
- **Track rules:** adds 0 rows and removes 0. Nothing here touches docs/track-rules.md.

## Changes
- **checks/landing-checks.mjs (new)**
  - `landingChecks({ dir, files, base, head, tasks })` returns the rows above. `touchesSim` and `rustStep` move here from agent-tree.mjs.
  - `gateDeletes(dir, tasks)` is the `## Deletes` default (uses `parseDeletes`).
  - CLI: `node trainworld/checks/landing-checks.mjs <tree dir> [--task T-1,T-2]` prints the rows as JSON (label, when, why, worker).
  - A missing tree folder gives every row with an empty `why`. No `windowsHide`-less spawns.
- **checks/agent-tree.mjs**
  - `quickChecks` builds its steps from `landingChecks`.
  - `testBeforeLock` and `landTree` take the held-saves and rust triggers from it.
  - `previewHeldSaves` goes. The dry runs in `finishRound` and `main` (land) print every applying row with its why, from the same call.
  - `parseFinish` calls `gateDeletes`.
  - The header comment (":35 eight held saves", which is stale; `LANDING` has 10) points to the module.
- **tools/brief.py**
  - New `closing_lines(tree_dir, task)`:
    - runs the main tree's checks/landing-checks.mjs (the copy the landing runs);
    - prints one header line ("Before you report, run what the landing runs on your tree, from the tree root, and fix what fails");
    - then one line per row: an applying row as `now (<why>): <commands>`, any other row as `if <when>: <commands>`;
    - then one line: the "A failing test" rule from trainworld/CLAUDE.md, by name.
    - A failed call exits with its error. There is no fallback text.
  - `build` uses `closing_lines` in place of `gate_line`.
  - The "Code written" paragraph ends "then run the closing steps and report". "the landing runs them all" and "the full suite once at the end" go, because the rows hold them.
  - `main` gets `--closing`: with `--tree` and the task it prints only `closing_lines`, for a builder's SendMessage resume. The other required flags are checked only without it.
- **tools/gemini_agent.py**
  - `resume_prompt(a, game_text, state)` appends `brief.closing_lines(trees_dir() / a.tree, a.task)`, except for a diagnosis run (`"diagnosis" in state`).
  - `resume_run` prints the same lines before it spawns, so the orchestrator sees them and leaves tests out of `--note`.
- **tools/claude_agent.py#run, tools/codex_agent.py#run:** pass `state` to `resume_prompt`. Nothing else changes.
- **Docs**
  - trainworld/CLAUDE.md "Before you report" line: run the closing steps your brief or resume lists.
  - docs/orchestrator/agents.md: the resume line (:95-96) says the tool adds the closing steps and a note names only what changed. :97-99 goes (see Deletes).
  - docs/orchestrator/landing.md:26: the builder message becomes "review findings: <path>; fix them and report" plus the output of `brief.py <T> --closing --tree <t>`. A Gemini resume gets the steps by itself.
  - docs/code-map.md: the module, one line.
  - checks/INDEX.md: its row (copy gates.mjs's).

## T-7274 (same landing): landing gates read the tree's own check files
- **Why it is folded in:** the gates row is row 1 of the same table, in the same `quickChecks` edit.
  - Built alone, T-7272 would leave the gates as the one row the landing runs in-process. That is main's `sourceGates` through main's track-rules.mjs, the T-7239 refusal.
  - With the fold, its landing argv is the worker's command run with cwd = the rebased tree. The tree's gates.mjs, track-rules.mjs, line-limit.mjs and the rest judge it.
  - About 15 min more. A separate landing would edit the same row twice.
- **Invariant: every landing check runs the tree's own copy of its script.** Rows 2-6 already run the tree's files. Only the gates were imported from main.
- **gates.mjs CLI** takes `--into <ref>` (default master). The landing passes it only when its base isn't master, so a dry run on an old tree works. `GATE_FLAGS` is unchanged, because finish shares it.
- **agent-tree.mjs** drops its `sourceGates` import, and `quickChecks` reads the "gates ok:" line from the child's output.
- **The trade:** a tree that loosens its own gate is judged by the loosened copy. That is the goal as written. The review and close check see any diff to checks/, and trainworld/CLAUDE.md already requires asking before a check is loosened.

## Readers, from a search (owner after the change)
| Thing | Readers | Owner |
|---|---|---|
| `quickChecks` | agent-tree.mjs:702 (def), :1105 `landTree`, :1658 `finishRound` dry run, :1884 `main` land dry run | agent-tree.mjs, rows from landing-checks.mjs |
| `rustStep` | agent-tree.mjs:682, :709, :1001 `testBeforeLock` | landing-checks.mjs |
| `touchesSim` | agent-tree.mjs:680, :709, :899, :993, :1103, :1106, :1152, :1632, :1883 | landing-checks.mjs (imported) |
| `heldSaves` / `previewHeldSaves` | agent-tree.mjs:688, :1003, :1106 / :683, :1657, :1883 | heldSaves stays; preview goes |
| `saveLoadReason`, `LANDING` | held-saves.mjs:20, :301; agent-tree.mjs:53, :685, :689; held-saves.test.mjs:9, :194 | held-saves.mjs (read only) |
| `sourceGates` | agent-tree.mjs:58, :704; gates.mjs:222, :273; gates.test.mjs:9, :62 | gates.mjs; the landing goes through its CLI |
| `GATE_FLAGS`, `gateProblem` | agent-tree.mjs:58, :1546, :1578, :1585; gates.mjs:21, :24, :265-268 | gates.mjs, unchanged |
| `## Deletes` default | agent-tree.mjs:1607-1608 | landing-checks.mjs `gateDeletes` |
| `gate_line`, `CHANGES`, `--change` | brief.py:32, :353-358, :430, :510; test_brief.py:30-41 | deleted |
| `resume_prompt` / `RESUME_PROMPT` | gemini_agent.py:534, :541, :812; claude_agent.py:440; codex_agent.py:316 | gemini_agent.py |
| `resume_run` | gemini_agent.py:1055, :1088; claude_agent.py:618; codex_agent.py:523 | gemini_agent.py |
| written closing steps | CLAUDE.md:150; agents.md:95-99, :109; landing.md:26; brief.py:417-429 | brief.py `closing_lines` |
| `gates.mjs --change tooling` as a sample command | test_builder.py:242, test_worker_allowlist.py:62, :159 | unchanged (still a valid CLI) |

## Deletes
- brief.py: `gate_line`, `CHANGES`, the `--change` flag and its docstring line, and the two closing sentences of the "Code written" paragraph.
- test_brief.py: the `GateLine` class (its two tests), replaced by the closing-lines tests.
- agent-tree.mjs: `previewHeldSaves`; the step list inside `quickChecks`; `rustStep` and `touchesSim` (moved); the `## Deletes` default in `parseFinish` (moved); the `sourceGates` import (T-7274).
- docs/orchestrator/agents.md:97-99 ("A resume note that ends in a full test run repeats the general rule..."): the tool's closing lines carry that rule now. landing.md:26: "run your full tests". CLAUDE.md:150: the `--change <fix|...>` form.
- No old model is kept. An orchestrator that still passes `brief.py --change` gets argparse's error naming it.

## What the player will see
Nothing. Only agents and the orchestrator see a difference. A brief lists what the landing will run. A resume (`gemini_agent.py`, `codex_agent.py` or `claude_agent.py resume`) appends the steps that apply to the tree as it is and prints them for the orchestrator. A landing judges a tree's gates by the tree's own check files. No player text and no changelog item.

## Not asked for (ideas, out of the build)
- Should the runner hold a `Fate: done` report until each applying row has a passing run in that session? agent_cargo.py already records test runs, and held-saves.mjs writes a verdict file. The instruction would become a check, the way the sim compile gate holds reports today.
- Should the landing skip its own Rust run when the worker's full pass covers it and master's sim/ since then touches none of the tree's files? This is T-7085's scoped `rustStep`, which was planned but never built (master still runs a fixed `--full`). It would make the new worker step save landing time every time.

## Edit time and derived state
- **Edit time:** none. Tooling only, no game code.
- **Derived state:** none. The rows are worked out from the tree's diff on each call, and nothing is stored.

## Production files
- trainworld/checks/landing-checks.mjs#*
- trainworld/checks/agent-tree.mjs#quickChecks#rustStep#touchesSim#previewHeldSaves#heldSaves#testBeforeLock#landTree#parseFinish#finishRound#main#use
- trainworld/checks/gates.mjs#main
- trainworld/tools/brief.py#closing_lines#build#gate_line#CHANGES#main
- trainworld/tools/gemini_agent.py#resume_prompt#resume_run
- trainworld/tools/claude_agent.py#run
- trainworld/tools/codex_agent.py#run
- Tests and docs (not in --files): checks/landing-checks.test.mjs, tools/test_brief.py, tools/test_worker_allowlist.py, trainworld/CLAUDE.md, docs/orchestrator/agents.md, docs/orchestrator/landing.md, docs/code-map.md, checks/INDEX.md

## Done command and tests
- **Tests, and what each must show:**
  - **checks/landing-checks.test.mjs**, on real master commits, as held-saves.test.mjs:186-197 does:
    - a4458a453 (save-levels): the rust and held-saves rows apply, with that reason;
    - a sim/ commit from that list whose `saveLoadReason` is null: rust applies, held saves doesn't;
    - cceb9cf54 (tools/ .py only): ruff applies, rust doesn't;
    - the gates row always applies;
    - `--deletes` appears only when a temp notes file (mkdtempSync, as :55) has a `## Deletes` block;
    - T-7274: the gates row's landing argv names the tree's `trainworld/checks/gates.mjs` with cwd = the tree, and has `--into` only when base isn't master.
  - **test_brief.py:**
    - `build` and `resume_prompt` give identical closing lines for the same tree and task, with the CLI's JSON mocked once;
    - an applying row prints as "now (why)", any other row as "if when";
    - no `--change` in a brief.
  - **test_worker_allowlist.py:** every worker command the CLI prints for a missing tree (all rows, with `--deletes`) is allowed for Gemini, Codex and Claude workers.
- **Done:**
  - `venv/Scripts/python.exe -m unittest trainworld/tools/test_brief.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py trainworld/tools/test_codex_agent.py trainworld/tools/test_worker_allowlist.py`
  - `node --test trainworld/checks/landing-checks.test.mjs trainworld/checks/gates.test.mjs trainworld/checks/held-saves.test.mjs`
  - `node trainworld/checks/gates.mjs`
- **Stop rules:**
  - If the pipeline unit tests don't all pass from the tree root where they pass from trainworld/ (same count, same run), stop and report. That row would keep a cwd of its own.
  - If the allowlist test refuses a row's worker command, stop and report the command. Don't widen the allowlist in this landing.
- **At landing (the orchestrator):**
  - finish `--dry-run` on this tree prints the same applying rows as `brief.py T-7272 --closing --tree t7272`.
  - The real landing's gates step reports "gates ok" from the tree's copy.
- **Budget:** Tooling. No game runs, no benchmarks.

## Estimate
- **Similar work:** T-7085's Astra run (agent-tree.mjs and held-saves landing steps) took 20.2 min. T-7284 took 10.3 and T-7271 5.9 (agent-tokens.jsonl).
- **This one:** about 250 lines over 7 production files plus tests and docs: **35-45 min, Astra** (`codex_agent.py`; tooling goes to Astra per docs/orchestrator.md "Which model does what").
- **Overlap:**
  - t7289 and t7294 change held-saves.mjs, which this plan only reads.
  - t7292 showed every file staged as deleted at 12-20 (a tree mid-creation or broken). Check it before launch.

VERDICT: simplest
edit time ok
derived state: none

# Orchestrator: planning, starting and running agents

Read before planning, sizing, starting or briefing an agent, on its report, question or refusal, and on a quiet one. How many, and
which model: `docs/orchestrator.md` "Current settings". Both orchestrators, except the last section.

## Anita's laptop

Anything done there over ssh, timings included (`tools/ops/laptop_bench.mjs`), goes to a `general-purpose` agent; a `tw-builder` can't use ssh.
The brief names each job and what not to touch: it is her own computer, so no restart, no setting changed and none of her
programs closed without her word.

## Plan before launch

- **Every writing task** launches only with a committed simplest-model plan and a passing plan check, in every area (a task of 20
  minutes or less: `--trivial "<why>"`). Planners get `artifacts/trainworld/scratch/orchestrator/planner-brief.md`.
- **Goals are checked at planning**: `tasks.md` "Goals".
- **Track rules are approved at planning**: a plan lists every track rule it adds, changes or removes, with the row's new wording, and goes to
  Anita before the task starts, which waits for her approval. A rule row the plan did not list goes to her before the landing.
  The message itself quotes each row's full current text next to the new one, and the full text of every row being dropped or folded
  into another (Anita 12-24: "you really should be giving me the text before. especially for the rules we're dropping").
- A plan has a plain paragraph "What the player will see". It names what each intermediate landing still leaves guessed or
  patched, and goes straight to the end state when that isn't much bigger. One whose test reproduces a bug starts with a run of
  about 10 minutes that only shows the test fails on master; the rest is built after.
- For existing game checks the worker will run, run `standing.mjs run --only <names> --state <folder> --no-file` once on master. `--only` takes checks in the nightly list (`standing.mjs plan`); run any other with `node`. Record each result at the top of the plan, including any failures.
- **The plan check** is a read-only review by Neon (`gemini_audit.py`) on a Claude plan or Opus (`claude_audit.py`) on a Gemini plan. Return findings to the planner before launch.
  Give either script `--brief trainworld/docs/orchestrator/plan-check.md --out trainworld/notes/T-x-check.md "<task and plan>"`.
- **Three Helium reads of each simulation plan** (a trial on 20 plans, T-7323): beside the plan check, run
  `gemini_audit.py --model helium --effort xhigh --brief artifacts/trainworld/gemini/helium-read-<undo|saves|readers>.md --out trainworld/notes/<id>-read-<kind>.md "<task and plan>"`,
  all three at once. The planner (or you, for a plan already checked) takes the findings that hold up against the code and ignores
  the rest. Add the plan to the tally in notes/T-7323.md, and fill in its last column after its first review.
- **A call made mid-build** goes at the top of the task's plan on master, where the close check reads it without a
  rebase. Check the printed commit result and add calls made outside the worker commands by hand.

## Size

**A task is one landing.** When filing it and again before launching it, estimate its minutes from similar finished tasks
(`tools/agent_tokens.py stats`, `run_history.py`) and say so in its Context. Over about 150 minutes it is filed as separate tasks before it
starts, each one landing. Structural track work gets the split from an Opus planner, as part of its plan. When a task needs a
second run, consider whether it was sized wrong, and tell her which.

## Starting one

- **"Like it is now"**: when Anita says something should stay as it is, the task says "unchanged from today", never a number. Compare a picture
  with her own words before she sees it.
- **Below the target**, the board watch's idle line names the top task that can start now, with its command. Heavy agents (Rust builds, big saves) can fill the
  machine with fewer; start one when its work is ready, not to fill a slot.
- **Start a planned task** with `venv\Scripts\python.exe trainworld/tools/brief.py T-123`. It saves the brief in
  `artifacts/trainworld/scratch/orchestrator/brief-t123.md`, runs `tasks.py launch` and starts the worker on success.
  For a Claude builder, make the printed Agent call. Use `--no-start` for just the brief and resolved file list.
  The plan supplies one Production files block. Give each file with its folder. A short path must have a unique match on
  master. A new file needs an existing parent folder. Without a block, supply `--files a,b#fn` or `--files none`.
  Override defaults with `--tree`, `--model` or `--kind` (sim for sim changes, otherwise logic for app, otherwise tooling).
  Pass `--trivial`, `--diagnosis`, `--anita-ok` and `--her-ok` directly to the brief. It collects plans, reviews, diagnoses and repeats by task id.
  Use `--todo` for a verbatim short-term item and `--her-words` for her exact words.
- **Benchmarks an agent asks for** are run by a Helium worker, never from your own session: `tasks.py launch <name> --task T-123 --tree <tree>
  --bench-only "Measure NYC edit time"` (no `--files`), then `gemini_agent.py start <name> --model helium`. Its command:
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/perf_bench.mjs run ..."`
  (same for `edit_bench.mjs`).
- **Two trees compared side by side**: for counts or figures (`edit-work.mjs`) start both, with no hold. For seconds, one hold and one script that
  starts both, each with `TW_CORES=3`: `bench_hold.ps1 -Cores 6 -Run "<script>"`; `perf_bench.mjs compare` is better where it fits.
- A bench or measuring brief names only the commands the worker runs; never `reports.py show` (orchestrator-only, `tree_guard` refuses it and the worker stops on it).
- A resume note after a run with more than 10 failures says so: agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and reads its cause table only with leading pipes (`| cause | count | what to do |`).
- **Worktrees**: one per code agent (`checks/agent-tree.mjs new <name>`), removed when its agent is done. In the Claude app never tick its Worktree
  box. Keep sessions in one permission mode (a held cross-session message drops after 5 minutes), and the terminal `claude` on PATH for claude_agent.py.

## Overlap (`checks/overlap.mjs`)

- **For a manual launch, give `tasks.py launch` `--files`**, as `path#fn1#fn2`, `#use` for imports, `#top` for what stands above the first item, or `path#*` for a whole file; docs are ignored. It
  refuses what overlaps and names the owner. Commit the main tree's own edits to those files first, so the tree starts with them.
- **Message files** (`app/src/i18n` messages, sources and `context.json`) clash by key: `path#key`, the file alone (only the keys the
  tree has changed) or `path#*`. A rebase merges two trees' keys by itself and stops on one key changed both ways.
- **A tree holds what it declared plus what it changed** while its agent writes; once a report of its run says "Code written" or
  `Fate: done`, only what it changed.
- **A watch `clash:` line** means two owners changed the same file or function: pause one or `agent-tree.mjs hold` the other's landing,
  and tell both agents. When a tree that shared a file by functions lands while the other is still running, tell the running tree to
  `agent-tree.mjs rebase` itself. Changing a file or function a launch didn't declare is allowed. The worker explains why in the report.
  Act only on a `clash:` line.
- **Shared files gone**: a `missing:` line (the watch every 15 minutes, a landing's output) names a shared place (`data/*`, `notes/`,
  `TASKS.md`) and what it lost since the last listing, with sizes: tell her at once, in full, and find what deleted it (the agents
  and jobs running since that time) before anything rebuilds there.

## While it runs

- **Telling a running worker something** takes SendMessage for a builder, `gemini_agent.py say <name> "<text>"` for Neon,
  `codex_agent.py say <name> "<text>"` for Astra, or `claude_agent.py say <name> "<text>"` for Claude.
  The worker gets the message when its current tool call ends or when it finishes its turn.
  If the worker is waiting on `question.py`, the message answers it. Once the run ends, use `resume <name> --note "..."`.
  Name only what changed. The tool prints the closing steps for the current tree and appends them to the worker's prompt.
  Every `say` and `resume --note` goes at the top of each task's plan on master, oldest first.
- **A fresh worker, not another resume,** for a task whose worker has run about 2 hours or more and now meets a rebase or a full test
  run: start one on the same tree with a short summary of where it stands.
- **Never start or resume a worker in a tree the landing agent is running tests in** (T-7821 will make the tools refuse): a follow-up landing
  gets a new tree, or waits until the landing agent says the full run is green.
- **Test groundwork lands first**: when a change will trip many old tests for one shared reason (a fixture shortcut, a helper the
  change makes wrong), land the test fix as its own task before the change.
- **Many failures go to a builder that can run tests**: a diagnosis of more than about 5 unexpected failures is a builder's (it runs the
  suite and sorts them all in one pass), not a read-only helper's, which explains one batch at a time.
- **Starting a diagnosis** (`docs/orchestrator.md` "Diagnosis before rerun"). It may add temporary prints in the tree and rerun only the named
  failing tests, at most 3 runs, and its tree diff must match the one it started with apart from its notes when it reports. On the
  failed tree run `tasks.py launch <name> --task T-x --tree <tree> --review`, then
  `gemini_agent.py start <name> --brief <file> --task T-x --tree <tree> --model neon --diagnosis` or
  `builder.py new <name> --brief <file> --task T-x --tree <tree> --model opus --diagnosis` and the Agent call it prints.
  Copy full Rust test paths from the failure output. Diagnosis reruns use automatic `--exact` matching. Other test runners, wasm
  and figures are off limits. Inspect the files listed in a hold or timeout warning before rerunning. The runner never restores them.
- **A worker's question** reaches you at once as `[question, automatic]`. The worker waits up to 15 minutes,
  then reports with the question.
- **Stopped on a refused command**: clear the block (the permission below, or run the step and leave its output where the worker can read
  it), then SendMessage the builder what changed with the closing steps from `brief.py <T> --closing --tree <t>`,
  or use `resume <name> [--note "what changed"]` for Claude, Astra or Gemini in the same session and tree.
- **Worker permissions**: a command one of our own workers was refused and needs may be allowed without asking her, in the workers' own
  lists only (`tools/worker_allowlist.py`, which also judges a builder, and what `brief.py` passes on). A second model checks the change
  first (Neon or Opus: what it allows, what it could write or delete, and whether it is clearly fine or on the fence). Clearly fine: add
  it and tell her afterwards in one line. On the fence: ask her first. Always hers: the deny rules in `.claude/settings.json`, whatever
  auto mode refuses, and everything under "What waits for her word" (trainworld/CLAUDE.md). Nobody runs a refused command another way,
  through another tool, a helper or a script.
  Workers restore tracked files with `node trainworld/checks/agent-tree.mjs restore <tree> trainworld/<file> ...`. Astra may run
  `bench_hold.ps1` itself for timings.
- **Files you fetch for a worker** go in `artifacts/trainworld/scratch/<agent>/fetched/`, which workers can read; never your own
  scratchpad, which they cannot, and not directly in `scratch/<agent>/`, where a `.py` is runnable.
- **Workers run their own repro scripts** and map unit tests (`npm run test:ts --prefix trainworld/app -- src/map/<x>.test.ts`): read-only
  scripts in their scratch folder, run by full path with the venv's python (whose write guard keeps them to the tree, the scratch
  folder and the temp folder) or node. Read-only is asked, not enforced for node, and the script is not in the landed diff.

## Helpers

**Helpers write notes, docs and artifacts only.** Read-only digging goes to Neon through `gemini_audit.py`; an Agent-tool subagent is for a
plan, a diagnosis or work you need to message while it runs. Building, benchmarks and data copies are a builder's, in its own tree,
and it removes what it made before it reports. A Gemini orchestrator starts helpers only with `claude_audit.py` and `gemini_audit.py`. So the board shows a helper: `venv\Scripts\python.exe
trainworld/board/helpers.py add <name> --stage diagnosis|planning|helper [--task T-x] [--topic "..."]` when you start it,
`helpers.py end <name>` when it reports.

## Reports

- A builder's report goes to the landing agent, one line each (`landing.md` "The landing agent"); it runs the review.
- They land in `notes/agent-reports/` (`reports.py`). Put each ASK ANITA line to her and file it with `reports.py show <id> --file-asks --by <you>`
  (`reports.py read`, `tasks.py done` and `close` refuse until then). One already answered, or settled by you from her recorded words or by world data on a demand figure,
  is filed and answered at once (`asks.py answer <id> --note "<who settled it, from what>"`). `reports.py read` each once acted on.
- A report from a detached worker or another session's agent arrives as `[report, automatic]` with its id. A builder ends with the session that
  started it, so that session stays until its builders land.
- A bug of hers with no save in Downloads: ask her for one, and list it under "Her saves" in docs/test-scenes.md with what it shows.
- TaskStop leftover background work once a report is in. Once a builder without SubagentHandback has reported and stopped: `venv\Scripts\python.exe
  trainworld/tools/builder.py close <run> --why "<one line>"` before landing its tree.

## Trainworld orchestrator only

- **Parallelize UI/TS stages and pre-flip fixtures**: when a UI/TS task depends on a Rust stage whose WASM signatures are already fixed in
  design notes, `{after:<rust-task>}` is a *landing* gate, not a start blocker: launch the pure-TS stage at once. For a global sim
  invariant flip, land non-overlapping test-fixture and helper migrations before flipping the switch when possible.
- **UI briefs** ask the agent to judge its own screenshots (gaps above and below anything added); look at the one going to her before
  saying it is done. A look to change with no numbers: three clearly different versions beside the current one, at map size, on one
  sheet; land your pick, send her the sheet to swap by letter. With numbers, one version. A change to how lines or tracks are
  drawn shows a zoom sweep, every 0.2 zoom from 14 to 18, so a width jump can't hide between frames.

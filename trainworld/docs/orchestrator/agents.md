# Orchestrator: planning, starting and running agents

Read before planning, sizing, starting or briefing an agent, on its report, question or refusal, and on a quiet one. How many, and
which model: `docs/orchestrator.md` "Current settings". Both orchestrators, except the last section.

## Plan before launch

- **Every writing task** launches only with a committed simplest-model plan and a passing plan check, in every area (a task of 20
  minutes or less: `--trivial "<why>"`). Planners get `artifacts/trainworld/scratch/orchestrator/planner-brief.md`.
- **Goals are checked at planning, not landing** (her 12-17, after T-6726's join refusal reached landing on an ack: "this should
  have been brought up to me at planning stage"): a plan or a task filing that would make a GOALS.md goal less true (a new
  refusal a player could meet counts for Track 4 and 9, however rare) goes to her as a plain question quoting the goal before
  it is planned further or launched. An ack is never the route for it, and her reply to a review is not approval of it.
  Landing it needs her yes, with the narrow exception in trainworld/CLAUDE.md "Goals"; the gap is never written as a rule,
  and a task to close it is filed.
- **Track rules are approved at planning** (her 12-15): a plan lists every track rule it adds, changes or removes, with the row's
  new wording. A plan that adds or changes a rule goes to Anita before the task starts, and the task starts only once she approves
  those rules. The close check never refuses a landing over track rules: it prints the row and word counts, and names any rule row
  the plan did not list, which goes to Anita after the landing (T-6676).
- A plan has a plain paragraph "What the player will see". It names what each intermediate landing still leaves guessed or
  patched, and goes straight to the end state when that isn't much bigger. One whose test reproduces a bug starts with a run of
  about 10 minutes that only shows the test fails on master; the rest is built after.
- **The plan check** is one read-only check by the other model: `gemini_audit.py` (Neon) on a Claude plan
  (`gemini_audit.py --brief artifacts/trainworld/gemini/plan-check-generic.md --out notes/T-x-check.md "<task and plan>"`),
  `claude_audit.py` (Opus) on a Gemini plan, `--out notes/<id>-check.md`. It asks, one verdict line each, and any finding goes back
  to the planner before launch:
  1. Does a simpler model exist (fewer files, store once instead of repair)? "VERDICT: simplest" (`tasks.py launch` refuses a plan without it) or "simpler exists: ...". A plan that replaces a system and keeps the old one beside it (an old-save fallback, an "unconverted" path, a second model) is not simplest: old saves convert on load, and the old one is deleted in this landing or a named follow-up (her 12-20: "we should not be maintaining old models. if we are replacing a system, we need to include in the plan a plan to delete the old one").
  2. Does it bring edit time back (no plan is approved that does): a whole-world scan inside a loop over stops, pairs or lines; a cache or cheap gate skipped; whole-save work on every edit, trial or preview; a rare slow path made common (artifacts/trainworld/review/edit-slowdown-survey-2026-12-08.md)? "edit time ok" or "edit time risk: ...".
  3. Does it add anything worked out from other state that must be kept in sync after edits (a cache, a table, a copy with refresh or drop points), and why is storing or recomputing it not simpler? "derived state: none" or "derived state: <what, where it must be refreshed>".
  4. Does the player see anything her words didn't ask for? "visible: as asked" or "visible: <one sentence>": that part waits for her yes (docs/orchestrator.md "Unasked visible extras wait"); the rest of the plan builds.
  5. Does any stop rule use a fixed speed or memory number? It must compare with master's figure in the same run instead. Does the plan remove a penalty, rule or test limit? It names what that thing was holding up. A refusal removed or loosened: the table row with the layout it allowed (`wasm/edit_table_tests.rs`). "limits: ok" or "limits: ...".
  6. "gaps: none" or "gaps: ..." over: every reader of each thing the change moves or shares, found by a search and pasted in, and its one owner; every claim that something works "as on master", checked against the code (her 12-21: "sure"); the done command and whether this worker may run it (`tools/worker_allowlist.py "<command>"`); what breaks (tests and callers, from the readers); the fixture to copy from the scene library, or "if it doesn't reproduce in 2 runs, stop and report the shape you need"; when the
     plan adds a mode, option or setting that starts off, how the worker runs the full existing suite once with it switched on before
     reporting (her 12-15: T-6544's two-way loops passed their own tests, then failed the existing ones once they became the default); and when the change adds a step after an edit, each place that prices or charges that edit.
     For each goal in the task's head tag, read her sentence in GOALS.md (section initial and list number) and the task's
     Context. Answer "goal <id>: true after this plan" or "goal <id> still untrue: <what>; held by <T-x or nobody>".
     Tasks can close independently. Ask Anita with the goal id and sentence before marking it achieved.
     Record her explicit approval with `asks.py answer <ask> --yes <id> --note "<her words>"`.
- **Three Helium reads of each simulation plan** (a trial on 20 plans, T-7323; her yes 12-20): beside the plan check, run
  `gemini_audit.py --model helium --effort xhigh --brief artifacts/trainworld/gemini/helium-read-<undo|saves|readers>.md --out notes/<id>-read-<kind>.md "<task and plan>"`,
  all three at once. The planner (or you, for a plan already checked) takes the findings that hold up against the code and ignores
  the rest. Add the plan to the tally in notes/T-7323.md, and fill in its last column after its first review.
- **A call made mid-build** goes at the top of the task's plan on master, where the close check reads it without a
  rebase. Check the printed commit result and add calls made outside the worker commands by hand.

## Size

**A task is one landing.** When filing it and again before launching it, estimate its minutes from similar finished tasks
(`tools/agent_tokens.py stats`, `run_history.py`), and say the estimate in its Context. Over about 150 minutes (two 90-minute runs)
it is filed as separate tasks before it starts, each one landing, never as stages of one task (bridge-only stages may merge when
keeping master working after every stage slows a chain down). Structural track work gets the split from an Opus planner, as part
of its plan. A task that still needs a second run: consider whether it was sized wrong or is fine as one bigger task (larger ones
have been going faster), and tell her which.

## Starting one

- **"Like it is now"** (her 12-14, after "43% like current" became 43% and made lines thinner): when Anita says something should stay like it is now, the task says "unchanged from today", never a number. Before she sees a picture, compare it with her own words.
- **Below the target**, the board watch's idle line names the top Up next task to start. During a freeze only ready in-scope work
  counts. Heavy agents (Rust builds, big saves) can fill the machine with fewer; start one when its work is ready, not to fill a slot.
- **Start a planned task** with `venv\Scripts\python.exe trainworld/tools/brief.py T-123`. It saves the brief in
  `artifacts/trainworld/scratch/orchestrator/brief-t123.md`, runs `tasks.py launch` and starts the worker on success.
  For a Claude builder, make the printed Agent call. Use `--no-start` for just the brief and resolved file list.
  The plan supplies one Production files block. Give each file with its folder. A short path must have a unique match on
  master. A new file needs an existing parent folder. Without a block, supply `--files a,b#fn` or `--files none`.
  Override defaults with `--tree`, `--model` or `--kind` (sim for sim changes, otherwise logic for app, otherwise tooling).
  Pass `--trivial`, `--diagnosis`, `--anita-ok` and `--her-ok` directly to the brief. It collects plans, reviews, diagnoses and repeats by task id.
  Use `--todo` for a verbatim short-term item and `--her-words` for her exact words.
- For a Helium worker running only speed tests with no edits, use
  `tasks.py launch <name> --task T-123 --tree <tree> --bench-only "Measure NYC edit time"` before `gemini_agent.py start <name> --model helium`.
  Omit `--files`. The launch records the reason, claims no files, skips overlap and leaves the retry count unchanged.
- A bench or measuring brief names only the commands the worker runs; never `reports.py show` (orchestrator-only, `tree_guard` refuses it and the worker stops on it).
- A resume note after a run with more than 10 failures says so: agent_cargo.py's rerun-note check needs a NEW `## Before rerun N` section each time and reads its cause table only with leading pipes (`| cause | count | what to do |`).
- Agents don't call the advisor unless the brief says so; log each of your own advisor calls in notes/handoff-log.md (what was
  asked, whether it changed anything).
- **Worktrees**: one per code agent (`checks/agent-tree.mjs new <name>`), removed when its agent is done (1.2 GB each). In the Claude app never tick its Worktree box. Keep sessions in one permission mode (a held cross-session message drops after 5 minutes), and keep the terminal `claude` on PATH for claude_agent.py workers.

## Overlap (`checks/overlap.mjs`)

- **For a manual launch, give `tasks.py launch` `--files`**, the code files it will change: `.rs`/`.ts`/`.tsx`/`.mjs`/`.js` as `path#fn1#fn2` for functions or
  items, `#use` for use/import lines, or `path#*` to hold the whole file on purpose. Folders and bare code files are refused; an
  unknown function name counts as the whole file. Docs (`docs/`, `wiki/`, any `.md`) are ignored.
- **A brief that has the worker rebase its tree** names `agent-tree.mjs continue <t>` for resolved conflicts (`git add` is refused).
- **The launch refuses**, naming the owner and shared functions, when they meet another open tree's changed or declared parts or the main
  tree's uncommitted files (commit those first, so the tree starts with them), and refuses an undeclared tree while another owner
  holds a shared hotspot (the save-format files and the others in `HOTSPOTS`).
- **A watch `clash:` line** means two owners changed the same file or function: pause one or `agent-tree.mjs hold` the other's landing,
  and tell both agents. When a tree that shared a file by functions lands while the other is still running, tell the running tree to
  `agent-tree.mjs rebase` itself. Changing a file or function a launch didn't declare is allowed: `gates.mjs` lists those for the
  worker's report, and you act only on a `clash:` line.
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
  run: start one on the same tree with a short summary of where it stands (T-6551, 12-14: over 800 steps in one conversation).
- **Test groundwork lands first**: when a change will trip many old tests for one shared reason (a fixture shortcut, a helper the
  change makes wrong), land the test fix as its own task before the change (T-6551, 12-14: 11 failures from raw fixtures, T-6583).
- **Many failures go to a builder that can run tests**: a diagnosis of more than about 5 unexpected failures is a builder's (it runs the
  suite and sorts them all in one pass), not a read-only helper's, which explains one batch at a time.
- **A worker's question** reaches you at once as `[question, automatic]`. The worker waits up to 15 minutes,
  then reports with the question.
- **Stopped on a refused command**: clear the block (the permission below, or run the step and leave its output where the worker can read
  it), then SendMessage the builder what changed with the closing steps from `brief.py <T> --closing --tree <t>`,
  or use `resume <name> [--note "what changed"]` for Claude, Astra or Gemini in the same session and tree.
- **Worker permissions**: when you think a worker should be allowed a command, give it to them (`tools/worker_allowlist.py` and the worker
  settings); don't route around it with helpers or stall the task. The only condition: someone else checks the new permission
  before it goes in (a Neon or Opus review of the rule: what it allows, what it could write or delete). Tell her afterwards in one
  line. A builder is judged by the same rules (`tools/builder.py`).
  Workers restore tracked files with `node trainworld/checks/agent-tree.mjs restore <tree> trainworld/<file> ...`. Astra runs its own `bench_hold.ps1` for timings.
  Astra's footer counts refused calls in this run and shows the first four. Review those calls and the Permissions
  answers in its first three completed runs with a thread ID for gaps in the allowlist.
- **Files you fetch for a worker** go in `artifacts/trainworld/scratch/<agent>/fetched/`, which workers can read; never your own
  scratchpad, which they cannot, and not directly in `scratch/<agent>/`, where a `.py` is runnable.
- **Workers run their own repro scripts** and map unit tests (`npm run test:ts --prefix trainworld/app -- src/map/<x>.test.ts`): read-only
  scripts in their scratch folder, run by full path with the venv's python (whose write guard keeps them to the tree, the scratch
  folder and the temp folder) or node. Read-only is asked, not enforced for node, and the script is not in the landed diff.

## Helpers

**Helpers are Agent-tool subagents** for research, diagnosis, plans and reviews, which you can message while they run (SendMessage). They
write notes, docs and artifacts only, and the code guard refuses a helper's recursive copy; building, benchmarks and data copies are a
builder's, in its own tree (an Agent-tool subagent has your permissions, so it can `git apply` or rebase; claude_agent.py workers rebase their own tree), and a builder that measures or copies data removes what it made before it reports. `claude_audit.py` and
`gemini_audit.py` stay for the other model's checks; a Gemini orchestrator starts helpers only with those. So the board shows a
helper: `venv\Scripts\python.exe trainworld/board/helpers.py add <name> --stage diagnosis|planning|helper [--task T-x] [--topic "..."]`
when you start it, `helpers.py end <name>` when it reports.

## Reports

- They land in `notes/agent-reports/` (`reports.py`; list and show print each ASK ANITA line). Put each new one to her and file it with
  `reports.py show <id> --file-asks --by <you>`; `reports.py read`, `tasks.py done` and `close` refuse until its Ask Anita lines are
  filed. One she answered in chat, or that an orchestrator settles from her recorded words or world data on a demand figure, is filed
  and answered at once (`asks.py answer <id> --note "<who settled it, from what>"`), so it is on record without sitting on her list.
  `reports.py read` each once acted on.
- A report from a detached worker or another session's agent arrives as a `[report, automatic]` message with its id. A builder ends with
  the session that started it, so that session stays until its builders land. A worker with a tree stays on the board until its tree
  is landed, removed or released.
- TaskStop leftover background work once a report is in.
- Once a builder without SubagentHandback has reported and stopped, run `venv\Scripts\python.exe trainworld/tools/builder.py close <run> --why "<one line>"` before landing its tree.

## Trainworld orchestrator only

- **Parallelize UI/TS stages and pre-flip fixtures**: when a UI/TS task depends on a Rust stage whose WASM signatures are already fixed in
  design notes, `{after:<rust-task>}` is a *landing* gate, not a start blocker: launch the pure-TS stage at once. For a global sim
  invariant flip, land non-overlapping test-fixture and helper migrations before flipping the switch when possible.
- **UI briefs** ask the agent to judge its own screenshots (gaps above and below anything added); look at the one going to her before
  saying it is done. A look to change with no numbers: three clearly different versions beside the current one, at map size, on one
  sheet; land your pick, send her the sheet to swap by letter. With numbers, one version. A change to how lines or tracks are
  drawn shows a zoom sweep, every 0.2 zoom from 14 to 18, so a width jump can't hide between frames (her 12-17, after T-6900's
  three-zoom sheet missed a 4x jump at 15.5).
- **Her messenger**: a claude2 tab without Code Mode, with remote control on, passes her words to the session on the Orchestrator line
  and passes replies back. Answer it there too (SendMessage to its `from`), in full. A publish, deploy or restore still waits for her
  yes in this tab.

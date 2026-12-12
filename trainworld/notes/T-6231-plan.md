# T-6231 plan: codex_agent.py, an Astra builder (design round)

Written 12-11 against master ca2a2d53b by an Opus planner, after T-6230-plan.md (read that first: the Codex command,
the session file's rate figures, the limit file and `windows.sandbox="elevated"` are settled there and reused here).
Paths are under `trainworld/tools/` unless they say otherwise. What was seen on 12-11: a `read-only` run's commands
run as Codex's offline sandbox user, which reads but can't write. Everything about `workspace-write`, rules files
and junctions below is unseen, so stage 1 settles it.

## Simplest model and invariant
- **Codex's sandbox is the fence. The few trusted entry points run outside it, under the guards they already
  have.** Astra runs `-s workspace-write` with writable roots: its tree (`-C`), its scratch folder and its run folder
  (`--add-dir`). Everything it runs is confined by the OS: no writes elsewhere, no network.
- **The trusted entry points are the ones Neon and Claude workers already run:** agent_cargo.py, the typecheck,
  `node trainworld/checks/*.mjs` (play.mjs included), cores.py, question.py, agent-tree.mjs rebase and continue.
  These need what the sandbox refuses: the cores ledger in the maps root, the tree's git dir, localhost for the
  game, the cargo cache. They run outside the sandbox through execpolicy `allow` rules generated from
  worker_allowlist's existing lists. There they are confined as today: the venv python's write guard
  (twpaths.writable), agent_cargo's gates, agent-tree's workerRefusal.
- **Invariant:** an Astra worker can write only where a Neon worker can (its tree, minus the shared folders and the
  bookkeeping files, plus its scratch folder) and run only what a Neon worker can. The OS enforces it for everything
  except the entry points, and those carry their own guards.
- **The deny list has one source.** Today it is two hand-kept lists of the same words: agy_session.backstop_rules
  with git_option_denies, and claude_agent.worker_deny_rules. They become one data list rendered three ways (agy
  regex, Claude `Bash(...)`, Codex `prefix_rule(... decision="forbidden")`). In model A the sandbox already stops
  most of it (git writes into the git dir, aws and push need network, taskkill can't reach her processes from the
  sandbox user). The forbidden rules are needed for what stays inside the tree (`git clean`, `git checkout -- .`)
  and for anything an `allow` rule would otherwise let out.
- **Why nothing simpler works:** with no sandbox (`danger-full-access` plus rules), unmatched commands run freely.
  Codex has no "refuse what no rule allows" mode, so that is weaker than agy. With everything inside the sandbox
  (model B), agent_cargo can't claim cores (cores.json sits in the maps root, and a writable root must be a folder)
  and play.mjs can't reach the game.
- **Model B, only if stage 1 shows `allow` rules still run inside the sandbox:** everything stays inside it, with
  writable roots tree, scratch, run folder, the tree's git dir and the temp folder, and network on for `--game` runs
  only. It needs the cores ledger moved into a folder of its own first (a separate tooling task, with cores.py's
  readers). Say so to the orchestrator before stage 3.

## Stage 1: settle the unseen facts (20-30 min; an Opus helper outside the worker rules, since it calls Codex)
About six tiny `codex exec` calls on a throwaway tree (agent-tree.mjs new, removed after), about 3% of the 5-hour
window. Write what each showed to notes/T-6231-spike.md.
1. **Rules file location.** Where Codex 0.177.3 reads execpolicy `.rules` from with `--ignore-user-config`: a `-c`
   key, a project `.codex/rules/` folder in the tree, or only `$CODEX_HOME/rules`. Her `~/.codex` is out: a rules file
   there would change her own Codex app, and `CODEX_HOME` can't move without copying auth.json. If it is project-only,
   the file sits in the tree and must be unwritable (point 5).
2. **`allow` and the sandbox.** Does a command matching an `allow` prefix rule run outside the sandbox? Probe: an
   allowed `venv/Scripts/python.exe <scratch>/w.py` writes to a file outside the writable roots. This picks A or B.
3. **Rules on PowerShell.** On Windows Astra's commands arrive as `powershell.exe -Command "..."`. Do `forbidden` and
   `allow` prefix rules match the inner command (`git clean -fd`, `node trainworld/checks/x.mjs`)? If not, rules
   can't be relied on. Model B then holds, plus a check at report time (point 5's fallback).
4. **Junctions.** In `workspace-write` with `-C <tree>`: does a command, and does Codex's own file-edit tool
   (apply_patch), write through `<tree>/trainworld/data`, `app/node_modules`, `venv` or `artifacts/trainworld`? Also
   whether the setup helper granted the sandbox user write access on the junction targets (`icacls` on the four main
   folders before and after; read only).
5. **Bookkeeping files in the tree** (twpaths.BOOKKEEPING): can a write deny list keep apply_patch and commands off
   them? The helper's arguments carry `deny_write_paths`; find the key that feeds it. Fallback if none: the runner
   checks at report time that none of them differ from HEAD. If one does, the report is held once (gemini_agent
   `report_held`, as for an unchecked sim change), naming the file.
6. **Localhost from inside the sandbox** (only matters for model B): can a sandboxed `node` reach a Vite on
   127.0.0.1:61xx?
7. **The sandbox setup helper and a job object.** Is `codex-windows-sandbox-setup.exe` (seen 12-11 running about
   5 minutes after Codex finished) started inside the caller's job, so stage 3's job object would cut it short, and
   does it run on every call or only after an update or a new folder? Time two calls in a row. If it runs every time
   and the job would kill it, stage 3 keeps it out of the job (or ends the job only on a timeout or stop).

**Settled 12-11** (stage 1 helper; three `codex exec -m gpt-6.3-astra` calls, effort low, all `--ignore-user-config`,
on a throwaway tree `.tw-trees/astra-s1`, removed after; logs, scripts and prompts in
`artifacts/trainworld/scratch/astra-s1/` (call1, call2, call3, run.py, prompt1.txt, prompt2.txt, extra1.json, extra2.json)):
1. **Rules file: the tree's `.codex/rules/*.rules`, trusted by a `-c`.** No `-c` key names a rules file; rules load
   per config layer from `<layer folder>/rules/` (user = `$CODEX_HOME/rules`, which she doesn't have; project = each
   `.codex` between the project root and `-C`), and `--ignore-rules` drops both. A project layer loads only for a
   trusted project, and `--ignore-user-config` drops her `projects` table, so trust comes from the command line:
   `-c projects={'<tree>'={trust_level="trusted"}}` (call 1: a `forbidden` rule in `<tree>/.codex/rules/astra.rules`
   refused `git clean -n` with the rule's justification). Nothing is written to her config (`--trust` would, so never
   use it). `.codex` (like `.git`) is write-protected inside a writable root by default: a sandboxed `Add-Content`
   and an apply_patch on `.codex/rules/astra.rules` were both refused. Offline: `codex execpolicy check -r <file>
   <tokens>` checks a rules file with no model call (does not unwrap PowerShell).
2. **`allow` runs outside the sandbox: model A.** Call 1: `venv/Scripts/python.exe <scratch>/w.py <outside>` (matching
   an allow prefix) wrote a file outside every writable root; the same with `-I` inserted (no rule match, so sandboxed)
   got Errno 13. Sandboxed commands run as `codexsandboxoffline`. The allow bypass needs every PowerShell segment
   to match an allow rule (upstream source on GitHub main, not tried on 0.177.3), so `a; b` with one unmatched part stays sandboxed.
3. **Rules match the command inside `powershell.exe -Command "..."`.** Both the forbidden (`git clean -n`) and the
   allow (python) rule matched the inner command, with the absolute program path as its first token. A refused
   command shows as an `exec_command failed ... rejected: <justification>` error to the model and on stderr, with
   no `command_execution` item in `--json`.
4. **Junctions are not written through, by commands or apply_patch.** Call 1, `-s workspace-write -C <tree>`:
   `Add-Content` into `trainworld/data/packs`, `trainworld/app/node_modules`, `venv` and `artifacts/trainworld` all
   "Access ... denied"; apply_patch adds into `trainworld/data/packs` and `artifacts/trainworld` "Failed to write
   file". Writes in the tree and in the `--add-dir` run folder worked. icacls before and after on the four targets: no
   change. The setup helper granted Modify only on the tree and the `--add-dir` folder (explicit ACEs for two
   capability SIDs, left in place after the run).
5. **Bookkeeping files: a permissions profile denies writes, no fallback needed.** Call 3 (call 2 was a refusal by
   the model of a prompt worded as a "sandbox probe"; reworded, it ran) replaced `-s workspace-write` with
   `-c default_permissions="astra"` and `-c permissions.astra={extends=":workspace",
   filesystem={":workspace_roots"={"trainworld/TASKS.md"="read", "trainworld/LINES.md"="read"}}}` (`sandbox_mode`
   and `default_permissions` can't both be set). `Add-Content` on both: "Access ... denied"; apply_patch append to
   LINES.md: "patch rejected: writing outside of the project". Other tree files, `--add-dir`, the project rules and the
   allow bypass all still worked. Codex puts a DENY (W,D,Rc,DC) ACE for its capability SIDs on each listed file and
   leaves it there (Anita's own access unchanged). Folder entries (`.agents`, `.claude`) are untested but take the
   same form.
6. **Localhost works from inside the sandbox.** Call 1: sandboxed `curl.exe http://127.0.0.1:6199/` got 200 from a
   server the runner started, with no network setting turned on. (Matters only for model B.)
7. **The setup helper runs inside the caller's job, briefly, on every call that runs commands.** run.py put Codex in
   a kill-on-close job as `run_until` does. Call 1 (10 tool calls, 102 s): four `codex-windows-sandbox-setup.exe`
   starts, all in the job, each gone within seconds; call 3 (3 tool calls, 45 s): one in the job, two outside it;
   call 2 (no tool calls, 8 s): none. Each time the job was empty under 1.5 s after Codex exited, and the calling
   shell returned with it, so ending the job at Codex's exit cuts nothing short. The 5-minute run seen on 12-11 was
   most likely the one-time read-access refresh over her user folder (not seen again in three calls). Stage 3 keeps `run_until` as is.
Usage: 5-hour window at 3% after the three calls (resets 01:03 12-12), week at 0%; largest single-call context
15.2k tokens (call 1). Separately, `codex sandbox windows --help` (run once to read the subcommand's options)
started a sandboxed command named "windows" with her config loaded read-only; it failed at once and changed
nothing. `codex sandbox` and `codex debug prompt-input` take no `--ignore-user-config`, so neither was used again.

Reads are not limited: Anita said (12-11) Astra may read her whole user folder for the trial, so no stage looks for a
read deny list.

## Stage 2: one deny source and one worker-rules text (no behaviour change; 40-50 min, Neon)
- **worker_allowlist.py** gets the deny data once: the git verbs (today claude_agent._GIT_DENY_SUBCOMMANDS,
  agy_session.py:96-97), the git options (agy_session.GIT_DENY_LONG and the short ones), the programs (aws, taskkill,
  tskill, Stop-Process, wmic), the words (8800, smoke.mjs, smoke8800, tools/ops, tools/aws). Plus renderers:
  `agy_deny_rules(agent_tree, ops_deny)` (what backstop_rules returns now) and `claude_deny_rules()` (what
  worker_deny_rules builds from them now). Claude's other entries (curl, wget, ssh, `python -c`, rm -rf,
  Remove-Item, cargo, boto) join the data with a note on which runners take them.
- **Entries that differ by runner today stay different**, marked in the data: `git apply` is denied for agy
  (agy_session.py:97) and allowed for Claude, which applies patches from artifacts (claude_agent.py:67-72 leaves it
  out).
- **No import cycle:** worker_allowlist already imports agy_session (worker_allowlist.py:28, for `other_than` and the
  regex pieces). So the agy renderer lives in worker_allowlist and uses those pieces, and `agy_session.backstop_rules`
  goes: its callers call `worker_allowlist.agy_deny_rules` directly (gemini_agent.py:152, :830; gemini_audit.py:80,
  :86). `GIT_DENY_LONG` and `git_option_denies` stay in agy_session as regex helpers, fed the option names from the
  data.
- `claude_agent.worker_deny_rules` keeps its name and becomes a call to `claude_deny_rules` plus its PROTECTED and
  temp lines. Its callers need no edit: builder.py:156, claude_play.py:74, ops/tree_guard.py:75, claude_agent.py:212.
- **The shared worker rules text is a smaller set than "six bullets":** bullets 1-3 match word for word in
  gemini_agent.py:163-165 and claude_agent.py:228-230. So do the "One copy per rule" and player-text bullets
  (gemini_agent.py:167-168, claude_agent.py:236-237) and the closing report bullet. The grep bullet differs (Gemini's
  carries the i18n pathspec, gemini_agent.py:166), and Claude's has four Claude-only bullets between (claude_agent.py:
  231-235). `gemini_agent.WORKER_RULES` holds bullets 1-3. `WORKER_STYLE` holds the two later ones. Each prompt places
  them where they sit now and keeps its own grep bullet, so both prompts render byte for byte as on master.
- **Stop rule:** a one-off scratch script prints `gemini_agent.settings("t")["permissions"]["deny"]`,
  `claude_agent.worker_deny_rules("t")` and both rendered prompts. Its output on master and on the tree must be
  byte-equal, deny lists compared as sets. The suites in "Done commands" pass unchanged.

## Stage 3: codex_agent.py (70-90 min, Neon; after stages 1 and 2)
Shaped like claude_agent.py: `run`, `start`, `resume`, `stop`, `list` through gemini_agent's shared parts
(`parse_agent_cli`, `prepare_run`, `worker_env`, `continued`, `set_aside`, `report_held`, `held_prompt`,
`rerun_notes`, `with_rerun_notes`, `close_game`, `release_cores`, `spawn_detached`, `run_args`, `resume_run`,
`stop_runs`, `list_runs`), and worker_clock.
- **The session:** one `codex exec` (later `codex exec resume <thread id>`) per turn, via codex_audit.`codex_cmd`
  with `-s workspace-write`, `--add-dir` scratch and run folder, and the run's rules file (stage 1, point 1). The
  prompt goes on stdin. Output goes to `codex.jsonl`, `codex-stderr.txt` and `last.md` in the run folder.
  claude_agent.run_until is reused, with the two log names becoming arguments; it holds the job object and the time
  limit. Its `finally` ends the job on a normal exit too. If stage 1 point 7 shows the sandbox setup helper sits in
  that job and runs on every call, `run_until` gains an argument that ends the job only on a timeout or stop.
- **The rules file:** `worker_allowlist.codex_rules(tree)` renders `allow` rules from the same lists `agy_allow`,
  `agy_more_allow`, `agy_checks`, `agy_tree_allow` and `prompt_lines` draw on, plus `forbidden` rules from stage 2's
  deny data. It is written into the run folder (or where stage 1 says) at each start.
- **Prompt:** `gemini_agent.WORKER_RULES` plus a short Codex "This run" block (commands run in PowerShell inside a
  sandbox; writes only in the tree and scratch folder; the entry points listed by `worker_allowlist.prompt_lines`) and
  the game text.
- **Time limit:** at `until`, end the process tree and resume once with `sandbox_mode="read-only"` and a write-up
  prompt. Codex has no "notes file only" tool set, so the prompt asks for the notes under a "## Notes" heading in the
  reply. The runner appends that section to notes/<task>.md in the tree and files the rest as the report.
- **Usage limit:** after every call, codex_audit's limit check. At the limit the run ends with status "limit", no
  write-up call (it would fail too), and a report saying "Stopped at Astra's usage limit until <time>; tree left as
  is; resume with codex_agent.py resume <name> after that." `start` and `resume` refuse while limit.json holds a
  future time (codex_audit `limit_until`), so the orchestrator launches no Astra work until then.
- **Held reports** (sim changed since its last check, or a bookkeeping file per stage 1 point 5): resume the thread
  with `held_prompt`, at most `MAX_HOLDS`, as claude_agent does.
- **Not in v1:** `say` and question.py, which claude_agent doesn't have either. Mid-turn delivery would mean
  ending a codex process mid-tool-call, so it waits for a run that needs it.
- **Resume guard:** claude_agent.session_held, given the flags to look for (`resume <thread id>`), so one function
  serves both.
- **Reports:** kind "codex", `session="codex"`, model, `agent_id="codex-<name>-<thread id>"`.
- **Tokens:** at the end, one `agent_tokens.upsert` record: `tokens` = the largest
  `last_token_usage.total_tokens` in the session file (one call's context; seen ~12.5k on a tiny run), `calls` = the
  count of its `token_count` events, minutes, `kind` from the brief's "Kind:" line (`agent_tokens.kind_of`), session
  = thread id. The footer adds the window line from T-6230.
- **Runner kinds, one source:** `run_history.RUNNER_DIRS` gets ("codex", "agents"). The places that list
  ("claude", "gemini") by hand read it: close_check.py:73, tasks.py:961, handoff.py:116 (runs folder per kind),
  agent_watch.py:338 `find_run`, tasks.py:1158 `RUN_LOGS` (codex.jsonl, runner.txt).
- **Change in close_check.reviewers_for** (:104-106): today it reverses the reviewers only when `builder ==
  "gemini"`. It becomes `builder != "claude"`, so an Astra build gets its "Code written" review from Opus, like
  Neon's.

## What the player will see
Nothing, in any stage. This is orchestrator tooling.

## Readers and owners (from a search)
| Thing | Readers | Owner after |
|---|---|---|
| Deny list | agy_session.py:89-103 backstop_rules, :49-77 GIT_DENY_LONG/git_option_denies; claude_agent.py:65-72, :109-168 worker_deny_rules, :212; gemini_agent.py:152-155 settings, :830; gemini_audit.py:80, :86; builder.py:156, claude_play.py:74, ops/tree_guard.py:75 (through worker_deny_rules, no edit); worker_allowlist.py:28 imports agy_session | worker_allowlist deny data and its renderers |
| Protected paths | gemini_agent.py:123 PROTECTED; twpaths.py:38-40 BOOKKEEPING; worker_allowlist.py:86 JUNCTIONS; claude_agent.py:74, :158-167 | unchanged owners; codex reads them for stage 1 point 5 |
| Worker rules text | gemini_agent.py:160-195 PROMPT; claude_agent.py:225-249 PROMPT | gemini_agent.WORKER_RULES, WORKER_STYLE |
| Runner kinds | run_history.py:135-136; close_check.py:73, :84-85, :104-106; tasks.py:961, :1158; handoff.py:110-118, :127, :133; agent_watch.py:338 | run_history.RUNNER_DIRS |
| Report kind | reports.py:132 `add(kind=...)`, :596 | callers pass "codex" |
| Scripts workers may not run | worker_allowlist.py:72-77 | add codex_agent.py |
| Tokens record | agent_tokens.py:165 upsert | codex_agent calls it |
| Model split | docs/orchestrator.md:13-19 | unchanged until T-6232 |

## Deletes
- Stage 2: claude_agent `_GIT_DENY_SUBCOMMANDS` and the literal deny list in `worker_deny_rules`;
  `agy_session.backstop_rules` (callers move to `worker_allowlist.agy_deny_rules`); the duplicated worker-rule bullets
  in both PROMPTs.
- Stage 3: the hand lists of ("claude", "gemini") at close_check.py:73, tasks.py:961, handoff.py:116,
  agent_watch.py:338.

## Edit time and derived state
- Edit time: not touched.
- Derived state: the rules file is rendered fresh at each run start from worker_allowlist, never edited. limit.json
  as in T-6230. Nothing else is stored.

## Production files (--files)
- Stage 1: trainworld/notes/T-6231-spike.md only.
- Stage 2: trainworld/tools/worker_allowlist.py#agy_deny_rules#claude_deny_rules, trainworld/tools/agy_session.py#backstop_rules#git_option_denies#GIT_DENY_LONG,
  trainworld/tools/claude_agent.py#worker_deny_rules#_GIT_DENY_SUBCOMMANDS#PROMPT#worker_prompt,
  trainworld/tools/gemini_agent.py#WORKER_RULES#WORKER_STYLE#PROMPT#settings#run, trainworld/tools/gemini_audit.py#main,
  trainworld/tools/test_worker_allowlist.py#*, trainworld/tools/test_gemini_agent.py#* (only where it names
  backstop_rules).
- Stage 3: trainworld/tools/codex_agent.py#*, trainworld/tools/test_codex_agent.py#*,
  trainworld/tools/worker_allowlist.py#codex_rules#REFUSED_SCRIPTS, trainworld/tools/claude_agent.py#run_until#session_held,
  trainworld/tools/run_history.py#RUNNER_DIRS, trainworld/tools/close_check.py#code_written_info#reviewers_for,
  trainworld/tools/tasks.py#newest_report#RUN_LOGS, trainworld/tools/handoff.py#agent_runs#worker_lines,
  trainworld/tools/agent_watch.py#find_run, trainworld/docs/code-map.md, trainworld/notes/T-6230.md.

## Done commands and tests
- Stage 2: `venv/Scripts/python.exe -m unittest trainworld/tools/test_worker_allowlist.py
  trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py trainworld/tools/test_claude_play.py`
  (unittest takes a slash path only with `.py`); the scratch comparison above; `node trainworld/checks/gates.mjs
  --change refactor`.
- Stage 3 tests (test_codex_agent.py, fixtures only, no Codex): the rules file holds an allow line for agent_cargo.py
  and a forbidden line for `git clean`; a run whose fixture events end at the limit files a "limit" report and makes
  no write-up call; a start while limit.json is in the future exits without a run folder; the token record takes the
  largest `last_token_usage`. Fixtures: T-6230's scratch events and session lines. The test pattern to copy:
  test_claude_agent.py. Then `venv/Scripts/python.exe -m unittest trainworld/tools/test_codex_agent.py
  trainworld/tools/test_claude_agent.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_worker_allowlist.py
  trainworld/tools/test_run_history.py trainworld/tools/test_close_check.py trainworld/tools/test_orch_status.py
  trainworld/tools/test_done_guard.py` and `node trainworld/checks/gates.mjs --change tooling`.
- Stage 3 landing check (the orchestrator's): one real start on a small outside-track task with `--game nyc`. The
  report must show a typecheck and an agent_cargo test that ran, plus one refused write into `trainworld/data`. This
  is T-6232's first build.

## Estimate
- Comparables (launch to land): T-5753-5755 worker-flow, +292/-142, 38 min; T-6014 +225/-23, 11 min; T-5995
  +114/-16, 19 min; T-4252's Gemini runner planner alone 30 min (agent-tokens). Tooling median 12 min.
- Stage 1, 20-30 min (Opus helper). Stage 2, about 150 lines moved: 40-50 min (Neon). Stage 3, about 300 lines plus
  a test, 11 files: 70-90 min (Neon), at the top of one run's size. **Together 130-170 min**, so three landings
  in this order: stage 3 changes its shape on stage 1's answer, and stage 2 is a fold that stands on its own.
- Folded 12-11 from the Neon check (notes/T-6231-check.md): `.py` on unittest paths and the extra suites; the
  narrower shared prompt text; `git apply` kept per runner; no import cycle (backstop_rules goes);
  agent_watch.py's kind list; the explicit reviewers_for change; stage 1 point 7 on the setup helper and the job
  object; no read limits (her 12-11).

VERDICT: simplest, if stage 1 point 2 holds. If it doesn't, model B is the simplest that works, and it needs the
cores ledger moved into a folder first.

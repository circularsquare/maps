# T-8036 plan: one worker lifecycle where three are copied

**Not to be built as written (Anita, 12-27 14:25): claude_agent.py stays, "in case we want to use it in the future".**

**Agreed (orchestrator, 12-27), with the check's fixes (T-8036-check.md, simplest, PASS WITH FIXES); these win over the text below.** Not started before Anita's yes on removing the fallback runner, and after T-8038. **Landing 2 is dropped**: about 70 lines against the risk of losing a report. Into landing 1 go its three small parts: `state, say` in codex_agent.py's `runner_report` call, run folders named to the second in gemini_agent.py, and `migrate_count` with the `messages_delivered` fallback gone. Also in landing 1: close_check.py leaves `claude` out of the kinds it resumes (test_close_check.py's claude case goes); handoff.py's heading for agent runs names gemini_agent.py and codex_agent.py. The comparison script also covers `worker_hooks()`, `DISALLOWED_TOOLS`, `SYSTEM_PROMPT` and `worker_allowlist.verdict()`, and keeps its temp root in the worker's scratch folder. The task closes with landing 1.


Read 12-27 on master (a31679455). The agent-tool unit tests were run on master; nothing else was. Paths without a folder are in `trainworld/tools/`.

**Two landings.** Landing 1 deletes the Claude runner, which nothing uses since 12-22, and a question round that ended the same day. It gives about
480 of the roughly 550 production lines. Landing 2 gives the two runners left one shared start and one shared end.
**Not planned: moving the shared functions to `worker_runner.py`.** It removes no lines, and every test patch aimed at the old module would stop
patching without failing. The task's Goal asks for it, so the Goal needs rewording: "the copied run() lifecycles are gone".

## Rule
A worker run is opened, resumed and closed by one piece of code. A backend holds only what its program needs: the command, the turn loop, the write-up.

Nothing simpler: one loop for all backends doesn't fit. agy is one live process that is interrupted mid-turn. Codex is one process per
turn, and its messages arrive through a hook. The loop is theirs, the two ends are not.

## What is true today
| Claim in the finding | Checked |
|---|---|
| Three copied lifecycles of 182, 201 and 250 lines | True for the start and the end of `run()`. The middle is alike only in Claude and Codex |
| `codex_agent.py` leaving out `state, say` is a live silent bug | **Wrong.** Both are read only for a diagnosis. `codex_agent.main` passes `diagnosis_models=()`, so `--diagnosis` is refused, and 0 of 674 Codex runs have one. No separate fix first: landing 2 removes the difference |
| `gemini_agent.py` is imported by 17 files | 5 production files (builder, claude_agent, codex_agent, handoff, worker_allowlist) and 14 test files |
| 260 to 320 lines removed | More, by deleting instead of unifying |

**Is claude_agent.py used?** `launches.jsonl` doesn't name the tool, so this is from the run folders (`artifacts/trainworld/*/agents/*/state.json`).
- Since 12-13: Gemini 413 runs, Codex 620, Claude 10. The last Claude run ended 12-22. Since 12-22, `builder.py` made 387 runs.
- The 12-22 runs were there for medium effort (that night's handoff says so). 7dc3d3178 then made `builder.py` print the effort for the Agent call.
- `brief.py` starts Claude work through `builder.py` only, and `docs/orchestrator/agents.md` gives `builder.py` for an Opus diagnosis.
- Its **rules half is used on every builder call**: `worker_allow_rules`, `worker_deny_rules`, `worker_prompt`, `DISALLOWED_TOOLS`, `SYSTEM_PROMPT`. It stays, in place, untouched.
- What is lost: a Claude worker that outlives its session, or that a Gemini orchestrator can start. The 12-09 commit calls it "the fallback (her 12-09)". Tell Anita in one line.

**The permissions question** ("were there permissions you lacked", first 3 runs of each kind, her 11-25) has been asked 3 times for all three kinds
(`notes/agent-rounds.json`), so `permissions_due` is always false and none of that code runs again.

**On purpose, stays different**: how messages and the time warning arrive; Codex's usage limit (status "limit", exit 3), sandbox variable, rules
file and token record; its read-only write-up whose notes the runner appends (agy's writes them itself); the prompts; exit codes.

**Drift**
- A direct `gemini_agent.py run` names its folder to the minute, all other starts to the second, so two in one minute share a folder. Landing 2 uses seconds (`agent_watch.find_run` reads both).
- Gemini's footer counts the copied game JSON files as changed, Codex's leaves them out. Landing 2 uses Codex's count, so that number can drop.
- Past the time limit with an unread message, a finished Claude report is kept, a Codex or Gemini one is written up again. It goes with the Claude runner.

## Landing 1: delete the Claude runner and the finished question round
1. `claude_agent.py` keeps the rules half named above with what it reads (`_GIT_READ_SUBCOMMANDS`, `INSPECT_TOOLS`, `_claude_abs_path`, `_tree_name`, `MARK`, `PROMPT`) and a
   short docstring saying it is the rules of a tw-builder. The file name stays: builder, tree_guard and worker_allowlist import it.
2. `run_until`, `_strip_marker`, `_changed_file_count` and `session_held` move to `codex_agent.py`, their only caller. `session_held` loses its `flags`
   argument and matches the bare id, as Codex calls it today.
3. `worker_settings` goes. `worker_allowlist.verdict` and the tests call the allow and deny functions. `worker_hooks` loses its `run_dir` half and stays only for
   `claude_play.py`; whichever of this and T-7904 lands second deletes it with its two tests.
4. The permissions round goes from both runners and `worker_messages.py`. In `codex_agent.py` the `_read_only_turn` helper stays for the write-up.
   `--trial` stays (it still marks the report), with its help text corrected.
5. `handoff.worker_lines`: the "N more" line names the tools of the runs it left out, not every kind. Text otherwise unchanged. `RUNNER_DIRS` keeps "claude":
   602 old runs count in the history.
6. Docs: the `claude_agent.py` lines in `docs/orchestrator/agents.md` (PATH, say, resume), `docs/code-map.md`, and `agent-rounds.json` in `docs/orchestrator/landing.md`. Docstrings that
   call it a runner: builder, question, run_history, handoff, tree_guard, worker_allowlist. Only docstrings in the last two.

**By the orchestrator at landing**, since workers can't write there: `claude_agent` in the start pattern and allowlist of `.agents/hooks/orchestrator_agy.py`, `agent-rounds.json` in
`notes/handoff.md`, and the untracked file itself. Check first that `claude_agent.py list` shows nothing running (now: one dead record from 12-03).

## Landing 2: one start and one end
1. In `gemini_agent.py`, `begin_run`: folder, state.json, resume (`continued`, `set_aside`), runner.txt and `say`. The caller gives the names to set aside and its own state fields.
2. `finish_run`: close the game, release cores, `changed`, `runner_report`, report.md, the inbox record, the final state, announce, close the log, in today's order.
   The caller gives the kind, conversation id, description, footer (built after `changed` is known) and extra state. Codex cleans its rules file before it and records tokens where it does now.
3. `runner_report` takes `state` and `say` always, no defaults.
4. Both `run()` functions keep their own middle, unchanged. `summary` uses the shared file count. `codex_agent.py`'s own `MARK` and `trees_dir` go.
5. `migrate_count` and the old `messages_delivered` count go: no run that ended after 12-15 has the field.

## Readers
| What | Read by | Owner after |
|---|---|---|
| rules half of claude_agent | builder.py:174, 180, 181, 554; ops/tree_guard.py:73; worker_allowlist.py:804, 916; claude_play.py:74, 86; test_builder.py:232, 542 | claude_agent.py |
| `run_until`, `_strip_marker`, `_changed_file_count`, `session_held` | codex_agent.py:166, 187, 376, 517; claude_agent.py itself; test_claude_agent.py:143; test_codex_agent.py:250, 293, 364, 425, 475, 508 | codex_agent.py |
| `worker_settings` | worker_allowlist.py:916; test_worker_allowlist.py:127, 174, 279, 390; test_claude_agent.py | gone |
| permissions round | gemini_agent.py:963; codex_agent.py:436; claude_agent.py:529; test_worker_messages.py:36; test_codex_agent.py:71, 266; test_gemini_agent.py:1044 | gone |
| `<kind>_agent.py run <name>` command line | handoff.py:137 | unchanged |
| state.json, by kind folder | run_history.py:138; handoff.py:125; agent_watch.py:342; tasks.py:1331; board/build.py:262, 525, 671; board/watch.py:275; worker_messages.say_cmd | unchanged |
| `runner_report` | gemini_agent.py:985; codex_agent.py:471; test_gemini_agent.py:451; test_reports_asks.py:168 | `finish_run` |
| `migrate_count`, `messages_delivered` | gemini_agent.py:832; worker_messages.py:168; test_worker_messages.py:173 | gone |

## Deletes
- Landing 1: `claude_agent.py`'s run, start, resume, stop, main, dry run, command builder, write-up, result parsing and `--account`; the permissions round; the tests of both.
- Landing 2: Codex's copy of the start and end of `run()`, `migrate_count`, the `messages_delivered` fallback.
- No forwarding names are left in either file.

## Permission rules: where each lives, and the proof
| Backend | Rules | Reach the worker through |
|---|---|---|
| Gemini | `gemini_agent.settings`, `scribe_settings`, `PROTECTED`; `worker_allowlist.agy_*`; `agy_session.read_rules`; `git_rm_guard` | settings.json of the run, `--agent` and `--settings` |
| Codex | `worker_allowlist.codex_rules`, `sandbox_roots`; `twpaths.BOOKKEEPING`; the flags in `codex_audit.codex_cmd` | `.codex/rules/astra.rules`, the command line |
| Builder | the rules half of claude_agent; `worker_allowlist.claude_refusal`, `claude_rules_refusal`; `ops/tree_guard.py` | `builder.py hook` |
| All | `gemini_agent.worker_env` (the write guard's variables) | the environment |

`compare.py` in the scratch folder loads the tools from master and from the tree, each in its own process, and writes one JSON per side:
- Gemini settings for a tree, with and without diagnosis, the scribe's settings, and the agy command line fresh and resumed.
- The Codex command line fresh, resumed and read-only, and the rules file.
- The builder's allow list, deny list and prompt; the Gemini and Codex prompts; `worker_env`; `run_args` for start and resume.

Only the pid and the checkout's own path are normalized. The two files must be equal, in both landings. Any difference stops the landing.

## Workers already running
- A running runner has its code in memory. It loads later only `tasks`, `close_check`, `actions`, `inbox` and `cores`, which neither landing changes.
- What runs fresh against an old run is `say`, `resume`, `list`, `stop`, `handoff.py status` and Codex's hook (`worker_messages.py hook <run folder>`). They
  read state.json, messages.jsonl, delivered.json, question.json and reply.json. No field or file name changes, and the hook's command line stays.
- **Shown without a worker**: `compare.py` copies the state.json of the newest finished Gemini and Codex run into a test root, then runs `resume` with
  `spawn_detached` patched, `list`, and `say` with the run marked alive, on both sides. Same spawned command, same text, same files.
- **Landing 2 also** runs `run()` of both backends on both sides with the worker program faked, as the unit tests do: done, held twice, timed out, failed, resumed, and Codex's limit. Compare
  state.json, the inbox record, report.md, steps.txt, runner.txt and the announce text, times and pids normalized. The two drift fixes above are the only differences allowed.
- **One real trial per backend, by the orchestrator, landing 2, before it lands**: start a small worker with master's copy in a new tree (Helium with `--trial`; Astra at low
  effort), brief "run git status, ask one question with question.py, report". Answer it with the tree's copy (`.tw-trees/<tree>/trainworld/tools/<x>_agent.py say`), let it report, then `resume --note` with the tree's
  copy and let it report again. The tools use the main folders from any checkout. Landing 1 needs no trial if the comparison is equal.

## Traps
- `test_claude_agent.py` holds tests that aren't about Claude: the detached grandchild, the report gate, Gemini's resume, the resumed record's hours, notes on resume.
  They move to `test_codex_agent.py` or `test_gemini_agent.py`, asserts unchanged. The lockdown tests stay, reading the allow and deny lists directly.
- A patch must name the module that looks the function up. After the move, `mock.patch.object(claude_agent, "run_until")` has to fail, not pass quietly: no alias.
- `finish_run` runs in `finally`. A failure before `prepare_run` ends must still report with `changed` as an empty list, as now.
- `worker_allowlist.py` line 85 forbids workers to run `claude_agent.py`. Leave it: that list doesn't change here.
- If the builder hook loads a file in the second the landing writes it, it refuses that one call and says to retry. That is today's behaviour for any landing.

## Proof
- Unit tests, each `venv/Scripts/python.exe -m unittest trainworld/tools/<file>`: the files below plus test_brief, test_close_check, test_cores, test_inbox, test_orch_status, test_claude_play, and
  `trainworld/board/test_build_live.py`. About 3 minutes in all. On master today all pass except `test_git_rm_guard.py`, where 2 of 6 fail (no `testroot.make` in setUp). Landing 1 adds that one line.
- `compare.py`: equal. `node trainworld/checks/gates.mjs` and ruff on the changed files.
- No game run, no benchmark. What the player will see: nothing, so no changelog item. Not asked for: nothing. Edit time and derived state: none. Track rule rows: 0 added, 0 removed. Goals: none touched.

## Production files
trainworld/tools/claude_agent.py
trainworld/tools/codex_agent.py
trainworld/tools/gemini_agent.py
trainworld/tools/worker_messages.py
trainworld/tools/worker_allowlist.py
trainworld/tools/handoff.py
trainworld/tools/builder.py
trainworld/tools/question.py
trainworld/tools/run_history.py
trainworld/tools/ops/tree_guard.py
trainworld/docs/orchestrator/agents.md
trainworld/docs/orchestrator/landing.md
trainworld/docs/code-map.md

## Test files
test_claude_agent.py, test_codex_agent.py, test_gemini_agent.py, test_worker_messages.py, test_worker_allowlist.py, test_builder.py, test_git_rm_guard.py, test_reports_asks.py.
Landing 2 touches only `gemini_agent.py`, `codex_agent.py`, `worker_messages.py` and their tests: file it as its own task.

## Size
| Landing | Production lines | Test lines | Model | Minutes |
|---|---|---|---|---|
| 1 | about -480 | about -300 | Astra | 35 |
| 2 | about -70 | about 0 | Opus builder, because a wrong end of run loses a report quietly | 45, plus 10 of trials |

Line counts are estimates from the function sizes. Similar runner tasks (T-6586, T-6589, T-7083) took 2 to 7 minutes of coding each, so the minutes are mostly comparison and tests.
Landing 1 starts after T-8038 lands (it changes `agy_session.py` and `question.py`). Landing 2 starts after landing 1. If only one is built, build 1.

VERDICT: simplest

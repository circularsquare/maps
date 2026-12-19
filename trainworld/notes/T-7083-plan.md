# T-7083 plan: workers' done reports pass the close check first

Revised 12-18 after Neon's plan check (notes/T-7083-check.md), all five findings checked against the code and taken:
the Fate test moves into `report_held` before the marker; `fake_held` gains `**_kw`; the `-after.patch` gets `-draft`;
`fate_of` returns the line number; board/build.py is listed as a reader (no change).

Written 12-18 against master 51751e0f1 by planner p7083. Nothing here was run except one allowlist query (below).
Her yes and the points to settle: notes/T-7083.md.

## Simplest model and invariant
- **Invariant: a worker run's `Fate: done` report reaches the inbox only after one close check of that report and that
  tree has run, by the other model than the builder.** Once per run folder; the landing's close check is unchanged.
- **The runner runs it, not the worker.** All four report paths already pass one gate, `gemini_agent.report_held`, which
  holds a report and sends the worker a "not taken yet" prompt (gemini turn_end, claude_agent, codex_agent, builder.py's
  SubagentHandback hook). The close check becomes its second step, after the sim compile check. No new command, no new
  allowlist rule, no new stored state beyond one marker file in the run folder.
- **Why not the worker running `close_check.py` itself** (the shape in notes/T-7083.md):
  - it cannot work in a worker run: `close_check.main` calls `twpaths.main()`, which raises Refused in a worker run, and it
    writes under `artifacts/trainworld/gemini` and `review`, outside the write guard (`twpaths.writable`);
  - its children `gemini_audit.py` and `claude_audit.py` are REFUSED_SCRIPTS for workers, and an agy or claude session
    started from inside a worker's sandbox is a second, unreviewed permission surface;
  - a worker that runs the check when it likes can run it again and again and tune to its wording. The runner runs it
    once, at the moment of the report, and only the verdict line goes back.
- **Nothing simpler:** the landing check alone is what refuses today (4 of 8 on 12-18). A brief line asking workers to
  self-review is a written rule with nothing that fails when skipped (CLAUDE.md "A new rule pays its way").

## Points notes/T-7083.md asked the plan to settle
- **Cost:** one reviewer call per run folder, only on a draft that says `Fate: done`; typically 2-5 min, capped by
  close_check's own 10 min `TIMEOUT`. Only the first reviewer is asked: if it fails, no hold, the runner logs why, and
  the landing check covers it. A resume reuses its run folder, so it is not checked again.
- **Which model:** `close_check.reviewers_for(kind, True)` with the runner's own kind: Opus for a Neon build, Neon for
  Astra, Claude workers and builders. Same rule as a landing after a "Code written" review.
- **The worker allowlist rule:** no allow rule is added. Today the list allows a worker to start close_check.py (checked:
  `worker_allowlist.py "venv/Scripts/python.exe trainworld/tools/close_check.py T-7083 --tree .tw-trees/t7083" --tree t7083`
  prints `gemini: allowed, claude: allowed`), and the run would fail on the Refused above. The change adds it to
  REFUSED_SCRIPTS. Wording for the review (agents.md "Worker permissions": Neon or Opus checks it before it goes in):
  > close_check.py joins REFUSED_SCRIPTS: it starts Neon or Opus and writes under artifacts/trainworld; the runner's report gate runs it for the worker.
- **It reads the draft:** the runner writes the reply it is about to take to `<run folder>/report-draft.md` and passes it
  with `--draft`; the brief names it as the newest worker report, with no later reports.
- **No tuning to the checker:** the worker gets only the verdict's one `not done:` line, never the reviewer's file, inside
  the existing held prompt, with this text (draft; not player text):
  > The close check on your draft says: <line>. If the plan covers it, fix it the way the plan says. If the plan doesn't settle it, ask (question.py) or say so in your report; don't change the code to match the check's words where they differ from the plan. If you think the check is wrong, say why in your report. It runs once; your next report goes to the orchestrator.

## Changes
- **tools/close_check.py**
  - `main`: `--draft <file>` and `--builder gemini|claude|codex`, both or neither.
  - `check` (new `draft`, `builder` args): when the draft's Fate is not `done`, return 0 "Close check: not run (Fate is
    not done)." without calling anyone (a guard for the CLI; the runner never gets this far, see `report_held`).
    Otherwise every file it writes gets `-draft`: the patch, the brief, the `-after.patch` of a "Code written" commit,
    and `review/close-check-<id>-<date>-draft.md`, so the landing's own files are never overwritten; reviewer order is
    `reviewers_for(builder, True)[:1]`; `--rest`, `--goal-ok` and `--skip` are refused with `--draft`. Exit 0 done, 1 not
    done (message: `<id>: the close check (<who>) on the draft says <line>`), 2 reviewer failed.
  - `write_brief` (new `draft`): the "Newest worker report" line names the draft file and later reports are dropped.
    The "Code written" question (the 4-of-8 cause) applies unchanged through `code_written_info`.
- **tools/tasks.py:** `fate_of(text)` (new): `(line number, bare line)` of the last `fate:` line, or None (open_work's
  refusal quotes the report line number). `open_work` uses it instead of its inline loop; `report_held` and
  close_check's draft guard are the other readers, so the Fate line has one owner.
- **tools/gemini_agent.py**
  - `report_held(tree, say, state=None, text=None, run_dir=None, kind=None)`: after the existing gates pass, if `text`
    and `run_dir` are given, `tasks.fate_of(text)` says `done`, not a diagnosis, and `<run_dir>/close-check-draft.txt`
    does not exist: write the draft, run
    close_check.py `--draft --builder kind` for each id in `state["task"]` (comma list; stop at the first not done) as
    a subprocess with an 11 min timeout, write the printed line to the marker, and return the held text above on exit 1.
    Exit 0, 2, a timeout or an OSError: no hold, `say` the line.
  - The Fate test comes first so that a "Code written" stop or a `Fate: left` report starts no subprocess and writes no
    marker. A resume and a builder's SendMessage reuse the run folder, so a marker written on such a report would skip
    the later `Fate: done` report: the post-review case this task is for (plan check, notes/T-7083-check.md).
  - `turn_end`: pass `reply`, `run_dir`, `"gemini"`. `runner_report` (timeout path, diagnosis only) is unchanged.
- **tools/claude_agent.py `run`:** pass `text`, `run_dir`, `"claude"`.
- **tools/codex_agent.py `run`:** pass `state`, `text`, `run_dir`, `"codex"` (it passes no state today).
- **tools/builder.py `judge`:** pass `ti.get("message")`, `run`, `"claude"`. Docstring line on SubagentHandback holds.
- **tools/worker_allowlist.py:** `"close_check.py"` added to `REFUSED_SCRIPTS`.
- **.claude/agents/tw-builder.md:** hook `timeout: 120` becomes 720, so a builder's handback hook can wait out the
  check. Workers can't write `.claude`, so the orchestrator makes this one-line edit at landing.
- **Docs:** docs/orchestrator/landing.md "The close check" gains one sentence: a worker's `Fate: done` report has had one
  draft check by its runner, and the landing's check is still the real one. docs/code-map.md's close_check line: same.
  claude_agent.py's docstring line on held reports (T-5755) names the second gate.

## Readers, from a search
- **`report_held`:** gemini_agent.py:587 (runner_report), :685 (turn_end); claude_agent.py:488; codex_agent.py:398;
  builder.py:422. Tests: test_gemini_agent.py:78, :93, :114, :134, :168, :191, :332-343; test_claude_agent.py:158, :332,
  :437; test_codex_agent.py:247, :292, :360; test_builder.py:253, :263, :265, :478. Owner: gemini_agent.py. The
  `return_value` mocks take any arguments. One side_effect stand-in does not: `fake_held(_tree, _say, _state=None)`
  at test_gemini_agent.py:105 raises TypeError once `turn_end` passes the new keywords, so it gains `**_kw`. The other
  side_effect at :134 is a list, which takes any arguments.
- **`MAX_HOLDS`:** gemini_agent.py:599, :690, :848; claude_agent.py:492; codex_agent.py:402; builder.py:427. Unchanged: a
  close-check hold counts as one hold. A close-check hold then a compile hold ends the run with `held_stop_report` (the
  report still arrives, marked held). Accepted: the worker runs agent_cargo test after a sim fix anyway.
- **`close_check.check` / CLI:** agent-tree.mjs:1514-1519 `closeCheckArgs` (landing; passes no new flag, so unchanged);
  test_close_check.py:77. **`write_brief`:** close_check.py:271 only. **`reviewers_for`:** close_check.py:275;
  test_close_check.py:218-220; test_codex_agent.py:487-490. Owner: close_check.py.
- **The Fate line:** tasks.py:1211-1216 (`open_work`), brief.py:444 (the instruction). Owner: tasks.py.
- **`REFUSED_SCRIPTS`:** worker_allowlist.py:80-85 and its renderers (`py_runs` callers); test_worker_allowlist.py.
- **Live close_check.py processes:** board/build.py:333-358 `_review_items` shows each as "close check" under review
  for its task (it finds the task from `--tree` or the id). A draft check shows there while it runs, and that is true
  of what is happening. No change.

## Deletes
- The inline Fate loop in `tasks.open_work`, replaced by `fate_of`. Nothing else goes.

## What the player will see
Nothing. This changes how agents report, not the game. No player text, no changelog item.

## Not asked for
- None.

## Goals
No GOALS.md goal is touched (all are about the game). No track rule rows added or removed.

## Edit time and derived state
- **Edit time:** not the game's; no scan, cache or per-edit work. Each `Fate: done` run gets one 2-10 min wait before its
  report lands.
- **Derived state:** one marker file per run folder (`close-check-draft.txt`), written once and never refreshed. It is the
  record that the check ran, not a copy of anything.

## Tests (what each must show)
- test_close_check.py: a draft with `Fate: left` calls no reviewer; a `Fate: done` draft is named as the newest report
  and every file written ends in `-draft`, the `-after.patch` of a "Code written" commit included (the fixture at
  test_close_check.py:281 has one); only one reviewer is asked, Opus first for `--builder gemini`; a failing reviewer exits 2.
- test_gemini_agent.py: `report_held` with text and run_dir holds once on a fake not-done close_check, writes the
  marker, and returns None the second time; exit 2 and a timeout hold nothing; a diagnosis state skips it; a
  `Fate: left` text and then a `Fate: done` text in the same run folder: the first starts nothing and writes no
  marker, the second is checked. `fake_held` (:105) takes `**_kw`.
- test_worker_allowlist.py: the close_check.py command above is refused for both runners.
- test_done_guard.py or test_close_check.py: `open_work` still reads `Fate: left` and `**Fate:** done` (the existing
  cases at test_done_guard.py:106-176 must pass unchanged).

## Done command
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_close_check.py trainworld/tools/test_gemini_agent.py trainworld/tools/test_claude_agent.py trainworld/tools/test_codex_agent.py trainworld/tools/test_builder.py trainworld/tools/test_worker_allowlist.py trainworld/tools/test_done_guard.py`
- `ruff check trainworld/tools`
- `node trainworld/checks/gates.mjs --change tooling`
- Budget row: none of the game rows; no game run, no benchmarks. The fixtures are the fake reviewers and test roots
  already in test_close_check.py (`answering`) and test_gemini_agent.py.

## Production files
- trainworld/tools/close_check.py#main#check#write_brief
- trainworld/tools/tasks.py#open_work#fate_of
- trainworld/tools/gemini_agent.py#report_held#turn_end
- trainworld/tools/claude_agent.py#run
- trainworld/tools/codex_agent.py#run
- trainworld/tools/builder.py#judge
- trainworld/tools/worker_allowlist.py#REFUSED_SCRIPTS
- Tests: test_close_check.py, test_gemini_agent.py, test_worker_allowlist.py
- Docs: docs/orchestrator/landing.md, docs/code-map.md
- Orchestrator's own edit at landing: .claude/agents/tw-builder.md (hook timeout)

## Estimate and builder
- About 130 lines added, 15 removed. Similar landed tooling on the same files: T-6707 (close_check, +41/-28, 36 min
  launch to landing), T-6643 (+89/-5, 50 min), T-6602 (+230/-34, Astra). Tooling agents median 6 min per session
  (`agent_tokens.py stats`), and these runs took several sessions.
- **35-45 minutes of one agent, Astra** (the recent close_check and runner work was Astra's). The plan check and the
  allowlist review go to Neon.
- The builder's own report is checked by the runner code it is editing only after landing, so its first report passes
  through the old gate.

VERDICT: simplest

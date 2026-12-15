VERDICT: simplest
Single owner for the plan path (`tasks.plan_path`) and one writer/committer (`tasks.add_plan_call`), called directly from the shared `say` entry ([worker_messages.py:290](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_messages.py#L290)) and shared `resume` entry ([gemini_agent.py:962](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L962)). No hook, second copy, or landing-time reconciliation.

2. edit time ok
Orchestrator Python tooling only; touches no game, sim, or app code.

3. derived state: none
The plan file on master is the single record, written and committed once at the moment `say` or `resume --note` runs.

4. visible: as asked
Nothing visible to players; orchestrator tooling only.

4b. limits: ok
No fixed speed or memory stop rules; no penalties, rules, or test limits removed.

5. gaps:
- **`resume --note` (settled at [T-6643-plan.md:96](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6643-plan.md#L96)) is omitted from the plan body, Production files, Readers, and Tests:**
  - Add `trainworld/tools/gemini_agent.py` (`resume_run`, [gemini_agent.py:962-986](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L962-L986), shared by [gemini_agent.py:990](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L990), [codex_agent.py:522](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L522), and [claude_agent.py:615](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L615)) to `Production files` and `Readers`.
  - Specify in `Changes` whether `resume --note` writes on *every* `--note` or only when a question went unanswered (`questions[-1].get("reply") in (None, "none")`; note `continued` drops `"questions"` on resume, [test_gemini_agent.py:579-580](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L579-L580), and `resume --note` is also used for routine notes like `"--list is allowed now"` in [test_claude_agent.py:242](file:///C:/Users/anita/projects/maps/trainworld/tools/test_claude_agent.py#L242)), its line wording and commit message, its [agents.md:27](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/agents.md#L27)/[:80](file:///C:/Users/anita/projects/maps/trainworld/docs/orchestrator/agents.md#L80) wording, and a unit test for it (plus `trainworld/tools/test_codex_agent.py` in the done command; both `python -m unittest` and `gates.mjs` are allowed for Astra per [worker_allowlist.py:64-65](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L64-L65)).
- **Existing tests in `test_claude_agent.py` DO carry `task: "T-1"`:** [T-6643-plan.md:49-50](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6643-plan.md#L49-L50) says none of the existing `say` tests carry `task`, but `ResumeTests.setUp` ([test_claude_agent.py:223](file:///C:/Users/anita/projects/maps/trainworld/tools/test_claude_agent.py#L223)) sets `"task": "T-1"`, so `say("PEAR")` at [:352](file:///C:/Users/anita/projects/maps/trainworld/tools/test_claude_agent.py#L352) and the resume tests at [:242](file:///C:/Users/anita/projects/maps/trainworld/tools/test_claude_agent.py#L242), [:259](file:///C:/Users/anita/projects/maps/trainworld/tools/test_claude_agent.py#L259) will all call `tasks.add_plan_call` on a non-git `testroot.make` directory. Ensure `add_plan_call` treats non-git (`rev-parse` non-zero, like [tasks.py:443-448](file:///C:/Users/anita/projects/maps/trainworld/tools/tasks.py#L443-L448)) as write-only/no-commit without raising, and have the new git-init test set repo-local `user.name`/`user.email` (as [test_close_check.py:61](file:///C:/Users/anita/projects/maps/trainworld/tools/test_close_check.py#L61) does).
- **Signature & lock detail for `add_plan_call`:** pass the commit message explicitly (`add_plan_call(r, tid, line, msg)`) since [T-6643-plan.md:24](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6643-plan.md#L24) omits `msg`/worker/question from the parameters while [:27-28](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6643-plan.md#L27-L28) needs them, and share the `index.lock` retry with `git add` as well as `git commit`.
- **Path shape in `close_check.py`:** [close_check.py:150-156](file:///C:/Users/anita/projects/maps/trainworld/tools/close_check.py#L150-L156) keeps relative paths in `plan_names` to subtract from `names` before joining with `r.root`; build `plan_files` from `tasks.plan_path(r, tid)` (plus any extra `-plan.md` from `notes`, deduplicated) while still stripping `-plan.md` entries from `names`.

6. No `{goal:...}` tag on `T-6643` ([TASKS.md:1051](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1051)).
goals: none further away

CHECK: PASS WITH FIXES

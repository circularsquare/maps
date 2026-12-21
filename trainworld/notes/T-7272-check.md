VERDICT: simplest
1. One table in `checks/landing-checks.mjs` owns both the landing's checks ([agent-tree.mjs:680-716](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L680-L716), [agent-tree.mjs:992-1009](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L992-L1009), [agent-tree.mjs:1102-1108](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1102-L1108)) and the worker's closing steps ([brief.py:353-358](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L353-L358), [gemini_agent.py:541-543](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L541-L543)), eliminating the duplicated hand-written lists and shortening `agent-tree.mjs` (currently 1,999/2,000 lines). Folding T-7274 into row 1 avoids editing `quickChecks` twice and makes every landing check run the tree's own script.

2. edit time ok
Tooling and checks only; no game, app, or sim code is touched.

3. derived state: none
The check rows are computed from the tree's git diff and task notes on each call; nothing is stored.

4. visible: as asked
Tooling only; no player-visible change, string, or changelog item ([T-7272-plan.md:98-99](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7272-plan.md#L98-L99)).

4b. limits: ok
Both stop rules are pass/fail ([T-7272-plan.md:137-139](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7272-plan.md#L137-L139)), no fixed speed/memory numbers are used, no penalties/rules/test limits are removed, and `docs/track-rules.md` is untouched.

5. gaps: four small implementation fixes (readers table verified against master for `quickChecks`, `rustStep`, `touchesSim`, `previewHeldSaves`, `sourceGates`, `gate_line`, `CHANGES`, `resume_prompt`, `resume_run`, and `brief.py --change`; done command is complete, no new off-by-default setting, no edit pricing):
- **Existing agent resume tests will fail on `closing_lines`:** [test_claude_agent.py:220](file:///C:/Users/anita/projects/maps/trainworld/tools/test_claude_agent.py#L220) (`ResumeTests.setUp`) creates an empty `.git` directory (not a real git repo) and calls `resume_run` (`:245`, `:257`, `:274`) and `resume_prompt` (`:337`); [test_codex_agent.py:54-66](file:///C:/Users/anita/projects/maps/trainworld/tools/test_codex_agent.py#L54-L66) (`_make_fake_tree`) creates a git repo on `tw/demo` with no `master` branch and calls `resume_prompt` (`:255`). Because `closing_lines` exits on error with no fallback ([T-7272-plan.md:49](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7272-plan.md#L49)), mock `brief.closing_lines` in those resume tests (or add a `master` branch in `_make_fake_tree`) and include both files in the tests list.
- **`brief.py` script and tree lookup under `testroot.make(self)`:** resolve `landing-checks.mjs` via `os.path.join(HERE, "..", "checks", "landing-checks.mjs")` (matching `overlap.mjs` at [brief.py:463](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L463)) and `tree_dir` via `twpaths.maps() / ".tw-trees" / a.tree` (matching [brief.py:362](file:///C:/Users/anita/projects/maps/trainworld/tools/brief.py#L362)), not `twpaths.main()`, since [test_brief.py:48](file:///C:/Users/anita/projects/maps/trainworld/tools/test_brief.py#L48) patches `twpaths.main()` to a temp root that has no `checks/` folder.
- **Diagnosis guard in `resume_run`:** skip printing `closing_lines` in [gemini_agent.py:1055-1084](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L1055-L1084) when `"diagnosis" in r`, matching `resume_prompt` ([T-7272-plan.md:54](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7272-plan.md#L54)).
- **Two CLI details:** in [gates.mjs:273](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L273), pass `--into`'s ref to `changedFiles(dir, into)` as well as `sourceGates(...)`; in `landing-checks.mjs`, give the non-applying `ruff` row real paths (e.g. `trainworld/pipeline trainworld/tools`) instead of `<those files>` so `test_worker_allowlist.py`'s missing-tree check ([T-7272-plan.md:132](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7272-plan.md#L132)) passes `ruff_check_form` ([worker_allowlist.py:194-196](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L194-L196)).

6. goals: none further away
Neither [TASKS.md:1165](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1165) (`T-7272`) nor [TASKS.md:1171](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1171) (`T-7274`) has a `{goal:...}` tag, and the change is tooling-only with no effect on any goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md).

CHECK: PASS WITH FIXES

VERDICT: simplest
Reuses [worker_messages.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_messages.py) (`hook`, `pump_question`, `deliver`, `say_cmd`, and T-6587's `footer_parts`) directly from [claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py) via a single `PostToolUse` command hook, with `run_dir=None` keeping [builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py), [claude_play.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_play.py), and wrap-up untouched. No duplicate delivery or question code.

2. edit time ok
Agent tooling only (`trainworld/tools/` and `trainworld/docs/`); no game, sim, or app code changes.

3. derived state: none
Delivery count stays in `delivered.json` (written only by `worker_messages.deliver` / `pump_question` / `hook`), and `state["hook"] = True` is a one-time capability mark set at run/resume start as in [codex_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/codex_agent.py#L287).

4. visible: as asked
No game change, no player text, no changelog item.

4b. limits: ok
No fixed speed/memory stop rule and no penalty, rule, or test limit removed. `BASH_MAX_TIMEOUT_MS` raises only the Bash tool call cap so `question.py`'s 15-minute wait ([question.py](file:///C:/Users/anita/projects/maps/trainworld/tools/question.py#L23)) fits one call.

5. gaps: none
- Readers verified by `git grep`: all callers of `worker_hooks`, `worker_settings`, `worker_prompt`, `say_cmd`, `parse_agent_cli`, and `WORKER_QUESTION`/`WORKER_DELIVERED` match the plan (one tiny line-number typo in the plan: the `question.py` string assert is at [test_gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_gemini_agent.py#L531), not `:536`).
- Permissions verified: `venv/Scripts/python.exe trainworld/tools/question.py '...'` passes [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L617-L630) and [tree_guard.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/tree_guard.py#L72-L76); `delivered.json`, `.tmp`, and `.lock` pass [twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L210-L228) via `WORKER_DELIVERED` set by `gemini_agent.worker_env(..., question=...)` ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L472-L474)).
- Done commands (`python -m unittest ...`, `node trainworld/checks/gates.mjs --change tooling`) are both allowed for an Astra builder ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L64), [L458-L476](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L458-L476)). Minor implementation note: ensure `run_env["BASH_MAX_TIMEOUT_MS"]` is set as a `str` (`str((question.WAIT_MIN + 3) * 60 * 1000)`).

CHECK: PASS

VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: `trainworld/board/watch.py:301` (`land_lines`) is an unlisted caller of `run_history.runner_runs` (safe with default `where=RUNNER_DIRS`); two clock bugs in Part C's `guard.log` read (first call after resume, and 8 KB tail truncation); `test_builder.py:153` constructs a `Namespace` without `timeout`; done command (`pytest` + `gates.mjs --change tooling`) is worker-allowed.

**Findings for the planner**

1. **`.claude/` guard hook (kept out of worker files):** Part C does **not** edit `.claude/hooks/orchestrator.py` or `.claude/agents/tw-builder.md`. The builder's PreToolUse hook lives in [builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py#L251-L275) (invoked by [tw-builder.md](file:///C:/Users/anita/projects/maps/.claude/agents/tw-builder.md#L12)), which is under `trainworld/tools/` and not in [twpaths.py](file:///C:/Users/anita/projects/maps/trainworld/tools/twpaths.py#L37-L39) `BOOKKEEPING` / `PROTECTED`. The plan keeps `.claude/` completely out of the worker's files.

2. **Part C bug — first call after `SubagentHandback allow`:** [builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/builder.py#L270-L272) appends to `guard.log` *after* `judge()` returns. On the first tool call after a SendMessage resume, `SubagentHandback allow` is the *last* line in `guard.log` with no line after it yet. Falling back to `state["started"]` when no later line exists will immediately refuse that first call as timed out if `now - started >= timeout`. Fix: when the last `SubagentHandback allow` has no line after it, treat the session start as `now` (elapsed = 0).

3. **Part C bug — 8 KB tail read:** Reading only the last ~8 KB of `guard.log` (~50–80 tool calls) will scroll past `SubagentHandback allow` during a busy resumed session and silently fall back to `state["started"]`, cutting the builder off early. Read the whole `guard.log` (tens of KB for one run) instead of seeking to `-8192`.

4. **Part C path comparison and missing fields:** In `judge()` past the limit, match `EDITS` (`Edit`/`Write`/`MultiEdit`) against `gemini_agent.notes_file(...)` via `_local(...)` (normalized Windows path), and handle missing `started` or `timeout` in `state.json` cleanly ([test_builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_builder.py#L37) omits both, and in-flight builder runs lack `timeout`).

5. **Part A minor detail:** In [reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L517-L519), `path` is not in scope in `main()`; use `meta_for(data.get("agent_transcript_path") or "")` (or carry `agentType` from `from_stop`, which already calls `meta_for(path)` at [reports.py](file:///C:/Users/anita/projects/maps/trainworld/tools/reports.py#L388)).

6. **Missed reader and breaking test:**
   - Add [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L301) (`land_lines`) to the `run_history.runner_runs` readers list (stays runner-only by default `where=RUNNER_DIRS`).
   - [test_builder.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_builder.py#L153) passes an `argparse.Namespace` without `timeout` to `builder.new(a)`; use `getattr(a, "timeout", DEFAULT_TIMEOUT)` in `builder.new` or update that test.

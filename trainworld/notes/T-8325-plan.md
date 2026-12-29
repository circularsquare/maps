# Resuming a builder counts against the limit too

12-29: t6033 was released from the board, then resumed while t8324 started, so ten builders ran with a limit of nine. `tasks.py launch` refuses over MAX_AGENTS (`trainworld/tools/tasks.py:1011`); a resume never looks.

1. One owner for the rule: move the check at tasks.py:1011 into one function (who counts, the limit, the message) and call it from the launch and from the resume of `codex_agent.py`, `gemini_agent.py` and `claude_agent.py` (their shared `resume_run`, if all three go through it).
2. A resume of an agent whose row is still on the board adds nothing and always passes. One that was released must fit under MAX_AGENTS, and goes back on the board in the same locked step, so that two starts at once can't both take the last place.
3. The same message as the launch, the same `--her-ok "<her words>"`.
4. Who doesn't count stays as it is for a launch (docs-only agents, the landing agent).
5. Two cases in `test_run_history.py` or beside it: a released agent refused at the limit, a still listed one let through. Run the tools' unit tests your brief names. One sentence in docs/orchestrator/agents.md only if it says otherwise today. No changelog.

## Production files

- `trainworld/tools/tasks.py`
- `trainworld/tools/codex_agent.py`
- `trainworld/tools/gemini_agent.py`
- `trainworld/tools/claude_agent.py`

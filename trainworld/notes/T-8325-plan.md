# Resuming a builder counts against the limit too

**Call made mid-build, 12-29 13:26 (orchestrator, answering t8325's question 1):** Yes, exactly: those roles are outside the three worker CLIs and the board, so keep counting every board row and add no marker. Restore a released worker's row as you describe, and leave MAX_AGENTS at 8. Question: "T-8325 draft point 4 says docs-only and landing stay excluded as at launch. cmd_launch and startlist count every board row, with no such role marker. Are these roles entirely outside the three worker CLIs and board (I would keep counting all rows and restore released workers by name, tree, model and task without retaking tasks), or is there another signal to exclude them? The tree uses MAX_AGENTS=8, which I would leave as configured."

**Call made mid-build, 12-29 13:29 (orchestrator, answering t8325's question 2):** Agreed. That test passes on master, run twice just now (6.8 s and 6.7 s). Keep the expectation, leave the process code alone and rerun that one test in your tree. The computer is fully loaded, so a slow tasklist is likely; if it passes, say so in the report and finish. Question: "T-8325: 134/135 tools tests passed including resume. Unrelated test_claude_agent.ClaudeAgentLockdownTests.test_run_until_ends_hung_completed_turn_after_grace_only saw tasklist before_end_job False instead of True, grace_end True. Can you check that single test on master for a baseline? I would keep the expectation, leave process code alone and rerun the same test in my tree if you agree."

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

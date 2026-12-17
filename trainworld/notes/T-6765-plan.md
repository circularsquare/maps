# T-6765 plan

**Call made mid-build, 12-16 19:33 (orchestrator, to t6765):** One more place with the same fault, in scope: codex_agent.py say (and likely gemini_agent.py / claude_agent.py say and resume --note) writes mid-build calls to notes/<id>-plan.md even when the task names another plan (just now: T-6705's call went to the dropped notes/T-6705-plan.md, not plan4). Make one function own 'which file is this task's plan' and have brief.py and every say/resume-note writer use it. Name in your report each place you changed.


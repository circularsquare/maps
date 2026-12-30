# T-8431 plan: a brief's test budget fits what its plan asks for

**Call made mid-build, 12-30 07:44 (orchestrator, answering t8431's question 1):** Share it, as you recommend: one function decides the budget and its refusal, and both brief.py and the startable check call it. tools/tasks.py and its test may change for that. Keep it fast: the check runs on every sweep over all open tasks, so read a plan only when the kind would come out as tooling. Question: "tasks.py startability promises a working brief.py command and would still suggest one that the new guard refuses. Should I share the budget resolver with startability to flag the same plan problem, or keep the three draft files only and leave board parity as a follow-up? I recommend sharing so the board stays correct."

**Call made mid-build, 12-30 07:49 (orchestrator, answering t8431's question 2):** Yes, the fixture fix: pin MAX_AGENTS in those two tests' own setup so they don't depend on the live setting (Anita lowered it to 8 on 12-29), expectations unchanged. Leave the setting itself alone. The shared module is fine; name it in the report. Question: "Extra board/test_watch.py tests finished_rows and resumed_builders expect 9 max, got 8. Master has the same max 8 and tests pin only TARGET_AGENTS. May I pin MAX_AGENTS to 9 in those two fixtures, keeping expectations unchanged, or leave for a separate task? Recommend fixture fix. The size gate also required a shared tools/task_plan.py module, now green."

`tools/brief.py` line 559 picks the budget from the files alone: no app and no sim file means tooling, which forbids game runs. Three builders stopped on 12-30 because their plan asked for one.

**Rule.** The brief's budget allows what the plan's proof asks for, or the brief isn't started.

**Steps**
1. A plan may say its budget: one line starting `Budget: ` with a row's name (ui, logic, edit, sim, loading, tooling). `--kind` still wins, then this line, then today's choice from the files.
2. When the kind comes out as tooling, wasn't given by `--kind` or the plan, and the plan's text asks for a game run ("game run", "in the game", "opened once", "smoke.mjs", "play.mjs"), refuse to start, quoting the line found and naming both ways out: `--kind logic` or a `Budget: logic` line. A line that says "no game run" is no hit.
3. One sentence in docs/orchestrator/agents.md where plans are described: a plan with a game run and no app or sim file carries `Budget: logic`.

**Proof.** Two cases in `tools/test_brief.py`: refused with the hint, started with the line. Existing cases unchanged. No game run. About 15 minutes.

Budget: tooling

## Production files

- `trainworld/tools/brief.py`
- `trainworld/tools/test_brief.py`
- `trainworld/docs/orchestrator/agents.md`

# T-8431 plan: a brief's test budget fits what its plan asks for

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

# Brief: run-counts (T-5550)

You are `run-counts`, a Sonnet worker on T-5550, in tree `.tw-trees/run-counts` (run everything from it). Read
trainworld/CLAUDE.md first. Grep TASKS.md for T-5550.

## What to build

Anita (12-06): "on twboard could we make it so that i can see what number run each task is on, and if easily
available how much agent time we've spent on each task so that i can see at a glance rather than waiting for it to
hit 3 or 6 runs". And: "please warn when already landed in pieces".

1. **Board**: every task row on the board (twboard, `trainworld/board/`, built by `board/build.py`) shows the task's run
   count and agent hours, as the retry rule counts them. The count already exists: `tools/run_history.py` (the same
   numbers `tasks.py launch` checks and `handoff.py status` prints as "tree health"). Reuse it; don't compute a second
   copy. Label: e.g. "run 4 · 1.7 h"; show nothing for a task with no runs. Make it stand out at 3+ runs (the soft
   limit) and stronger at 5+ (one short of the 6-run ceiling), in the board's existing colours.
2. **Launch warning**: `tasks.py launch` prints a warning when the task already has 2 or more landings that left it
   open (`notes/landings.jsonl` rows listing it under `left`): "T-x has landed in pieces N times; split the rest into
   their own tasks (docs/orchestrator-ref.md Task-filing rules)". Warning only; the launch goes ahead. Count from the
   landings file in one place (a helper in run_history.py or beside it).

UI and text: board text follows trainworld/CLAUDE.md player-text voice loosely (it's her tool, not the game); list
any visible strings you add, old -> new.

## Checks (budget: tools + one screenshot)

- `python -m unittest` for the touched tools' tests (`tools/test_*.py`, `board/` tests), ruff on changed .py files.
- Add a unit test for the landed-in-pieces count only if it's quick.
- One screenshot of the board with the new labels (the board is served by `serve.py` on 8800 under `/twboard/`
  or build it to a file; read `board/` for how), saved to `artifacts/trainworld/review/t5550-board.png`; judge it
  yourself (spacing, nothing overlapping).

No commits; landing is the orchestrator's. Report 10-30 lines: what changed and where, test results, strings, the
screenshot path.

# Code health review

A read-only look at whether the code is getting harder to change, every two weeks (Anita, 2026-11-28). It complements the
bug-hunting reviews (saves reviews, the release's Gemini pass); it looks for cost, not bugs. Expect this procedure to
change after each run: note what to do differently at the end of that run's findings file.

## Running it

- First run the metrics script, `venv\Scripts\python.exe trainworld/tools/code_health.py --since <days or date of the
  last run>` (about 20 s; `--area demand` for one area's section, `--json` for the numbers): per area, the biggest and
  most changed files, longest functions, churn without data files, fix commits and perfOff uses. Give each agent its
  area's section; review the areas that changed most since the last run, not all of them. The area paths are the AREAS
  table at the top of the script: change them there when a folder moves.
- One Opus agent per area, read-only: no edits outside its findings file, no game runs, no benchmarks. Counting,
  history and fast checks are fine (`wc -l`, `git log --stat`, `rg`, lint, unit tests under 10 s).
- The brief lists switches and paused work that are meant to stay (TASKS.md), so they aren't reported as dead.
- Areas skip what a big branch is about to rewrite (in 2026-11: track and drawing wait for track rework's merge, T-4521).
- Each agent writes `notes/code-health-<date>-<area>.md`; the orchestrator writes `notes/code-health-<date>.md`: a
  short index, which findings became tasks, and what to change about the procedure next time.
- Findings worth doing become tasks on line `code-health`, sized to one agent; the rest stay in the file. A finding that
  an earlier run already listed and nobody fixed gets said again, with how long it has waited.
- The run is a task that tools/recurring.py filed; closing it is the stamp (the next is filed two weeks after it was).

## What an agent looks for

Ordered by what slows the next agent down most:
- Files or functions too big to hold in one read, and where they would split.
- The same rule worked out in several places (a fix to one misses the others).
- Code nothing calls, flags that are always on or off, leftovers of finished migrations.
- Hot spots: files that keep needing fixes (`git log` over the last few weeks), and why.
- Boundaries that leak: modules reaching into each other's state, worker messages that grew ad hoc.
- Tests that are slow, flaky, or test the wrong layer; rules with no test.
- Comments or docs that contradict the code.

Not: style nits, renames for taste, anything the typecheck or tests already catch.

## A finding

One heading per finding: what it is, where (files), what it costs (an example of a change it made slower or a bug it
caused, if there is one), the proposed fix, a size in agent minutes, and P2 or P3. At most about 10 per area, biggest
first.

## Runs

- 2026-11-28: demand, workers, pipeline, tools (track and drawing after T-4521).

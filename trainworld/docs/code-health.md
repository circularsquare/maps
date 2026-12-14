# Code health review

A read-only look at whether the code is getting harder to change, every two weeks (Anita, 2026-11-28). It complements the
bug-hunting reviews (saves reviews, the release's Gemini pass); it looks for cost, not bugs. Expect this procedure to
change after each run: note what to do differently at the end of that run's findings file.

## A code health run

"Run a code health" (her 12-13: "whenever we have extra credits i can just be like lets run a ___") is the review below
followed by fixing its top findings, whenever she has credits to spare, on top of the two-weekly review.

- **Which areas**: the ones changed most since their last look, and the ones looked at longest ago. The record of when
  each area was looked at is the findings files' names, `notes/code-health-<date>-<area>.md` (her 12-13: "track what code
  areas have been run already and on what dates"); list them before choosing.
- **One agent finds and fixes** (her 12-13: "maybe its better to have the implementer and the finder be the same? at
  least within a general area"): one Neon agent per area (her 12-13: "with neon workers"; Astra when Neon is out of
  usage) reads the area, writes its findings file, then fixes its top findings one landing at a time, each a task on
  line `code-health`; resume the same agent between landings so it keeps what it read. Each landing gets the usual
  plan check and review by the other model (Opus), never the finder's own judgement. The run of 12-13 started with
  Opus finders (track, drawing): their lists are the Neon agents' starting map, checked against the code, not orders.
- **Goal of each landing** (her 12-13, wary of line count as the goal): remove one named problem, stated before it
  starts: a second copy of a rule, a dead path or finished-migration leftover, or a function or file too big to read in
  one go. Done means that thing is gone. Guards, not targets: production lines must not grow, and no behaviour change
  (its tests pass, and a sim change leaves the NYC figure diff identical). Never cut lines by packing code densely,
  merging clear functions or dropping checks.
- **Is it working**: every few runs, look back at the areas fixed: fewer review failures citing a missed copy, fewer
  repeats (`notes/repeats.md`), fewer files touched per fix there. Slow and noisy, so a look-back, not a target.
- **Tests**: when a run's landings spend a large share of their time in tests, land several together and test once
  (`agent-tree.mjs finish ... --and`).
- **The run's scoreboard**, in `notes/code-health-<date>.md`: findings fixed and filed, the longest functions before
  and after, and production lines before and after (`code_health.py`) as a rough indicator only.

## Running it

- First run the metrics script, `venv\Scripts\python.exe trainworld/tools/code_health.py --since <days or date of the
  last run>` (about 20 s; `--area demand` for one area's section, `--json` for the numbers): per area, the biggest and
  most changed files, longest functions, churn without data files, fix commits and perfOff uses. Give each agent its
  area's section; review the areas that changed most since the last run, not all of them. The area paths are the AREAS
  table at the top of the script: change them there when a folder moves.
- One agent per area (the Neon finder of "A code health run" above), read-only while it finds: no edits outside its findings file, no game runs, no benchmarks. Counting,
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

# Code health review, 2026-11-28 (first run)

Four read-only Opus reviews, procedure in docs/code-health.md. Area files: code-health-2026-11-28-workers.md,
-demand.md, -pipeline.md, -tools.md. Gemini's review of the reviews: code-health-2026-11-28-gemini.md.

## The orchestrator's own read (written before reading Gemini's)

Patterns across the four areas, each a process cause rather than one bad file:

1. **One rule kept in many hand-made copies, nothing checking they agree.** Edit op traits in about 8 lists (workers 1,
   already drifted with T-4617's border op); the task file parsed about 8 ways (tools 1); safe writes copied about 15
   times (tools 3); a network field through about 12 files with misses before (demand 2); five country_of rules
   (pipeline); trip layouts copied between Rust and TS (demand). Cause: a task adds its entry to each copy, and
   nobody's task is to fold the copies, since an agent is told to keep edits in shared files small.
2. **Giant hot files, and agents compacting on them.** demandClient.ts 6,273 lines with 163 commits since 10-28 and 6 of
   7 T-4220 agents past 500k; clock.worker.ts 208 commits; world_plan.py 3,753 lines. Cause: a split is never a
   feature, so it never reaches Up next, and every feature makes the file bigger.
3. **Tests and checks nobody runs.** The pipeline's 33 unit tests (in no lint or check), 326 standing checks with an
   empty BROKEN list, 30 ignored Rust tests. Cause: trees may not run standing checks (budget table), and master runs
   only smoke.
4. **Scaffolding left after the task.** 36 perfOff switches (about 25 named by no check), finished one-off scripts,
   probe tests, mark_taking.py. Cause: "Done" in CLAUDE.md doesn't include taking out what the task added to get there.
5. **Ordering logic tested only through the browser.** clockFollowUp's rules kept producing review findings (T-4297,
   T-4307, T-4311); the only checks are headless game runs. Cause: the budget table's rows are all game runs or
   benches; a fast unit test of a rule is never asked for.

Changes I'd propose:
- A. Consolidation tasks are real tasks: a finding of kind 1 or 2 gets filed P2 and goes into Up next like a feature,
  in a quiet window for its files (right after a landing round, no agent holding them). Split moves only, figures to the bit.
- B. An agent that adds an entry to a hand-kept list or carries a field through several files either adds a check that
  the copies agree, or names the copies in its report so a task gets filed.
- C. "Done" includes removing the switches, probes and scripts the task added, or listing each with why it stays.
- D. A nightly master sweep on spare cores: pipeline unit tests, Rust ignored-test count, a slice of the standing checks
  in rotation, filling BROKEN; a check failing twice is fixed or retired.
- E. Budget table: a rule that can be a pure function gets a fast test (Node or cargo) as part of "App logic"; no
  extra game run.

## Gemini's view

In code-health-2026-11-28-gemini.md. It agrees on A (as a gate: a file over ~1,500 lines with 2+ compactions or 20+
commits a month gets no new feature briefs until a moves-only split lands), B, C and E. On D it differs: run the fast
checks (tsc, ruff, pipeline unit tests) inside `agent-tree.mjs finish` for the touched folders, and archive standing
checks unrun in 30 days instead of sweeping all 326. New from it: the landing tool merges DECISIONS.md and notes as
append-only though they are edited in place; findings with money or lost data shouldn't wait in release-findings.md;
the review should run monthly (this run cost about 936k tokens) with metrics precomputed by one script.
It rates overrated: sweeping all checks, splitting board.js and saveFile.ts, unifying the downloaders, moving ?split=1
off master (decide T-3373 instead).

## Tasks filed

(filled in after Anita's call)

## Next time

- Each area agent's "Next time" list is in its file; merge them into docs/code-health.md after her call.

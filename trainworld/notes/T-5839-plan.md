# T-5839 plan (from the questions tab, maps-4f, 12-08; her ask ~15:58)

SIMPLEST MODEL: the worker states its task's fate once, in a fixed line, and the close reads that line instead of the orchestrator judging prose. Invariant: a task is archived as done only if its newest worker report says it is done, and its notes have no open "not done" section, unless the rest is named in an open task (--rest) or the task stays open (--left).

## Part 1, the hard stop (one guard function in tasks.py; agent-tree.mjs asks it before anything changes)
1. brief.py:233-234: replace "say whether it is done, or what is left in one context line" with "End your report with one line: `Fate: done`, or `Fate: left: <what is left, one line>`. If any gate or test you ran fails, or a planned step didn't land, it is `Fate: left`."
2. tasks.py: new open_work(r, id) -> list of reasons, called by `done` (not `close`):
   a. Newest worker report for the id (notes/agent-reports/*.json and read/*.json, task == id, kind claude or gemini; skip a report whose first line is "Code written"): refuse on a `Fate: left` line. Older reports with no Fate line: refuse on a line starting "Not done" (strip ** and # first). No report at all: pass.
   b. notes/T-<id>.md and the --notes file: refuse on a heading (# line) containing "not done", any case.
   c. The error names the fix: "T-x: <reason, file:line>. Land with --left T-x \"<what is left>\" to keep it open, or file the rest and pass --rest T-y."
3. New flag on `done`: --rest T-y[,T-z]. Each must be an open task in TASKS.md, else refuse. It satisfies the guard and appends " Rest: T-y." to the archive line.
4. New `done --dry-run`: runs the guard and the --rest check only, changes nothing.
5. agent-tree.mjs parseFinish (~1335): for each --task id, run `tasks.py done <id> --outcome x --dry-run [--rest ...]` like the --left dry run at 1337, so a refusal stops the landing before the merge. Add --rest to finish's options and pass it through.
6. Deletes gate automatic: in parseFinish, when a --task id's notes/T-<id>.md has a `## Deletes` block and no --deletes was given, set gate.deletes to that file.
7. One small test: Fate: left refused; old "**Not done:**" refused; notes "## ... NOT DONE" refused; --left/--rest pass; --rest naming a closed task refused.
Estimate about 45 min of one Opus agent. Kind: tooling. Files: tools/tasks.py, tools/brief.py, checks/agent-tree.mjs, a test, docs/orchestrator-ref.md (Landing: the two flags).

## Part 2, the regular outside check (one row in tools/recurring.py JOBS, which the hourly watchdog files as a task)
- {"name": "close-audit", "hours": 6, "since": "2026-12-08", "line": "checks", "title": "Close audit", priority P2}; add an optional per-job "priority" (default P3) and an optional per-job "hours" (her 16:06 via the questions tab: "could we do the regular outside check every 6 hours rather than every day"): due = last filing time + hours, the last filing stored as an ISO date-time in notes/recurring.json; jobs without "hours" keep "every" in days as today.
- context: Read-only, by Neon (gemini_audit.py), outside the Claude orchestrator. For every ARCHIVE.md line dated since the previous close-audit filing (notes/recurring.json), compare the done outcome with the task's newest worker report and notes/T-x.md, and check one claim per task against master by grep. First run: artifacts/trainworld/review/audit-2026-12-08/pass1-summary.md covers everything before.
- goal: artifacts/trainworld/review/close-audit-<date>.md: one line per mismatch, or "no mismatches". Mismatches go to Anita in the orchestrator's next message, each gets a fix task or an archive rewording.
- Every 6 hours, not per round.

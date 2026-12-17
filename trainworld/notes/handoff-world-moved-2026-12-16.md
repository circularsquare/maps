# Moved out of handoff-world.md, 12-16

Her 12-16 ("lets also make world dat ahandoff the same way"): the world handoff takes the main one's shape, state only.
These lines held standing calls and traps. Each waits here for her OK on the wording before it goes into the doc named;
delete this file once they are placed (or dropped).

## Her standing calls -> docs/orchestrator-world.md "Choosing world work"

- Priorities are mine ("theyre mostly just to help you keep track", 12-13).
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the range
  (pipeline/fit_ranges.json) "shouldn't move from where we have it now unless u confirm with me" (12-13).
- Reach: floor about 5 km; rising with GDP per head is a pattern she expects, not a rule (12-15).
- Wroclaw car times: ignore. Car speed 0.75x and population 1.25x: no. Airports and tourist spots fold into T-3270.

## Traps -> docs/orchestrator/traps.md (world rows), unless already said there or in trainworld/CLAUDE.md

- Never run a pipeline script with --help: realms.py has none and started a real run (12-14). (Already in CLAUDE.md.)
- A shell `cd` into a tree moves the app session's folder there for good; use `git -C` and full paths.
- start_hidden.ps1 over a live runner starts nothing; read the runner log's last line after a restart.
- An Astra (codex) agent's report arrives as a `[report, automatic]` message; still run `reports.py list` after a resume.
- `tasks.py launch` and the agent start go in separate calls, the start only if the launch succeeded.
- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing; never put them in a brief.
- Workers can't run a new pipeline script (worker_allowlist PIPELINE_READS): run it for them in their tree after
  reading what it writes, or have them run it through a read-only script in their scratch folder.
- A pipeline data step (realgraph, realauto build, fit_board measure) is ours; fit_board and realauto need plain
  `python` (no -I).
- Worktrees pick up main's uncommitted game json (market-rows.json, registry.json) while a run writes them: they are
  never a worker's change; a landing leaves them out.
- `world_run.py <kind> --dry` takes under a minute for builds, about 9 minutes when it lists solve units; for a solve it
  prints members only, so check units with `intercity.solve_units` read directly.
- The venv has no pytest: tests run as `-m unittest discover -s trainworld/pipeline -p <file>`.
- WebSearch is capped per session (200, subagents share it): give research helpers a search budget.
- Persistent, don't kill: the queue runner and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Edits under .claude: the settings changer session (local_d759d2b7-072a-409d-a8c1-4f4b897130a9); it asks her itself.
- Pipeline code can't land while a queue job runs (`finish` refuses): park the tree until the job ends.

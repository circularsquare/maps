# Orchestrator: traps and disk

Read when something is odd in git, a build or a run, and on a low-disk warning. Both orchestrators.

**Low disk** (the watch warns under 30 GB): clear to at least 60 GB free, so it isn't a perpetual state of clearing. What can go:
notes/T-4088.md.

## Git and landings

- Master won't fast-forward over the main tree's uncommitted edits or untracked files at paths the landing touches, so finish refuses up
  front and names them. Yours: commit (or delete an untracked copy the tree also holds), run finish again. Not yours (ask the agent
  editing them to pause): `cmd /c "git diff -- <files> > x.patch"` (PowerShell's Out-File adds a BOM and CRLFs), `git checkout -- <files>`,
  land, `git apply --3way` it, `git reset -- <files>`.
- Staging only some hunks of a file: `checks/keep_hunks.py`. Of a JSON file: parse the staged blob (`git show :<path>`) first; a line-level
  stage can put keys after the closing brace. After `tasks.py` moved a task block (launch, finish), keep_hunks on TASKS.md can commit a
  duplicate or drop a task: count the ids in `git show HEAD:trainworld/TASKS.md` after staging.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths.
- Persistent processes, never kill: `serve.py` (8800) and `rebuildq.py run`.
- Never clear `trainworld/data/work/pre-T5548`: Anita wants it kept indefinitely (her 12-14). The queue's disk limit is 40 GB.
- A leftover worktree with a data junction inside (a scratch figdiff folder): never delete recursively; a ghost entry for a gone folder is cleared by `git worktree prune`.
- A new tree copies the main tree's uncommitted game json (market-rows, registry, local-splits, zone-aliases):
  `git -C .tw-trees/<t> checkout -- <those files>` (to the tree's HEAD, never master) before a review diff or a landing. A review diff misses
  untracked files: append `git diff --no-index -- /dev/null <file>` for each, or name them in the brief.
- Recount what a change touches before landing; an agent's estimate can miss it.

## Builds and shells

- Run trainworld's `.cmd` scripts from PowerShell, working directory the maps root.
- `call snapbuild.cmd` inside another .cmd leaves the shell in `.tw-snap\trainworld\app`: `cd /d` back.
- "Cannot find native binding": a tree folder deleted by hand took `app/node_modules`; `npm install` in trainworld/app.
- Files copied back after a source swap keep old mtimes, so cargo and wasm-pack skip the rebuild: touch them.
- Background work is the shell tool's `run_in_background`, never `Start-Process` (denied).
- Don't `tail -F` a log a PowerShell job appends to (its Add-Content fails, the log goes silent): read its state file briefly every minute
  (FileShare ReadWrite), or Get-Content -Tail now and then.

## Handoff and messages

- Run `date` before writing a time in the handoff (guesses run 1-2 h ahead).
- Two sessions can share a name: message by id.
- A shell `cd` into a tree moves the app session's folder there for good: use `git -C` and full paths.
- Edits under .claude go through the settings changer session (local_d759d2b7-072a-409d-a8c1-4f4b897130a9); it asks her itself.
- WebSearch is capped per session (200, subagents share it): give research helpers a search budget.

## World data

- `tasks.py launch` and the agent's start go in separate calls, the start only if the launch succeeded.
- An Astra (codex) agent's report arrives as a `[report, automatic]` message; still run `reports.py list` after a resume.
- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing, never in a brief.
- Workers can't run a new pipeline script (worker_allowlist PIPELINE_READS): run it for them in their tree after reading what
  it writes, or have them run it through a read-only script in their scratch folder.
- A pipeline data step (realgraph, realauto build, fit_board measure) is the orchestrator's; fit_board and realauto need plain
  `python` (no -I).
- Pipeline code can't land while a queue job runs (`finish` refuses): park the tree until the job ends.
- `start_hidden.ps1` over a live runner starts nothing: read the runner log's last line after a restart. Restart 8800 only with
  `tools/ops/restart_serve.py`.
- `world_run.py <kind> --dry` takes under a minute for builds, about 9 minutes when it lists solve units; for a solve it prints
  members only, so check units with `intercity.solve_units` read directly.
- The venv has no pytest: tests run as `-m unittest discover -s trainworld/pipeline -p <file>`.

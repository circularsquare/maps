# Orchestrator: traps and disk

Read at takeover, and when something is odd in git, a build or a run, or on a low-disk warning. Both orchestrators. Only
mistakes no tool refuses belong here: one a command already refuses with a message that says what to do comes out.

**Low disk** (the watch warns under 30 GB): clear to at least 60 GB free, so it isn't a perpetual state of clearing. Start from the
disk scan, never by measuring folders: `venv\Scripts\python.exe diskmap/scan.py` (about 2 minutes, the whole of C:), then read
`diskmap/data.js` or open it on 8800 (her 12-20: "we have a disk scan. how is this not a standard procedure?"). What can go:
notes/T-4088.md. The lasting fix for creep is T-7269.

## Git and landings

- Master won't fast-forward over the main tree's uncommitted edits or untracked files at paths the landing touches, so finish refuses up
  front and names them. Yours: commit (or delete an untracked copy the tree also holds), run finish again. Not yours (ask the agent
  editing them to pause): `cmd /c "git diff -- <files> > x.patch"` (PowerShell's Out-File adds a BOM and CRLFs), `git checkout -- <files>`,
  land, `git apply --3way` it, `git reset -- <files>`.
- Staging only some hunks of a file: `checks/keep_hunks.py`. Of a JSON file: parse the staged blob (`git show :<path>`) first; a line-level
  stage can put keys after the closing brace. After `tasks.py` moved a task block (launch, finish), keep_hunks on TASKS.md can commit a
  duplicate or drop a task: count the ids in `git show HEAD:trainworld/TASKS.md` after staging.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, commit with no paths.
- Persistent processes, never kill: `serve.py` (8800, restart only with `tools/ops/restart_serve.py`) and `rebuildq.py run`.
- Never clear the pre-T5548 world copy: Anita wants it kept indefinitely (her 12-14). It is `C:\Users\anita\backups\trainworld\keep\world-before-2026-12-09`
  (6.8 GB) and `gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz` (3.6 GB); `data/work/pre-T5548` no longer exists. The queue's disk limit is 40 GB.
- A leftover worktree with a data junction inside (a scratch figdiff folder): never delete recursively; a ghost entry for a gone folder is cleared by `git worktree prune`.
- A review diff misses untracked files: append `git diff --no-index -- /dev/null <file>` for each, or name them in the brief.

## Builds and shells

- Run trainworld's `.cmd` scripts from PowerShell, working directory the maps root.
- `call snapbuild.cmd` inside another .cmd leaves the shell in `.tw-snap\trainworld\app`: `cd /d` back.
- "Cannot find native binding": a tree folder deleted by hand took `app/node_modules`; `npm install` in trainworld/app.
- Files copied back after a source swap keep old mtimes, so cargo and wasm-pack skip the rebuild: touch them.
- Don't `tail -F` a log a PowerShell job appends to (its Add-Content fails, the log goes silent): read its state file briefly every minute
  (FileShare ReadWrite), or Get-Content -Tail now and then.
- A shell `cd` into a tree moves the app session's folder there for good: use `git -C` and full paths.

## Handoff and messages

- Run `date` before writing a time in the handoff (guesses run 1-2 h ahead).
- Two sessions can share a name: message by id.
- Edits under .claude go through the session titled "Trainsworld settings changer" (its id from `list_sessions`; she makes a new one when it is gone); it asks her itself.
- WebSearch is capped per session (200, subagents share it): give research helpers a search budget.

## World data

- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing, never in a brief.
- fit_board and realauto need plain `python` (no -I).
- `start_hidden.ps1` over a live runner starts nothing and says nothing: read the runner log's last line after a restart.
- `world_run.py solve --dry` prints members only (about 9 minutes): check a solve's units with `intercity.solve_units` read directly.

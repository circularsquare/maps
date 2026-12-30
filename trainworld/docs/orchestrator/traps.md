# Orchestrator: traps and disk

Read at takeover, and when something is odd in git, a build or a run, or on a low-disk warning. Both orchestrators. Only
mistakes no tool refuses belong here: one a command already refuses with a message that says what to do comes out.

**Low disk** (the watch warns under 30 GB) means a store has outgrown its limit. Preview the daily cleanup with
`venv\Scripts\python.exe trainworld/tools/ops/disk.py --prune --dry-run`. Run `venv\Scripts\python.exe diskmap/scan.py`
(about 2 minutes for C:), read `diskmap/data.js` or open it on 8800, and file the growing store for a lasting fix.

## What goes from the drive by itself

What a command can make again, or nothing can use, goes once a day (`tools/ops/disk.py`, on the watch's tick). What only a person can judge is
listed, never deleted. A source the rule can't read keeps everything it would have judged, and a group with a folder link in it stays.
Each path removed is in `artifacts/trainworld/disk-prune.log`.

- **Scratch** (`artifacts/trainworld/scratch/<name>`): all of it stays while TASKS.md, either handoff file or an open task's note names it, its
  name holds an open task's number, `served.json` lists something in it, or a tree has that name. To keep a folder, name it in a handoff as `scratch/<name>`.
  Otherwise a browser profile or a heap or CPU recording goes 2 days after its newest file, even where docs, tools, checks or DECISIONS.md name
  the folder; the rest goes after 7 days, unless one of those names it. `.save` and `.md` files always stay, except inside a browser's own storage.
- **Publish builds** (`artifacts/trainworld/publish/<stamp>`): what stays is the live build, an active beta's, the newest of the release before,
  any newer than the live one, any under 2 days old by its build id, and any in `served.json`. An older release can then no longer be
  timed against, as it can't be made again exactly. An upload's `bin` and `gz` alone go after 7 days (`deploy.py` removes them itself after a good upload).
- **Speed-test builds** (`perfbench/dist/<label>`): 3 days after the last use.
- **Undo copies** (`data/work/pre-*`): listed with size and age by the dry run. World data deletes one once a later state is checked clean.
- Also: old session transcripts and temp folders, Rust incremental builds, world-run logs (not their reports) and loose Git objects.

## Git and landings

- Master won't fast-forward over the main tree's uncommitted edits or untracked files at paths the landing touches, so finish refuses up
  front and names them. Yours: commit (or delete an untracked copy the tree also holds), run finish again. Not yours (ask the agent
  editing them to pause): `cmd /c "git diff -- <files> > x.patch"` (PowerShell's Out-File adds a BOM and CRLFs), `git checkout -- <files>`,
  land, `git apply --3way` it, `git reset -- <files>`.
- Staging only some hunks of a file: `checks/keep_hunks.py`. Of a JSON file: parse the staged blob (`git show :<path>`) first; a line-level
  stage can put keys after the closing brace. After `tasks.py` moved a task block (launch, finish), keep_hunks on TASKS.md can commit a
  duplicate or drop a task: count the ids in `git show HEAD:trainworld/TASKS.md` after staging.
- `git stash` is shared by all trees: name it, apply by SHA, drop it by name, never a bare pop.
- `git commit -- <paths>` commits the paths' whole working copy, not the staged hunks: after keep_hunks, use `node trainworld/checks/agent-tree.mjs commit --staged -m "..." -- <all staged paths>`.
- Persistent processes, never kill: `serve.py` (8800, restart only with `tools/ops/restart_serve.py`) and `rebuildq.py run`.
- Never clear the pre-T5548 world copy: Anita wants it kept indefinitely, on Drive only:
  `gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz` (3.6 GB). It is the only copy. The queue's disk limit is 40 GB.
- A leftover worktree with a data junction inside (a scratch figdiff folder): never delete recursively; for a missing worker folder use `agent-tree.mjs remove <name>` during the [review](../../notes/tree-review.md). Git can still hold work for that checkout.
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
- WebSearch is capped at 200 a session, subagents included: give research helpers a search budget.

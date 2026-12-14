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
  stage can put keys after the closing brace.
- A new tree copies the main tree's uncommitted game json (market-rows, registry, local-splits, zone-aliases):
  `git -C .tw-trees/<t> checkout -- <those files>` (to the tree's HEAD, never master) before a review diff or a landing. A review diff misses
  untracked files: append `git diff --no-index -- /dev/null <file>` for each, or name them in the brief.
- Recount what a change touches before landing; an agent's estimate can miss it.
- After editing `docs/track-rules.md`, run `node trainworld/checks/track-rules.mjs --enforce`; it misses duplicate ids.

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

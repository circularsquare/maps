# T-6160 plan: world data backed up nightly, on disk and to her Google Drive

Read-only planning round, 12-11, against master 0f5e4f0a2. Neon check (notes/T-6160-check.md, PASS WITH FIXES): its
four gaps are folded in (non-blocking `backup` lock, `root=root` on every lock call, first-run `old/` and `status.json`,
`SOURCES` wording). Sizes measured 12-11 ~10:00 (scratch scripts in the
planner's scratchpad, plan-t6160/). Nothing here was run against Drive. Builder: Gemini Neon (tooling).

## Simplest model and invariant
- **Two copies of last night's world data, each a real copy, never a hard link to a live file:** `current/` in a backup
  folder on C: outside the repo (`%USERPROFILE%\backups\trainworld\`), and the same tree on her Drive
  (`gdrive:trainworld-backup/current/`). Each night `rclone sync` brings `current/` up to date and **moves** whatever it
  would overwrite or delete into `old/<stamp>/` beside it (`--backup-dir`). The newest 7 `old/` folders stay.
- **Invariant:** nothing a pipeline writer, a test or a wipe does to live data reaches a backup copy, and no file leaves
  the backup except by age (7 nights, then Drive's bin for 30 days).
- **Why not the sketch's hard-link snapshots:** a hard link is a copy only while every writer replaces files. Packs,
  res-9, pairs and terrain do (docs/world-run.md:22-27; the three freezes of 12-11 all pass `freeze.py check` after
  0.96 GB of pack changes since 02:17). data/work does not: logs are appended in place (world_run.py:542, :1509,
  light_pass.py:101, rebuildq.py:712), and on 12-07 a test wrote fake records over the real queue state
  (artifacts/trainworld/review/diag-deletions-2026-12-07.md:13). A real copy also needs no link code: rclone, already
  installed (v1.73.5) and used by deploy.py, does the compare, copy and move. Cost: one extra copy on disk, measured below.
- **Why not Drive alone:** restoring 29,000 pack files from Drive is an hour, not minutes (Drive serves a few files a
  second). The disk copy is the fast path; Drive covers a lost disk.

## The eight questions, settled
1. **Reuse.** `pipeline/freeze.py` already makes a consistent copy of the packs and game json at every clean run end,
   under the packs and registry locks (freeze.py:366-379), keep 3, in data/frozen. The backup takes packs and game json
   **from the newest freeze**, not from live data/packs: no lock and no half-joined state, whatever run is live.
   `tools/country/backup.py` / `restore.py` make per-run rollback copies (data/work/pre-T*); a different job, kept and
   left out. The board watch's shared-folder listing (board/watch.py, T-5728) already reports a vanished folder within
   minutes, well inside the 7 nights, so the backup needs no wipe guard of its own. Nothing existing copies data off
   data/ or off the disk, so nothing is replaced.
2. **Copy, not link:** above.
3. **Scope, measured.** `SOURCES` names every top-level data/ folder but packs and frozen (built, work, raw, sources,
   terrain, terrain-world-v2), so a new subfolder inside one of them is in by default; a brand-new top-level data/
   folder is not, and needs a line in `SOURCES`.

   | Source | Size, files | Changed in 24 h | Where |
   |---|---|---|---|
   | newest data/frozen/<stamp> minus packs/place-index | 6.9 GB, 24,900 | 0.6 GB, 1,600 | disk + Drive |
   | data/built minus solve/ (res9, pairs, market_drives, worldplan, world_field) | 4.04 GB, 6,800 | 0.78 GB, 1,700 | disk + Drive |
   | data/work minus pre-T*, target, zone_outlines_cache, world_run/locks | 1.3 GB, 4,700 | ~0.5 GB, 2,000 | disk + Drive |
   | pipeline/world_plan.json, borders.json, zones_shipped.json (`run_commit.PIPELINE_OUTPUTS`) | 13 MB, 3 | | disk + Drive |
   | data/raw minus osm/, osmdata/; data/sources; data/terrain-world-v2; data/terrain | 21.3 GB, 59,900 | 0.16 GB, 1,300 | Drive only |

   - data/work is in: it holds the queue's records, world_run's made.json and logs, country_parts and the per-zone build
     files, all lost on 12-07. The costly products it used to hold now live in data/built (T-5933, T-5725).
   - Hand-fetched sources sit among scripted downloads in data/raw (admin_totals.py:69 "fetch it in a browser into
     data/raw/...", AAI's table) and in data/sources/india-aai. Rather than a list someone must keep, all of data/raw goes
     but the OSM extracts (raw/osm 20 GB, raw/osmdata 2.2 GB: Geofabrik and osmdata downloads that runs fetch again, 7 GB
     of them new every day).
   - Out, as copies or cheap to rebuild: data/frozen but the newest (hard links of packs), data/work/pre-T* (rollback
     copies, 70 GB apparent), packs/place-index (all 4,097 files rewritten each join from the packs' place lists,
     place_index.py), zone_outlines_cache (about 4.5 min from empty, world-run.md:307), work/target (Rust output),
     built/solve (scratch, empty now), `*.part*` and lock files (a held lock file cannot be read).
   - Raw is Drive only: it barely changes, and a disk copy would take 21 GB more of C:. The game json goes from the
     freeze (`freeze.GAME`, the copy that matches its packs), not app/src/game.
4. **Consistency.** Packs and game json come from a freeze, so no world_run or queue lock matters for them. The
   data/built step waits for and holds the `packs` lock (joint solves and market steps write pairs and market_drives
   under it: world_run.py:835, :888, :1762, :1813, pair_files.py:207), about a minute, as `freeze.py` does by hand.
   Every other file is replaced whole (shared_lock.replace_atomic retries 20 s while a reader has it open); appended logs
   are copied as they stand (`--local-no-check-updated`). The Drive step reads only `current/` and raw, under no lock.
   A second backup while one runs exits at once: `shared_lock.is_held("backup", root=root)` first, then
   `held("backup", ..., root=root)`, as rebuildq.py:662-665 does (`held` alone would wait forever). `backup` is
   outermost in shared_lock's order. Every shared_lock call passes `root=root`, so a test never waits on the live tree's
   `packs` lock.
5. **Scheduling.** Windows task "trainworld nightly backup", daily 04:00, the watchdog's form (venv pythonw.exe,
   interactive, hidden, StartWhenAvailable, IgnoreNew, on battery), registered by `tools/ops/backup_task.ps1`, a copy
   of tools/aws/daily_task.ps1 with a 20 h limit (the first upload). rclone runs with CREATE_NO_WINDOW. **Failure
   reaches an orchestrator** through `status.json` in the backup folder, which `handoff.py status` prints as one line
   ("backup: last good 04:12 today, Drive ok, moved 0 out" or "backup: FAILED at the Drive step: <first error>"); the
   --wake form prints it only when the last run failed or the last good run is over 30 hours old.
6. **Drive.** Remote `gdrive`, scope `drive.file` (rclone sees only what it made, never her other files). Folder
   `trainworld-backup/` with `current/` and `old/<stamp>/`, the same layout as on disk, plus `current/data/raw` etc.
   from live. Two syncs: `current/` up (raw's folders excluded so it never deletes them), then the raw group from live,
   both with `--backup-dir` into that night's `old/<stamp>/` and `--fast-list`. Old folders past 7 are purged (Drive
   bins them 30 days). Until she signs in (`gdrive:` not in `rclone listremotes`), the disk step runs and the status
   says "Drive: not signed in". Upload: first night about 34 GB in 96,000 files, likely 5-10 hours (Drive takes a few
   small files a second; her upload speed is unknown); after that about 2 GB in 6,000 files, under an hour. No speed
   cap: it runs at 04:00. Room: about 47 GB with history, of the 2 TB.
   - **Her one-time sign-in**, in any terminal: `rclone config create gdrive drive scope=drive.file`. In plain words:
     paste that line into a terminal and press Enter; a Google page opens; pick the account with the Gemini storage
     and click Allow; the terminal then prints the new remote's settings and stops. The orchestrator checks with
     `rclone about gdrive:`.
7. **Restore** (from the maps root; `--ignore-existing` only adds what is missing, never overwrites newer files; packs
   and game json with no run live, `world_run.py status`):
   - Last night, disk: `rclone copy "%USERPROFILE%\backups\trainworld\current\data\built\res9" trainworld\data\built\res9 --ignore-existing`
     (packs: `current\freeze\packs` to `trainworld\data\packs`).
   - Last night, Drive: `rclone copy gdrive:trainworld-backup/current/data/built/res9 trainworld/data/built/res9 --ignore-existing`.
   - An older version, or what a night removed: the same from `old\<stamp>\...` of the first night after the loss.
   - The builder's test restores a deleted folder from both a disk and a stand-in "Drive" folder (below); the orchestrator
     then restores one zone's five pack files from the real `current\freeze\packs` into scratch and, after her sign-in,
     from Drive, each followed by `rclone check` against the live files: 0 differences.
8. **Disk.** C: has 110 GB free. `current/` is about 12.3 GB; each night moves about 1.9 GB of old versions into
   `old/`, so 7 nights hold about 13 GB more: about 25 GB in all, leaving about 85 GB.

## Changes
- **tools/ops/nightly_backup.py** (new, about 120 lines; docstring holds the restore and register lines)
  - `SOURCES`: the one list (source, target under `current/`, excludes, disk or Drive only), the table above.
  - `run(root, dest, remote)`: newest freeze via `freeze.freezes(root)` (none: stop, say so); then one `rclone sync`
    per disk source into `dest/current/<target>` with `--backup-dir dest/old/<stamp>/<target>`, the data step inside
    `shared_lock.held("packs", ..., root=root)`, the whole run inside the non-blocking `backup` lock (question 4);
    then, when signed in, the two Drive syncs; then prune `old/` past `KEEP = 7` on both sides (only folders whose
    names parse as stamps; a missing `old/`, as on the first night when rclone has moved nothing, counts as empty,
    not as a failed step); write `status.json` (when, ok, step, first errors, freeze
    stamp, files moved per source, free GB, Drive state) by temp file and `os.replace`. rclone's log goes to
    `dest/logs/<stamp>.log`, newest 7 kept. A nonzero rclone exit is a failed step; later steps still run.
  - `status_line(dest, wake)`: the one line for handoff.py; a missing or unreadable `status.json` gives "backup: no
    run yet" (or "status unreadable"), never an exception, and handoff.py's call is wrapped like `_record_inbox`
    (handoff.py:491-496) so `handoff.py status` cannot fail on it.
  - Args `--root`, `--dest`, `--remote` (defaults: the main tree, the backup folder, `gdrive:trainworld-backup`); a
    `--remote` that is a local folder needs no sign-in (tests). `status` prints the line.
- **tools/ops/backup_task.ps1** (new, about 9 lines): daily_task.ps1's form, task "trainworld nightly backup".
- **tools/handoff.py**: a `section_backup` beside `section_watch`, calling `nightly_backup.status_line`, in both forms.
- **pipeline/shared_lock.py**: docstring only, the `backup` lock first in the order list.
- **docs/world-run.md**: one rule bullet after the pre-T* one: what is backed up, where, the restore line, and that a
  run never needs to wait for it.
- **tools/test_nightly_backup.py** (new; ops modules are tested from tools/, as test_recurring.py does). Real rclone,
  local folders only, `RCLONE_CONFIG` set to an empty temp file so her config is never read. It must show:
  - a fixture tree (a freeze with packs/game, data/built/res9, data/work with a `pre-T1` and a `.part`, data/raw with
    `osm/`, pipeline json) backs up into a temp dest and a temp "Drive" folder with exactly the scoped files;
  - after a file is changed and a folder deleted, a second run leaves `current/` equal to live, and `old/<stamp2>/`
    holds the old version and the deleted folder; the restore line brings the folder back byte for byte;
  - the first run, with no `old/` yet and no `status.json` before it, ends ok; `status_line` on an empty dest says
    "no run yet";
  - a held `backup` lock (taken in the test's own root) makes a second run exit at once with that reason;
  - eight runs keep 7 `old/` folders; a missing freeze fails the run with that reason in `status.json` and the status
    line.

## Readers, from a search
- **`freeze.freezes`** (owner freeze.py:484): run_commit.py:212, tools/ops/snap8800.py:131, board/watch.py:384; read only.
- **`run_commit.PIPELINE_OUTPUTS`** (owner run_commit.py:39): run_commit.py:41, :380; read only.
- **`freeze.GAME`** (owner freeze.py:65): frozen in each freeze's game/ (freeze.py:411-416); the backup copies that folder.
- **The `packs` lock** (owner shared_lock.py:14): freeze.py:372; world_run.py:835, :888, :1407, :1762, :1813;
  light_pass.py:250; pair_files.py:207; rebuildq.py:292, :662-665; tools/aws/land.py:53.
- **`status.json`** (owner nightly_backup.py, new): read by handoff.py only.

## Deletes
- None. No existing tool copies data off data/ or the disk; the rollback copies (pre-T*) hold the exact state before
  a run, which a nightly copy cannot, so they stay.

## What the player will see
Nothing: data tooling on her machine, no game text, no changelog item.

## Edit time and derived state
Edit time untouched (nothing runs in the game). Derived state: `current/` is a nightly copy by design and
`status.json` is the tool's own record; nothing in the game or pipeline reads either.

## Production files
- trainworld/tools/ops/nightly_backup.py#*
- trainworld/tools/ops/backup_task.ps1#*
- trainworld/tools/test_nightly_backup.py#*
- trainworld/tools/handoff.py#main#section_backup
- trainworld/pipeline/shared_lock.py (docstring)
- trainworld/docs/world-run.md ("Rules for any data run")

## Done command and tests
- `venv/Scripts/python.exe -m unittest trainworld/tools/test_nightly_backup.py`
- `venv/Scripts/python.exe -m ruff check trainworld/tools/ops/nightly_backup.py trainworld/tools/test_nightly_backup.py trainworld/tools/handoff.py`
- `node trainworld/checks/gates.mjs --change tooling`
- The builder cannot run tools/ops scripts or handoff.py (worker_allowlist.py:72, :78), nor touch the real backup
  folder or Drive; its runs are the test's temp folders. Fixture: the test's own small tree, shaped like
  data/frozen/<stamp>/{packs,game} and data/built (test_freeze_carry.py builds a freeze the same way).
- **After landing (orchestrator):** run `nightly_backup.py` once by hand detached (first disk copy, a few minutes;
  report the status line and free space), then the pack-file restore check from question 7, then register the task
  with backup_task.ps1 (if the permission check refuses it, as it did for Register-ScheduledTask in T-4166, she runs
  that one line). After her sign-in, start the first Drive upload by hand, detached, and check it the next morning.

## Estimate
t5933's first run (+358/-227) took about 37 min launch to landing (launches.jsonl, landings.jsonl); t5934 (+117/-57)
is the nearest in kind; Tooling agents' median is 12 min (agent_tokens.py stats), mostly smaller work. About 200
lines with the test: **60-75 min**, Gemini Neon.

VERDICT: simplest
edit time ok
derived state: the backup copy itself, by design; nothing reads it
visible: nothing
hers: the Google sign-in; the task registration if the permission check refuses it; whether raw sources also get a
disk copy (+21 GB on C:; I'd skip it)

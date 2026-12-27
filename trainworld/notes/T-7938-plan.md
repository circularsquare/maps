# T-7938: a release and closed tasks don't leave tens of GB on the drive

## The rule

**What a command can make again, or nothing can use, goes on its own, and each path is printed. What only a person can judge is listed, never deleted.**
Every removal goes through `disk.py`'s `_Prune.group` (it refuses a folder link and reads the whole group before deleting), never `shutil.rmtree`.

Today: `disk.py --prune` runs by itself once a day (`board/watch.py` `prune_check`, on `serve.py`'s tick) and prints only a count.

## Steps

1. **Publish builds hold packs as links.** `freeze.py build()` sets `TW_LINK_PACKS=1` always, not only with `for_check`.
   Safe: `vite.config.ts` `put()` unlinks before linking and copies if a link is refused; its one rewrite (`outlines.json`) is a new file (`wx`);
   pipeline writers replace files (`world-run.md`); `deploy.py` only reads `dist`, writing `.tmp`/`.part` then renaming; rclone uses `--checksum`;
   `serve.py` only reads. `gzip_to` does compare file times, but a Windows copy keeps the source's time too, so nothing changes.
2. **`deploy.py` removes `publish/<data_v>/{bin,gz}`** (`data_v`, not `--version`) when this run uploaded them: not `--dry-run`, not `--skip-data`, the
   three `rclone copy` calls exit 0, `record_upload` returns True and `require_data` (reads the data back from R2) passes. `record_upload` returns
   nothing today: it returns False only when the record failed (True when there is no freeze to record). Remove through `disk._Prune.group` with
   cutoff `float("inf")`, since the folders are minutes old. Any failure keeps them (`--resume` rebuilds them anyway).
3. **Old publish builds**, a new step in `prune_all`. Look only at `publish/*/dist` with a `build.json`. Keep:
   - the live build: first of `builds` in `trainsworld/builds.json` at the website's HEAD;
   - the beta's, while `trainsworld/beta/beta.json` there says active: first of `unranked` in `trainsworld/beta/builds.json`;
   - the newest build of the release before the live one (labels in `tools/feedback-inbox/builds.json`);
   - anything built after the live one (a release waiting for her yes), and anything built in the last 2 days;
   - any `publish/<stamp>` that holds, or lies under, a `served.json` folder (checked both ways).
   Everything else goes, its `starts/` with it. **Any of these sources missing or unreadable, or the live build not found: every build stays.**
   Read `served.json` directly (`serve.py`'s `load()` turns a bad file into an empty list).
   Age is the build id's time, never file times (linked packs carry the data's old dates), so `group` gets cutoff `float("inf")` here.
   Rollback needs no local build (`publish.md`: website and R2). The one before stays for the speed comparison (`perf_compare.mjs` `findBuild`).
   A folder holding only `bin`/`gz` goes after 7 days.
4. **Browser profiles and recordings in scratch** (`_Prune.scratch`). A profile is a folder with `Local State` (or `prefs.js` and `times.json`).
   A recording is `*.heapsnapshot`, `*.heapprofile`, `*.cpuprofile`. Each goes 2 days after its newest file, at any depth, even if docs, tools,
   checks or `DECISIONS.md` name its folder. The walk never enters a folder link.
   **A whole top folder of scratch stays, profiles and all,** when a handoff file or an open task's note names it, its path holds an open task's number
   (any 3-5 digit run that is a `TASKS.md` heading), `served.json` lists something in it, or a tree of that name exists.
   The rest of a scratch folder follows today's 7-day, not-named rule.
5. **Close the holes that lose files.**
   - `_scratch_references` also reads `notes/handoff.md` and `notes/handoff-world.md`, where "don't delete" is written. It reads neither today.
     Either one missing or unreadable, or `served.json` unreadable: nothing in scratch goes.
   - `.save` and `.md` in scratch stay, with their parent folders: `_walk` takes `keep_suffixes`, passed only by `scratch()`
     (publish builds' `.save` files and old session transcripts' `.md` still go).

   **What happened to `scratch/t6846/pyosmium`** (read from the code; the daily run logs no paths): handoff-world.md named it with "don't delete",
   which the rule never reads. The "matching tree" line spared it while tree t6846 existed. T-6846 being open did not count, as nothing
   looks at task numbers. With the tree removed on 12-26, the next daily run took it (its newest file must by then have been over 7 days old).
6. **Speed-test builds**, in `disk.py` like the rest: a `perfbench/dist/<label>` whose folder time (touched on each use) and newest file are both over
   3 days old goes through `_Prune.group`. `perf_bench.mjs` loses `pruneDists`, the `prune` command, the call in `build()` and their comments.
7. **Undo copies: listed, not expired.** `world-run.md` lets a backup go once a later state is checked clean, not by age, and `handoff-world.md`
   ties each one to a check (pre-T7774: Düsseldorf and Munich; pre-T6921: the next light pass). Queue jobs already drop their own.
   `prune_all` prints each `data/work/pre-*` with size and age. The world data orchestrator decides and deletes, as now. No doc change.
8. **Log.** Live runs append each deleted path to `artifacts/trainworld/disk-prune.log`, `deploy.py`'s removals too. `traps.md` gets a heading
   `## What goes from the drive by itself` with these rules; `publish.md` "Publishing the game" says a good upload removes its copy.

## What each step saves (figures from the 12-26 list)

| Step | Saves |
|---|---|
| 1 | about 6.8 GB per publish build, while the data is unchanged (a rebuilt pack keeps its old version alive through the link; step 3 ends that) |
| 2 | 3.3 GB per release |
| 3 | up to about 7 GB per old build; 0 today (only the live one is left) |
| 4, 5 | most of about 9 GB, within 2 days of the last use |
| 6 | about 2 GB, without waiting for a speed test |
| 7 | 0 by itself; the list makes them visible (pre-T7774 shows 8.5 GB) |

## How it is proved

- `test_disk.py` (cites `traps.md` "What goes from the drive by itself"): publish folders (live, beta, one before, candidate, served both ways,
  unlisted old, each source unreadable, linked source file survives); profile and recording in closed, open-task and named folders;
  **a folder named only in `notes/handoff.md`, and one only in `notes/handoff-world.md`, survive with no tree; a missing handoff file
  keeps everything**; `.save`/`.md` survive in scratch only; a link inside a profile keeps its group; speed-test builds; dry run deletes nothing.
  The existing scratch test's setup gains the two handoff files and a `served.json`.
- `test_freeze_carry.py` (fake Vite build; cites `publish.md` "Publishing the game"): `TW_LINK_PACKS=1` for a publish and a check build,
  `TW_CHECK_BUILD` only for the check.
- `test_deploy_beta.py` (same heading): staging under `data_v` removed after a good upload; kept when the record or `require_data` fails,
  on `--dry-run` and on `--skip-data` (rclone faked).
- A worker may not run `test_disk.py` or `disk.py` (`worker_allowlist.py` refuses `tools/ops/`). **The orchestrator runs both before landing**, from the maps root:
  - `venv\Scripts\python.exe .tw-trees\<tree>\trainworld\tools\ops\test_disk.py`
  - `venv\Scripts\python.exe .tw-trees\<tree>\trainworld\tools\ops\disk.py --prune --dry-run > artifacts\trainworld\review\T-7938-dryrun.txt`
- Read that list line by line: the daily run is live as soon as it lands. No path a handoff file names may be in it, `scratch\treesweep-2026-12-23` above all.
- At the next release: free space before and after `freeze.py build` and `deploy.py`.

## Risks

- **A wrong delete runs unattended.** Unknown or unreadable means keep; read the dry run first.
- A later pipeline writer that rewrites a pack in place would now also change a publish build. The same rule already protects freezes and 8800.
- A publish build's `packs/real/*.save` and `starts/*.save` are build output and go with it: the one exception to "never a .save".
- A kept test profile holds saves in its browser storage, not as `.save` files; those go with the profile.
- Old builds cannot be remade exactly. An older release to compare against is then gone.
- A doc or closed note may point at a removed recording.
- A folder someone means to keep, but names nowhere the rule reads, still goes after 7 days.

## Production files

- `trainworld/pipeline/freeze.py#build`
- `trainworld/pipeline/test_freeze_carry.py#*`
- `trainworld/tools/deploy.py#main`
- `trainworld/tools/test_deploy_beta.py#*`
- `trainworld/tools/ops/disk.py#*`
- `trainworld/tools/ops/test_disk.py#*`
- `trainworld/tools/perf_bench.mjs#*`
- `trainworld/docs/orchestrator/traps.md`, `trainworld/docs/orchestrator/publish.md`

`freeze.py` is world data's file: its orchestrator agrees to step 1 (and to the list in step 7) before the build starts.
About 200 lines with tests, about an hour. Opus: a wrong keep rule is quiet and costly. Changelog: none.

## World data's answer, 12-26
Steps 1 and 7 are fine with world data: nothing edits a pack in place or needs a build to be a separate copy; pack writers swap in a finished file. For step 4 two folders must stay and be looked for in the dry run's list: `artifacts/trainworld/scratch/t6846/pyosmium` (the hotel reader runs from it) and `artifacts/trainworld/scratch/treesweep-2026-12-23/t6846`; handoff-world.md names both.
Since then `t6846/pyosmium` was found already gone (step 5). The treesweep folder is still there, and step 5 keeps it.

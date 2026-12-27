1.
VERDICT: simplest
Reuses `TW_LINK_PACKS=1` in [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L859-L862), cleans staging right after verified upload in [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L879-L909), and extends [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L231-L262) (`_Prune.group` / `prune_all`) instead of adding a second cleanup tool or keeping copy-vs-link paths side by side.
rule: anything a command can rebuild or nothing can use is deleted automatically (and logged) while anything needing human judgment is only listed; exceptions: publish builds' `packs/real/*.save` and `starts/*.save` go with the build (keep: build output, not player saves), and browser profiles' IndexedDB storage goes with the profile (keep: test profiles, not `.save` files).

2. edit time ok — touches only release/ops tooling (`freeze.py`, `deploy.py`, `disk.py`, `perf_bench.mjs`, orchestrator docs); no sim or app code.

3. derived state: none — each pass reads the existing sources of truth (`trainsworld/builds.json` at website HEAD, `tools/feedback-inbox/builds.json`, `served.json`, `TASKS.md`, `notes/T-*.md`, `.tw-trees/`) without caching or mirroring them.

4. visible: as asked — ops/release tooling only; no player-visible changes (`Changelog: none`).

5. limits: ok — no fixed speed/memory stop rule, no removed penalty/rule/test limit, no track rule rows.

6. gaps:
- **Worker allowlist refuses `test_disk.py`, `disk.py --prune --dry-run`, and `perf_bench.mjs prune`**: [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L92) (`REFUSED_DIRS = ("ops", "aws")`), [lines 554-558](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L554-L558), and [line 644](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L644) block running any script or `-m unittest` under `tools/ops/`; [lines 77, 91, 356, 559](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L356) block `perf_bench.mjs prune`. (`test_freeze_carry.py` and `test_deploy_beta.py` are allowed.) The plan must state that the orchestrator runs `test_disk.py`, `disk.py --prune --dry-run`, and `perf_bench.mjs prune --dry-run` before landing.
- **Step 6 (`perf_bench.mjs prune`) bypasses `_Prune.group` and breaks test isolation**: contradicts plan line 6 ("Every removal goes through `disk.py`'s `_Prune.group`..."). [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs#L192-L200) uses `statSync` (follows junctions/symlinks) + `rmSync(p, { recursive: true, force: true })`, skips `disk-prune.log`, and hardcodes `MAPS` (`artifacts/trainworld/perfbench/dist`), ignoring `prune_all(maps_root=...)` in [test_disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/test_disk.py#L36-L37). Fix: either prune `perfbench/dist` inside `disk.py` via `_Prune.group`, or give `perf_bench.mjs prune` a root/dir override, `lstatSync`/reparse-point refusal, and log integration.
- **Step 2 (`deploy.py`) path, `record_upload` status, and removal helper**: [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L806) stages into `os.path.join(STAGE, data_v, "bin")` and `"gz"`, not `a.version` (differs when `--data-prefix` is passed); [record_upload](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L468-L476) catches `(OSError, ValueError)` and returns `None`, so "once `record_upload` passed" needs a boolean return (or explicit note); and `deploy.py` doesn't import `disk.py` (using `_Prune.group` on freshly created `bin`/`gz` needs a no-age cutoff so `info.st_mtime >= cutoff` doesn't skip them, and must be gated on `not a.skip_data and not a.dry_run` after `require_data`).
- **Step 3 (`publish/`) keep-rule details**:
  - Beta's `trainsworld/beta/builds.json` stores stamps under `"unranked"` (`"builds": []`) and active state lives in `trainsworld/beta/beta.json` (`{"active": true}`, [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L489-L521)); plan line 19 should specify `"unranked"[0]` when `beta.json` is active.
  - Plan line 22 ("anything under a `served.json` folder") misses when `served.json` lists `publish/<stamp>/dist`: `publish/<stamp>` is the *parent* of the served folder, not under it — check both `is_relative_to` directions. Also add "`served.json` unreadable" to line 23's fail-closed list, and consider reading `served.json` in `scratch()` too ([served.json](file:///C:/Users/anita/projects/maps/served.json#L99-L101) currently lists `artifacts/trainworld/scratch/t7600/s2/tourists`).
  - Clarify what `cutoff` Step 3 passes to `_Prune.group` (plan line 24 says age is the build id's time, never file times, while [_walk](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L139) still checks `info.st_mtime >= cutoff`).
- **Step 5 (`_walk` skip for `.save`/`.md`) must be scoped to scratch**: putting the skip unconditionally in [_walk](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L127-L142) would conflict with plan line 64 (`publish/*/dist/packs/real/*.save` and `starts/*.save` go with the build) and prevent pruning `.gemini/antigravity-cli/brain/*.md` in `transcripts()`. Pass an opt-in `keep_suffixes=(".save", ".md")` only from `scratch()`.
- **Doc heading for new tests**: plan lines 52–56 don't name the docs heading each new test comment in `test_disk.py`, `test_freeze_carry.py`, and `test_deploy_beta.py` will cite.

## Safety audit (what could be deleted that shouldn't be)

- **Folder links / junctions into shared `app/node_modules` or `data`**: prevented in `disk.py` by **plan lines 6, 30** (`_Prune.group` / `_inspect` refuses reparse points; scratch walk never enters a folder link). **Missing/bypassed** in Step 6 (**line 33**: `perf_bench.mjs prune` uses `statSync` + `rmSync`) and unspecified in Step 2 (**line 16**: `deploy.py` doesn't import `disk.py`).
- **Hard-linked packs changed in place**: prevented by **plan lines 12–15** (verified: [vite.config.ts](file:///C:/Users/anita/projects/maps/trainworld/app/vite.config.ts#L43-L52) unlinks before linking; `outlines.json` uses `wx`; [deploy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/deploy.py#L326-L329) writes `.tmp` and replaces; [freeze.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/freeze.py#L932-L934) runs `check(path)` after Vite).
- **Live build or one a rollback needs**: prevented by **plan lines 19–21, 23, 25** (keeps live build, active beta, newest build of prior release, anything built after live or within 2 days; fails closed if website/labels unreadable or live not found; rollback uses website git + R2, no local build). Fix beta `"unranked"` / `beta.json` detail on line 19.
- **A build `served.json` lists**: **plan line 22**, but incomplete — must match parent-of-served (`publish/<stamp>` when `served.json` names `publish/<stamp>/dist`), fail closed if `served.json` is unreadable (missing from **line 23**), and `served.json` is not checked in `scratch/` (missing from **lines 29–31**).
- **`.save` and `.md` files**: prevented in scratch by **plan line 32** (with explicit build-output exception at **line 64**). Must be opt-in per caller so Step 3 and `transcripts()` aren't broken.
- **An open task's or running program's folder**: open task prevented by **plan lines 29–30** (`TASKS.md` 3–5 digit id in path, open task's note naming scratch folder, or matching `.tw-trees/<name>`); running program prevented by **lines 21, 26, 28, 31** (2-day / 7-day newest-file / build-id ages + Windows locks in `_Prune.group`). Gap in Step 6 (**line 33**): `perf_bench.mjs prune` checks only top-level dir `mtime`, not newest descendant.
- **A release half uploaded**: prevented by **plan lines 16–17** (staging removed only after all three `rclone copy`, `record_upload`, and `require_data` pass in the same run; never on `--dry-run`, `--skip-data`, `--verify`, or failure), **line 21** (dist built after live / within 2 days stays), and **line 26** (`bin`/`gz`-only folder stays 7 days). Fix `data_v` vs `version` and `record_upload` return value in Step 2.

## Goals

T-7938 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L551).
goals: none further away

CHECK: PASS WITH FIXES

## Fixes taken into the plan

All held against the code and are in `T-7938-plan.md`:
- Worker allowlist: the orchestrator runs `test_disk.py` and the dry run; exact commands given.
- Speed-test builds: pruned in `disk.py` through `_Prune.group`, folder time and newest file both checked; `perf_bench.mjs`'s own prune goes.
- `deploy.py`: `data_v`, `record_upload` returns yes or no, no age cutoff, never on `--dry-run` or `--skip-data`.
- Publish builds: beta `unranked` with `beta.json`; `served.json` checked both ways and in scratch; any unreadable source keeps everything; cutoff stated.
- `.save`/`.md` skip is opt-in from `scratch()` only.
- Doc headings for the new tests named.

Added after the check: the handoff files are read (cause of the `t6846/pyosmium` loss), and an open task's number keeps its scratch folder.


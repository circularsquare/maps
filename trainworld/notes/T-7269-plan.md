# T-7269 plan: every trainworld store has a bound, and a job that already runs keeps it

**Call made mid-build, 12-20 20:16 (orchestrator, to t7269):** Your tree's rebase onto master stopped on conflicts with T-7268 (nightly standing checks) and T-7272 (landing checks table) in trainworld/board/watch.py and trainworld/checks/agent-tree.mjs. Resolve them keeping both sides' behaviour (agent-tree.mjs must stay under its line limit; T-7272 moved the landing checks to checks/landing-checks.mjs), then node trainworld/checks/agent-tree.mjs continue t7269. Rerun your own tests, ruff and gates, and report Fate: done.

Written 12-20 against master cbfa6204b, after T-7271 landed (9eca55e54: daily prune of week-old Gemini/Claude
transcripts and three-day-old Rust incremental folders; its first run freed 38.1 GB, C: 91.5 -> 127.6 GB).
Fresh disk scan (diskmap/data.js, 19:07 local): **C: 87.8 GB free**, 40 GB lost again in about 90 minutes. Nothing was deleted.

**Differs from her words, plainly:** Temp\claude session scratch and edit diffs (not transcripts) go after 2 days, not 7.
That is her standing 2-day rule for session scratch (notes/T-4088.md, 11-23, "standing rule, no ask"); T-7271 put them
under the 7-day transcript age. Everything else is what she asked: trainworld stores only, nothing outside them.
**Goals (GOALS.md):** none made less true. **Track rules:** 0 rows added, 0 removed.

## Where the space goes now (scan, real bytes, hard links counted once)
| Store | GB | Bound today |
|---|---:|---|
| `.tw-trees/*/trainworld/sim/target` (17 trees; 4 have a worker) | 65.9 | `park` hourly, but only after **6 h** with nothing written: 12 trees with no worker hold ~45 GB |
| Trees of archived tasks (t5900, t6305, t6431, t6438, t6457, t6479, t7104, t7223, t7264) | ~1.5 | none |
| `maps/.git/objects` loose | 7.8 | none in practice: 19,240 unreachable loose objects (7.4 GB of 400 MB blobs from 12-16 07:54) pass `git prune --dry-run --expire=1.day.ago`, plus 0.4 GB `tmp_obj_*` garbage. A `gc.pid` from 12-16 07:57 with a dead pid: Windows runs auto-gc in the foreground of `git commit`, and a tool timeout likely kills it before its prune step |
| Temp\claude (`bash-edit-diff` 2.5 written today, `s` 0.65) | 3.2 | T-7271, 7 days: ~2.5 GB/day x 7 = ~17 GB steady |
| `artifacts/trainworld/world_run` (727 batches) | 6.9 | none (T-4088 trimmed by hand) |
| `artifacts/trainworld/scratch` (1,612 folders, 1,574 with no tree) | 5.4 | none |
| Temp `tw-vite-cache` 2.9, `tw-*`/`t7080-master-*` profiles 1.1, test temp leaks (311 `drives-test-*`) | ~4.5 | none (`staleTempProfiles` only warns in smoke.mjs) |
| Already bounded, no change: `data/raw/osm` 10.9 (osm_sweep 15 GB cap), `data/built/solve` 4.4 (solve_stage), `data/work/pre-*` (rebuildq keep 2), `data/frozen` (KEEP 3), perfbench dists (`pruneDists`), `tw-sim-cache` (keep 2), `.gemini/antigravity-cli` 5.5 + `.claude/projects` 3.6 (T-7271, 7 d), `_seed` + main `sim/target` incremental (T-7271, 3 d), backups `old/` (KEEP 7) | | |
| One copy each, kept: `release/v0.5.0.4` 6.9 (the cut), `.tw-snap` app/dist 7.0 (8800), backups `current/` 18.5 (by design, T-6160) | | |
| Not bounded, slow, left: `artifacts/trainworld/t*` task folders (1.8 GB over 30 d), `data/work/t2667` 0.7, backups `keep/` 6.8 | | see Asks |

## 1. Simplest model and invariant
- **Invariant: every growing trainworld store has one age limit and is enforced by a job that already runs (the watch's
  hourly `park` or its daily `disk.py` prune). Past its limit an entry goes unless something live names it: a worker
  (live_trees), an open task or doc that names the path, or unlanded files in a tree.**
- The keep sets are read from their one owner each pass (live_trees.py, TASKS.md/docs, ARCHIVE.md + launches.jsonl,
  `removeRefusal`); no new list is stored.
- Why nothing simpler: one blanket age over `artifacts/` would delete test-scene saves (docs/test-scenes.md:59-69 names
  `scratch/t7261/fetched/...`), the orchestrator's planner brief, and world-run reports notes link. Each exception below is one of those.
- Her 12-20 "if we're rewarming the incremental build folders why do you care about deleting them?" settles the trade:
  a tree's Rust target goes an hour after its worker stops; the cost is a 1-3 minute rewarm when it builds again.

## 2. Two landings (each about 45-60 min, Astra, like T-7271)
**Landing A, T-7269 "Idle trees, git and session scratch stay in bounds" (~55 GB now, the bulk):**
- `checks/park.mjs`
  - `PARK_HOURS` 6 -> 1. The live-worker check stays the main guard; the hour covers a run live_trees can't see and a build mid-compile.
  - `parkTrees` takes two callbacks from agent-tree.mjs: `closed(name)` (the newest launches.jsonl row with `tree == name`
    exists and every task in it is archived, `isArchived`) and `remove(name)`. A tree with no live worker, closed, and
    `removeRefusal` null is removed and printed `removed <name>: task closed, nothing unlanded`. Refused: `keep <name>: task closed but N files not on master`.
- `checks/agent-tree.mjs`
  - `removeTree` throws instead of calling `fail` (the CLI `remove` and the finish round catch and fail as now), so a park pass survives one bad tree.
  - `main` `park` passes `closed` and `remove`; the usage line at the top says 1 h and closed trees.
- `tools/ops/disk.py`
  - `CLAUDE_TEMP_DAYS = 2` for `Temp\claude` in `_Prune.transcripts` (`.claude*/projects` and `.gemini/antigravity-cli` stay at 7).
  - New `_Prune.git(root)` run by `prune_all`: `git prune --expire <gc.pruneExpire>` (read from git config,
    default `2.weeks.ago`; never called without `--expire`), then `git gc --auto --quiet`, each with its own timeout.
    Freed bytes = loose-object bytes before minus after. Dry run lists `git prune --dry-run` lines instead.
- `board/watch.py`: `park_check` also passes `removed ` lines through; docstrings say 1 h. No schedule change.
- Docs: `docs/orchestrator/traps.md` "Low disk" (see Deletes); `docs/ops-checks.md` worktrees row (closed clean trees now go by themselves).

**Landing B, new task "Scratch, world-run and temp leftovers prune themselves" {after:T-7269} (~6-9 GB now, ~2 GB/day of growth):**
- `tools/ops/disk.py`, same `_Prune` helper, new roots in `prune_all`:
  - `_Prune.scratch(maps_root)`: `artifacts/trainworld/scratch/<name>` whose newest file is older than 7 days, unless a
    `.tw-trees/<name>` exists or `scratch/<name>` is named in TASKS.md, DECISIONS.md, docs/, tools/, checks/, or a
    `notes/T-<id>*.md` of an open task (ids from TASKS.md). Read each pass; the dry run prints why each kept one stays.
  - `_Prune.world_runs(maps_root)`: a batch folder whose newest file is older than 7 days keeps only `report.txt` and `report.json`.
  - `_Prune.temp(temp)`: Temp entries `tw-*`, `playwright-artifacts-*` and `t<digits>-*` older than 2 days, and each child of
    `tw-vite-cache` older than 2 days. Never `tw-sim-cache` (simbin owns it, under its lock) or `tw-frozen-*` (holds
    junctions into data; simbin.drop_linked owns it). The reparse walk already skips any entry holding a junction.
- `pipeline/test_market_drives_join.py` `RecipeChangeInAStep.build`: `addCleanup` for its temp folder (311 left today).

**Stop rule (both):** the unit tests below pass; the dry runs list no path under `trainworld/data`, any `memory` folder,
`.gemini/antigravity/`, `tw-sim-cache`, `tw-frozen-*`, a tree with a live worker, or a scratch folder a doc names.

## 3. Readers (grep) and owners
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `PARK_HOURS`, `parkVerdict`, `parkTrees` | park.mjs:6, :33, :41, :50; agent-tree.mjs:26, :61, :1802, :1981; park.test.mjs:7, :13-21; watch.py:30, :352-359, :528 | park.mjs |
| `removeTree` / `removeRefusal` / `busyRefusal` / `isArchived` | agent-tree.mjs:601, :609, :617, :1528, :1743, :1989 | agent-tree.mjs |
| tree -> tasks | run_history.py:41 `LAUNCHES`, :482 `record_launch` | tasks.py launch (launches.jsonl) |
| `prune_all`, `TRANSCRIPT_DAYS`, `_Prune.transcripts` | disk.py:31, :244-264, :290-298, :312; watch.py:345-348; test_disk.py:34-35 | disk.py |
| git object store | worker_allowlist.py:94 (workers may not gc/prune; the watch is not a worker); `.git/config` gc.pruneexpire=1.day.ago | git config |
| scratch folders | twpaths.py:167; worker_allowlist.py:225-252; brief.py:368, :439; builder.py:265; claude_agent.py:241; gemini_agent.py:471; tree_guard.py:42; gtmdview_plan.py:36; docs/test-scenes.md:59-69; docs/orchestrator/agents.md:9, :118; docs/orchestrator/landing.md:104-105; docs/orchestrator.md:178; docs/orchestrator-world.md:69; DECISIONS.md:30; TASKS.md:231, :321, :693, :1231, :1384 | twpaths.scratch |
| world_run batch folders | run_report.py:58; aws/land.py:8; aws/wavepack.py:70 (packs a recent batch's logs) | world_run.py |
| Temp `tw-*` | lib.mjs:63 `tempProfile`, :75 `staleTempProfiles`; smoke.mjs:21, :316-317; play.mjs:275, :473; dev-nowatch.mjs:19; simbin.py:21, :193, :311; testroot.py:26 | each creator; disk.py prunes leftovers |

## Deletes
- Landing A: the manual low-disk procedure in `docs/orchestrator/traps.md` ("clear to at least 60 GB ... What can go:
  notes/T-4088.md") becomes: a low-disk line means a store broke its bound; run `disk.py --prune --dry-run` and the scan, and file the store.
  notes/T-4088.md "Next round, quick" gets one line pointing at the prune.
- Landing A: the "6 h" wording in park.mjs, agent-tree.mjs:26 and watch.py:352.
- Landing B: `staleTempProfiles` (lib.mjs:74-85) and smoke.mjs's stale-profile WARN (:315-317) and its import; play.mjs:275's comment.
- Nothing old is kept beside the new rules.

## What the player will see
Nothing. Tooling only; no game code, player text or changelog item.

## Not asked for
- Lower the watch's "disk: low" line from 30 GB to 100 GB for the orchestrator only (no chime for her), so a store outside its bound shows weeks earlier?
- `artifacts/trainworld/t<id>` task output folders of archived tasks older than 30 days (1.8 GB now, slow growth): prune them too? Notes link some as evidence.
- (Codex transcripts, 1 GB, were asked in T-7271's plan; not repeated.)

## 6. Edit time
No game code. Park walks idle targets once an hour as now; the daily prune adds one git prune and a scratch name scan
(one regex over TASKS, DECISIONS, docs, tools, checks and open tasks' notes, a few MB).

## 7. Derived state
None. Keep sets are read fresh each pass from their owners.

## 8. Production files
- A: `trainworld/checks/park.mjs#PARK_HOURS#parkTrees#parkVerdict`, `trainworld/checks/agent-tree.mjs#removeTree#main`,
  `trainworld/checks/park.test.mjs#*`, `trainworld/tools/ops/disk.py#CLAUDE_TEMP_DAYS#_Prune#prune_all#main`,
  `trainworld/tools/ops/test_disk.py#*`, `trainworld/board/watch.py#park_check`, `trainworld/board/test_watch.py#*`,
  `trainworld/docs/orchestrator/traps.md`, `trainworld/docs/ops-checks.md`, `trainworld/notes/T-4088.md`
- B: `trainworld/tools/ops/disk.py#SCRATCH_DAYS#RUN_DAYS#TEMP_DAYS#_Prune#prune_all`, `trainworld/tools/ops/test_disk.py#*`,
  `trainworld/checks/lib.mjs#staleTempProfiles`, `trainworld/checks/smoke.mjs#*`, `trainworld/checks/play.mjs#*`,
  `trainworld/pipeline/test_market_drives_join.py#RecipeChangeInAStep`

## 9. Done commands and tests
- Fixtures: test_disk.py's `PruneTest.setUp` temp home/temp/maps (every call passes all three, T-7271 check gap 5);
  park.test.mjs's `old` use objects; remove.test.mjs's temp repo for removal; a temp git repo for the git step.
- Tests must show. A: park parks a no-worker target last written 2 h ago and keeps one written 30 min ago; a closed tree
  with nothing unlanded is removed, one with unlanded files is kept and named, one with a worker or no launches row is
  kept; an unreachable blob aged 2 days goes and a fresh one stays, and `git prune` is never run without `--expire`;
  Temp\claude goes at 2 days while `.claude/projects` keeps until 7. B: an old scratch folder goes; one named in a doc,
  in an open task's note, or with a tree stays; an old batch keeps only its reports; `tw-sim-cache`, `tw-frozen-*` and a
  junction-holding `tw-*` stay.
- Commands: `venv/Scripts/python.exe -m unittest trainworld/tools/ops/test_disk.py trainworld/board/test_watch.py`;
  `node --test trainworld/checks/park.test.mjs trainworld/checks/remove.test.mjs`; `node trainworld/checks/agent-tree.mjs park --dry-run`;
  `venv/Scripts/python.exe trainworld/tools/ops/disk.py --prune --dry-run`; `node trainworld/checks/gates.mjs --change tooling`.
- After landing (orchestrator): run park and `disk.py --prune` once, then the scan; report free GB (expected about 140 after A, 145-150 after B).

## 10. Estimate and builder
- Similar: T-7271 (disk.py prune, +276/-22, landings.jsonl:1325, Astra; Tooling median 6 min an agent run, agent_tokens stats).
- A: about 150 lines, **45-55 min**. B: about 150 lines, **45-55 min**. Builder: Astra (owns disk.py since T-7271).

## Asks for Anita
- Local nightly backups keep 7 days of `old/` on C: as well as on Drive: keep 2 locally (Drive still keeps 7)? Frees about 4.7 GB, `nightly_backup.py` `_prune_disk_old`.
- `C:\Users\anita\backups\trainworld\keep\world-before-2026-12-09` (6.8 GB, a hand-kept copy of the world before 12-09): still wanted?

VERDICT: simplest

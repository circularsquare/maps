# T-7271 plan: each disk store prunes itself

**Call made mid-build, 12-20 12:15 (orchestrator, to t7271):** Orchestrator 10: the Neon review of your delete rules asks for 4 fixes: trainworld/notes/T-7271-review.md. Check each against the code and fix the real ones; any doubt about a delete resolves toward not deleting. Then the unit tests, a fresh full dry run (list its totals and any path in a protected place), gates, report. Don't run it for real.

Revised 12-20 after the Opus plan check ([T-7271-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7271-check.md)) against master. One landing, Astra.

## Calls before building (orch 10, from round-2 check, VERDICT: simplest, gaps 1-4)
1. Age counts file mtimes only, never folder mtimes (seed copies make dead hash folders look fresh).
2. Rust `incremental/<name>` entries are grouped across every target (seed, main `sim/target`, every tree): the newest file in any copy decides, and the name goes from all targets together. Accepted cost: after 3 days with no Rust build anywhere, the next build re-warms in 1-3 minutes.
3. `_seed/target` is pruned only while holding `seed.lock` with no live readers (reuse agent_cargo.py's lock and reader helpers); otherwise the seed is skipped that pass.
4. The dry run lists every path it would delete and every one it skipped with the reason; the root defaults to `twpaths.maps()` so a dry run in a tree still sees the real seed.
- **Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)):** none made less true. The `{goal:P1}` tag on T-7271 is priority P1 mistyped as a goal; this plan does not touch edit wait.
- **Track rules ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md)):** 0 rows added, 0 removed.
- **What master already does:** [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py) already runs `park_check()` hourly (`PARK_EVERY = 3600`); `pipeline/osm_sweep.py` and `pipeline/solve_stage.py` already prune finished OSM/solve stages.
- **Scope:** this landing covers the two biggest growing stores (~50–65 GB: Gemini/Claude transcripts + Rust incremental build hashes). Remaining stores from [T-7269.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7269.md) (scratch on tree/task close, Vite/Playwright temp caches, `world_run` logs, `git gc --auto`) stay separate follow-ups if still needed after the first run.

## 1. Simplest model and invariant
- **One age-based helper** in [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py) deletes any entry whose newest file is older than `N` days, run daily (`PRUNE_EVERY = 86400`) from [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py) like `park_check()`:
  - **Transcripts & temp (`TRANSCRIPT_DAYS = 7`):**
    - `~/.gemini/antigravity-cli/conversations/` (grouping each `<id>.db` with its `<id>.db-wal` and `<id>.db-shm` companions by newest mtime and deleting the group together) and `~/.gemini/antigravity-cli/brain/` — **never** touching `~/.gemini/antigravity/` (Anita's own Antigravity app and uploaded screenshots). Note: [T-7269.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7269.md) measured `.gemini` as 18.3 GB total without splitting `-cli` vs app; `--dry-run` before the first live run will show the exact `-cli` share.
    - `~/.claude/projects/<proj>/*` and `~/.claude-2/projects/<proj>/*` — **never** touching any `memory` directory (case-insensitive) and never removing a `<proj>` directory unless completely empty after pruning.
    - `%TEMP%/claude/`: one level inside `s/`, `bash-edit-diff/`, and each `C--*` project folder (removing a `C--*` folder only when empty; keeping `s/` and `bash-edit-diff/`), plus direct top-level entries (`cache-break-state-*.json` and hex session dirs).
  - **Rust incremental hashes (`INC_DAYS = 3`):**
    - Direct children of every `*/incremental/` and `*/*/incremental/` folder under `.tw-trees/_seed/target`, `trainworld/sim/target`, and each `.tw-trees/<tree>/trainworld/sim/target`.
- **Safety invariants (never violated):**
  - **Reparse points:** before deleting any entry that passed the age check, run a **full** recursive walk (`has_reparse`, matching [delete.py](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4088-tools/delete.py)) checking `os.lstat(p).st_file_attributes & 0x400`. If the entry or anything inside it is a junction/symlink, skip the whole entry and count it as skipped. (The mtime check stops early on the first fresh file, so it never doubles as the junction scan.)
  - **Protected paths:** never touches `trainworld/data/` (including `pre-T5548`), `memory` folders under `.claude*/projects`, `~/.gemini/antigravity/`, or worktrees themselves. Locked/in-use files are skipped cleanly without failing the pass.
- **Why nothing simpler works:** rustc writes a fresh session dir on every compile and robocopy preserves mtimes when seeding, so age alone keeps active hashes across all `CHECKS` feature sets warm without locks, prefix parsing, keep-N counts, or edits to `agent_cargo.py` / `agent-tree.mjs`. Accepted trade-off: an agent idle >7 days loses `--resume` (its tree diff, notes, and `agent-tokens.jsonl` rows remain intact), and paused orchestrators (`isochrone`, `trackdepth`, `transituniversalis`) lose >7d transcripts (their `handoff.md` holds their state; mention in the report to Anita).

## 2. Places that change
- **[disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py)**
  - Add `TRANSCRIPT_DAYS = 7`, `INC_DAYS = 3`, `_has_reparse(path)` (full `os.walk` + self `lstat` checking `0x400`), `_is_older_than(path, cutoff)` (early-exit walk returning `False` as soon as any file/dir mtime >= `cutoff`), and `_remove_entry(path, dry_run)` (size tally + read-only chmod retry on Windows, skipping locked files).
  - Add `prune_entries(paths, days, *, dry_run=False, skip_names=(), now=None)`: the single helper that checks age, runs `_has_reparse` on old entries, and deletes them; returns `(removed, freed_bytes, skipped)`.
  - Add `prune_all(*, home=None, temp=None, maps_root=None, transcript_days=TRANSCRIPT_DAYS, inc_days=INC_DAYS, dry_run=False, now=None)`: collects the transcript roots (with SQLite `.db`/`-wal`/`-shm` grouping in `antigravity-cli/conversations`, `memory` protection in `.claude*/projects`, one-level-deeper `Temp/claude/{s,bash-edit-diff,C--*}`) and Rust `incremental/` roots under `_seed/target`, `trainworld/sim/target`, and `.tw-trees/*/trainworld/sim/target`, and runs `prune_entries` over them.
  - `main`: add `--prune`, `--dry-run`, `--days`, and `--inc-days`; when `--prune` is set, run `prune_all` and print a one-line summary (`pruned N entries, X.Y GB freed (M skipped)`).
- **[watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py)**
  - Add `PRUNE_EVERY = 86400` and `prune_check()`: calls `disk.prune_all()` and returns `"prune: ..."` only when `removed > 0` or `freed_bytes > 0` (else `None`).
  - `tick`: run `prune_check()` when `now >= due.setdefault("prune", now + PRUNE_EVERY)`, advance `due["prune"] = now + PRUNE_EVERY`, and send to `("main",)` with `backlog=False`. Update module docstring.
- **Tests:**
  - New [test_disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/test_disk.py): show `prune_all` deletes >7d transcripts in fake `.gemini/antigravity-cli/{conversations,brain}`, `.claude/projects/<p>`, `.claude-2/projects/<p>`, and `Temp/claude/{s/*,bash-edit-diff/*,C--*/*,top-level}` plus >3d Rust `*/incremental/*` dirs in `_seed`, main `sim/target`, and a tree; keeps entries with a fresh nested file; deletes `.db` + `-wal` + `-shm` together and keeps all three if `-wal` is fresh; **never** deletes `memory/` or `MEMORY/` or its parent `<proj>`, nor `.gemini/antigravity/`; skips an entire old folder when a nested directory is a junction/symlink (verified by mocking `_has_reparse` or creating a real directory junction in temp); and honors `dry_run`.
  - [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py): patch `prune_check` in every existing `tick()` test (and patch `park_check` in `test_idle_repeats_for_changed_work_or_hour_but_not_free_cores` so it stops running real `agent-tree.mjs park`), and add a test showing `tick()` runs `prune_check` on `PRUNE_EVERY`, writes `due["prune"]`, and sends to `("main",)` without backlog.
- **Stop rule:** all unit tests in `test_disk.py` and `test_watch.py` pass, `gates.mjs --change tooling` passes, and `disk.py --prune --dry-run` prints zero `memory`, `antigravity/`, `pre-T5548`, or junction paths before the first live run.

## 3. Readers (from grep) and owners
| Shared thing | Readers (file:line) | Owner |
|---|---|---|
| `disk.py` / `disk.Watch` | [watch.py:50](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L50), `:329`, `:513`; [check_resources.py:753](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/check_resources.py#L753); [test_watch.py:292](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L292), `:314`, `:332`, `:376` | [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py) |
| `watch.py` `tick` / `watch-state.json` | [watch.py:487](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L487), `:569`; [test_watch.py:270](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L270), `:348`, `:364` | [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py) |
| Claude & Gemini transcripts (by session id) | [claude_agent.py:235](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L235), `:617` (`--resume`); [gemini_agent.py:1087](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L1087) (`resume`); [agent_watch.py:361-366](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_watch.py#L361-L366); [agent_tokens.py:188](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_tokens.py#L188), `:216` | External CLIs (`agy`, `claude`); pruned >7d by [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py) |

## 4. Deletes
```markdown
## Deletes
- None (no production files or functions removed in this landing).
```

## 5. What the player will see
Nothing. All changes are internal developer/ops tooling; no game code, player text, or changelog item changes.

### Not asked for
- Should `disk.py --prune` also prune `.codex` transcripts older than 7 days (~2.7 GB today; her 12-20 yes named Gemini and Claude)?
- Should `tools/ops/nightly_backup.py` lower local C: `old/` retention from `KEEP = 7` to `DISK_KEEP = 2` while keeping 7 copies on Google Drive (~6–7 GB freed on C:)?
- Should `disk.py --prune` also prune `artifacts/trainworld/{gemini,codex,claude}/logs/` older than 7 days (leaving `agents/*/state.json` and `codex/limit.json` untouched)?

## 6. Edit time
No impact — zero changes to `sim/` or `app/`.

## 7. Derived state
None. `due["prune"]` in `trainworld/notes/watch-state.json` is a schedule timestamp matching `due["park"]`.

## 8. Production files
- `trainworld/tools/ops/disk.py#TRANSCRIPT_DAYS#INC_DAYS#_has_reparse#_is_older_than#_remove_entry#prune_entries#prune_all#main`
- `trainworld/board/watch.py#PRUNE_EVERY#prune_check#tick`
- `trainworld/tools/ops/test_disk.py#*`
- `trainworld/board/test_watch.py#*`

## 9. Done command, tests, fixtures
- Fixtures: copy `testroot.make(self)` in [test_watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/test_watch.py#L22) and `tempfile.TemporaryDirectory()` in `test_disk.py`.
- Commands:
  - `venv/Scripts/python.exe -m unittest trainworld/tools/ops/test_disk.py trainworld/board/test_watch.py`
  - `node trainworld/checks/gates.mjs --change tooling`
  - Dry-run check in tree: `venv/Scripts/python.exe trainworld/tools/ops/disk.py --prune --dry-run`
- Post-landing (orchestrator): run `venv/Scripts/python.exe trainworld/tools/ops/disk.py --prune` once to clear the existing backlog and report freed GB (plus the note on paused orchestrators' >7d transcripts).

## 10. Estimate and builder
- Similar tooling landings in [landings.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/landings.jsonl) (`T-6687` +60/-27, `T-6627/T-7225` +84/-32) run ~30–45 min.
- **Estimate:** ~140 lines across 2 production files + 2 test files → **35–50 min**.
- **Builder:** Astra.

VERDICT: simplest

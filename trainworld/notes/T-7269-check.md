VERDICT: simplest
Every growing trainworld store gets one age limit enforced by the two jobs that already run ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L528) hourly `park` and daily `disk.py --prune`), reading keep sets fresh from their existing owners (`live_trees.py`, `launches.jsonl` + `ARCHIVE.md`, `removeRefusal`, `TASKS.md`/docs). No new daemon or tracking state is introduced.

2. edit time ok
Tooling only; no game, sim, or runtime pipeline code changes. Hourly `park` and daily `disk.py --prune` add one `git prune`/`gc --auto` and a small regex scan over docs and open tasks' notes.

3. derived state: none
All keep sets are read fresh each pass from their single owners ([park.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/park.mjs#L41-L52), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L609-L614), [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L244-L298)).

4. visible: as asked
No player-facing changes, strings, or changelog items. The 2-day retention for `Temp\claude` session scratch matches her standing 2-day rule in [T-4088.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4088.md#L57).

4b. limits: ok
No fixed speed/memory thresholds in stop rules; 0 track rule rows added or removed. Lowering `PARK_HOURS` from 6 to 1 matches her 12-20 guidance on rewarming incremental folders while keeping the live-worker guard; `staleTempProfiles` in [lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L75-L85) / [smoke.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/smoke.mjs#L316-L317) is replaced by automatic pruning in Landing B.

5. gaps:
- Readers table matches `git grep` across [lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L75), [smoke.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/smoke.mjs#L21), [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L275), [park.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/park.mjs#L6-L51), [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L61), [disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/disk.py#L31), and [watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L345-L359).
- **Closed trees without `sim/target` ([park.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/park.mjs#L49)):** `parkTrees` currently skips any tree lacking `trainworld/sim/target`. Closed app/tooling/docs trees (or already-parked trees) have no `sim/target`, so the closed-tree removal branch must run before `!fs.existsSync(target)` and must still guard against `_seed`/`seed-copies`, live workers, and `landing.lock`, and call `releaseBoard(name)` as `cmd === 'remove'` does ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1990)).
- **`--no-task` launches in `launches.jsonl` ([run_history.py](file:///C:/Users/anita/projects/maps/trainworld/tools/run_history.py#L483)):** A `--no-task` row has `"tasks": []`, and in JS `[].every(isArchived)` is `true`. `closed(name)` must require `tasks.length > 0 && tasks.every(isArchived)`.
- **`watch.py` `park_check` return gate ([watch.py](file:///C:/Users/anita/projects/maps/trainworld/board/watch.py#L358-L359)):** Beyond passing `removed ` lines through `lines`, update the `any(...)` condition so a pass that removes a closed tree without parking any target still returns a non-`None` message.
- **Non-git `maps_root` in `test_disk.py` and `landing.lock` ([test_disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/test_disk.py#L22), [test_disk.py](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/test_disk.py#L46)):** Existing `PruneTest` cases pass a plain temp `self.maps` without `.git` and assert exact `(removed, freed, skipped)` tuples; `_Prune.git(root)` should return quietly without incrementing `skipped` when `(root / ".git").exists()` is false, and skip when `landing.lock` is held so `git gc --auto` does not contend with a live landing.
- **Landing B done command ([test_market_drives_join.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_market_drives_join.py#L14-L15)):** Section 9 omits running `test_market_drives_join.py`, which Landing B edits; add it to Landing B's done commands.

6. goals: none further away
[TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1165) has no `{goal:...}` tag on `T-7269`, and the plan touches only dev/ops tooling and tests, leaving all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) unaffected.

CHECK: PASS WITH FIXES

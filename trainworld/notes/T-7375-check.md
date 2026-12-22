VERDICT: simplest

1. Splitting `find_bundles` step 4 ([bundle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/bundle.rs#L1473-L1582)) into three passes (fill gaps, include free parallel `q.c > COS_MIN` tracks between outermost members, remove short crossings) fixes the hole at bundle creation time without storing extra state, adding a repair pass, or keeping a second model. `ClusterScratch::run` ([bundle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/bundle.rs#L905-L946)) merges adjacent groups in offset order so it cannot skip a track; only gap filling introduces the hole. Deletion of the old drawing is already scheduled in T-7302 landing 6 ([T-7302-build-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7302-build-plan.md#L149-L158)).

2. edit time ok
   - The new pass scans only `arenas.items_pool[ev_i.items_lo..ev_i.items_hi]` already collected at each sampled place ([bundle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/places/bundle.rs#L1090-L1097)) and adds no grid query, whole-world scan, or skipped cache. `find_bundles` runs in the background worker behind `?places=1`.

3. derived state: none
   - Bundles are still computed whole per layout pass and nothing is saved or cached across edits.

4. visible: as asked
   - Behind `?places=1` (not yet shown to players), straddling tracks draw side by side instead of overlapping; station boxes are left untouched and listed under "Not asked for" ([T-7375-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7375-plan.md#L79-L81)).

5. limits: ok
   - All stop rules ([T-7375-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7375-plan.md#L115-L119)) compare against master in the same run; no fixed speed or memory limit, no penalty/rule/refusal loosened, and 0 rows added or changed in `docs/track-rules.md`.

6. gaps: 2 small fixes before launch
   - **Onsu save path is outside the worker's allowed roots:** [T-7375-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7375-plan.md#L138) points to `C:\Users\anita\Downloads\trainsworld-seoul-day-26.save`, which [worker_copy.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_copy.py#L21) refuses (`source outside maps and temp`) and [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L968-L973) refuses for `--save`. Point the copy at the identical repo copy `artifacts/trainworld/held-saves/saves/trainsworld-seoul-day-26.save` (40,728 bytes), and name `venv/Scripts/python.exe trainworld/tools/worker_copy.py` for copying the saves and scratch scripts (`cells.mjs`, `draw.py`, `drawn.mjs`) since shell `cp` is disallowed ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L9)).
   - **Wrong helper named for the small test:** [T-7375-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7375-plan.md#L99) says to copy `places_table_eases_every_end_at_a_double_together` "using `load_on_map_plane` and `straight`", but that test ([places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L1521-L1550)) uses `pack_rows` and a local `along` closure (`load_on_map_plane` at [places_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/places_tests.rs#L997) loads a `.save` file). Change it to `pack_rows` and `straight` / `along`.
   - Checked and ok: all production readers in the Readers table match `git grep` (no `app/` callers); all listed `agent_cargo.py` and `gates.mjs` commands fit [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L302) and the "Trip figures, sim" budget row; `places_tests.rs` is exempt under `UNKEYED` in [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L154); the 2-run stop rule is present ([T-7375-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7375-plan.md#L105)); all cited scratch scripts and saves (`t7421/cells.mjs`, `t7421/draw.py`, `t7421/her-warsaw-day382-2026-12-20.save`, `t7428/drawn.mjs`) exist.

## Goals

goal L3 still untrue: the new drawing stays off behind `?places=1`, and Hoboken's overlap is not yet proven/fixed; held by T-7302, T-7362, T-7376, T-7399, T-7427, and T-7433 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L31), [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L501-L527)).

goals: none further away

CHECK: PASS WITH FIXES

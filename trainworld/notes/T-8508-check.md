VERDICT: simplest

1. Simplest model: `VERDICT: simplest`. Fixing ramp placement at the source in [reallevels.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/reallevels.py#L192-L204) (one pipeline file, ~10 lines, plus test and doc) avoids touching game capacity/throat rules ([throat.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/throat.rs#L82), [xo_room.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/xo_room.rs#L227)) and keeps no old path beside it.
   rule: In real networks, the track past a dead-end terminus platform stays level far enough for a turnback crossover, wherever the first hop has room for that and its ramps; exceptions:
   - a hop too short for the extra 70 m plus its ramps falls back to 30 m clearance so no station changes level (**keep** — without it, stations on short hops would be pulled onto wrong levels);
   - line ends where another line runs on (`deg >= 2`) do not get the 70 m room (**keep** here — they do not get a Terminal today either; tracked in `T-8518`, though `T-8518` will need to revisit level room there).

2. edit time ok
   Pipeline-only change ([reallevels.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/reallevels.py), [test_realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realcorridors.py), [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md)); no Rust or app code changes, never runs during player edits.

3. derived state: none
   `reallevels.assign` already computes and writes `e["levels"]` and `e["flat"]` once during city-pack builds; `realsave.rs` reads them directly ([realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L346-L383)). No new cache or state kept in sync after edits.

4. visible: as asked; controls: none new
   Only rebuilt real-network saves change (ramps at dead-end termini start 70 m farther out where room fits, restoring service on lines cut by `THROAT_MAX_M`). No UI, strings, or controls.

5. limits: ok
   No fixed speed/memory stop rules, no penalty/rule/test limit removed or loosened, and no rows in `docs/track-rules.md` touched.

6. gaps: two minor code/trial gaps to fix before/at landing
   - **Callers/readers verified**: `reallevels.assign` signature is unchanged (called by [realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L1211) and [test_real_tram.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_real_tram.py#L86-L127)); `flat_at`/`profile`/`settle` are local to `assign`. `e["flat"]` and `e["levels"]` formats are unchanged for [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L346-L379). Docstring ([reallevels.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/reallevels.py#L9-L10)) and [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L1265-L1266) exist as cited (note the scratch patch [reallevels.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8508/patch/reallevels.py#L9-L10) has not updated the file header yet, which Step 3 covers). Worker commands (`unittest` / `pipeline/test_real*.py`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278-L282); the `Done when` scripts in `scratch/t8508/` are for the post-landing rebuild (a worker on another tree name cannot execute scripts in `scratch/t8508/`, per [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L286-L289)). New test in [test_realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realcorridors.py) cites `docs/architecture.md "Real networks"`.
   - **Fix 1 (avoid dropping a crossed intermediate stretch + avoid double `settle`)**: In [patch/reallevels.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8508/patch/reallevels.py#L294-L322), `settle(ei, TURN_ROOM_M)` on a 3+-stretch edge can merge `R[1]` into `R[0]` (line 310) without checking `cross_at` (only checked at line 270) and still return non-`None`, silently flattening a grade-separated crossing instead of falling back to `turn = 0.0`. Also lines 344–345 call `settle(ei, TURN_ROOM_M)` twice per edge; cache the result once and fall back to `turn = 0.0` if `TURN_ROOM_M` drops a stretch containing a crossing in `cross_at[ei]`.
   - **Fix 2 (trial gap)**: [exp.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8508/exp.py#L11-L20) only bumped `e["flat"][i] += 70` in existing `*_real_corridors.json` rather than running the patched `reallevels.assign` (only 4 cities ran `reallevels.assign` via [plan2.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8508/plan2.py), and 8 cities were skipped). Check `reallevels` crossing stats (`of those, flat after`) on tomorrow's full rebuild.

## Extra checks requested

- **Under water / near water**: Neither [reallevels.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/reallevels.py) nor [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs) has a water mask ([realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L1229)).
  - If the line end itself is **under water** (tunnel at level -1..-3), the 70 m rule holds safely: extending the flat end keeps it underground at that same level (never raising it to 0).
  - If a dead-end station is **at ground level (0)** and dives to -1 (tunnel under water) or rises to +1 (bridge over water) within 30–100 m of the platform, pushing the ramp 70 m out extends level-0 ground track by up to 70 m, which can put ground track over water (not refused on load, [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1577), but visually ground track on water).
- **By a branch**:
  - If the branch is a junction node (`deg >= 3`) on the first hop from a dead-end station (`deg == 1`) and the hop is shorter than `fa + 70 + fb + 40 + 200*da`, `settle` falls back to `turn = 0.0` (no 70 m room). If the branch is at the same level (`da == 0`) and closer than `reach + 70`, the 70 m room does **not** carry past the branch onto the next edge (lines 198–201 only carry `reach`, not `turn`), and `e["flat"]` is written larger than `L` (harmless when `len(levels) == 1`).
  - If a line ends at a station where another line continues (`deg >= 2`), `flat_at` adds 0 (covered under `T-8518`).
- **Where the next station is close**:
  - When the hop is too short for `70 m` + ramps, `settle(ei, 70)` returns `None` and falls back to `0.0` — so the 70 m rule intentionally does **not** hold there, and no station changes level.
  - When a short hop has 3+ stretches (e.g. a crossing dip), `settle(ei, 70)` can squeeze out `R[1]` instead of falling back (see Fix 1 above).
- **What else in the 63 networks moves**:
  - **No node/station levels change**: `bad` in [patch/reallevels.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8508/patch/reallevels.py#L344-L346) is identical to master on every round (an edge failing `settle(ei, 70)` retries `settle(ei, 0.0)`), so `n["level"]` is unchanged across all 63 networks.
  - **Hundreds of dead-end ramps shift up to 70 m** (in [exp.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8508/exp.json): 98 ends in Tokyo, 52 in Osaka, 35 in NYC, 22 in Nagoya, 14 in Hong Kong, etc.), even on lines not under 75%.
  - **Other lines' service/train counts shift slightly** where moving a ramp moves a turnback crossover inside `THROAT_MAX_M` or nudges round-trip time across a whole-train boundary (e.g. in `exp.json`: HK TKL 7.8 → 6.0 matching its 6.0 ask; NYC Hudson 3.97 → 5.12 and Harlem 3.86 → 4.69; Osaka HK 8.74 → 12.24, F 5.07 → 6.76, NS 5.6 → 11.49; Nagoya TA 7.39 → 11.29), with no capacity warnings and no lines lost in the 55-city `exp.py` run.

## Goals

- No goal id in `T-8508`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L374)).
- goals: none further away

CHECK: PASS WITH FIXES

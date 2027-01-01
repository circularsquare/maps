VERDICT: simplest

1. Simplest model: storing `(s_fwd, s_bwd)` once in `s_of` in [realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realcorridors.py#L912-L916) and checking direction in [realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realshared.py#L380-L395) is the simplest model that fixes Berlin's ring without breaking other cases.
   - **Why `pack`, not `trim_lines`, loses the trains:** In [ber.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/plan-8715/ber.txt#L47), piece 812 has `[['S47', 'S41'], ['S46', 'S42']]` with directional loads `(1.11, 0.38)` and `(0.35, 1.08)`. Because [pack](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realcorridors.py#L962-L990) sums scalar loads (`0.73 + 0.73 = 1.46 > 0.9`), it splits S41 and S42 onto separate pairs with two-way S47 and S46; once packed that way, each direction truly exceeds `MAX_LOAD = 0.9`, so directional `trim_lines` alone yields the exact same 0.81 and 0.833 cuts ([ber.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/plan-8715/ber.txt#L11-L13)).
   - **Nothing simpler works:** halving one-way `tph` undercounts `S41 + S47` as `0.75` where the track has `1.11`; hardcoding S41/S42 misses Hong Kong's 705/706; skipping `share` doubles platform pairs at every ring station (`1.46 > PLAT_LOAD = 0.8`).
   - rule: In a built real network, a one-way line uses capacity only on the track for its direction, while a two-way line uses both tracks of a double track; exceptions: none.

2. edit time ok
   - Offline Python pipeline only (`realcorridors.py`, `realshared.py`); zero runtime/edit-path changes.

3. derived state: none
   - `s_of[(pid, li)]` is built once per corridor run from `paths[li]` and `lines[li].get("one_way")` ([realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realcorridors.py#L912-L916)) and read by `load`, `split_by_hand` (`:1327`), `trim_lines` (`:1349`), and `occ` (`:1219`, scalar `max`).
   - **Drift check vs `realshared.share` and `plat_max`:** [share](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realshared.py#L380-L395) computes *platform* hold (`max(platform_s, sections)`), not piece hold, using station orientation `(side[a], side[b])` (which can differ from a piece's `±1` orientation) and `lines[li].get("one_way")`. Both read the same `one_way` flag and path directions, so they cannot drift on through runs. `plat_max` ([realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realcorridors.py#L1187-L1194)) is only a diagnostic stat filtered to hand-built `feed == "subway"` cities (`:1244`), never used to build track.

4. visible: as asked; controls: none new
   - Only Berlin's ring frequencies (S41/S42 ~18 tph, S46/S47/S85 up to +20%) and ~19 km less redundant parallel double track in newly built networks; existing saves are unchanged.

5. limits: ok
   - No fixed speed/memory stop rules (comparisons are tree vs master in the same run). No penalties, rules, or refusals added or loosened; 0 track rule rows touched.

6. gaps:
   - **Allowlist & broken proof script (`Done when`):** The plan tells the worker to run `scratch/ringway/proof.py`, `compare.py`, and `f.py`. By [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L250-L289), a worker on T-8715's own tree cannot run `.py` scripts in `scratch/ringway/` or `scratch/plan-8715/` — only in its own `artifacts/trainworld/scratch/<tree>/`. Worse, [proof.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/ringway/proof.py#L9-L53) hardcodes `TREE = .tw-trees/ringway`, writes to `t8653/`, and compares `ringway` against T-8653's pre-`one_way` `basenet.py` rather than master's `realcorridors.py`/`realshared.py` against T-8715's tree. Fix: instruct the worker to write/adapt the comparison script in its own scratch folder (comparing master's pipeline against its own tree, reusing `realsave.exe` since `sim/` is unchanged).
   - **`realshared.py#share` edge cases:** When `n > 1` platforms are needed ([realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/realshared.py#L389-L394)), `bins` must also track both directions (`[0.0, 0.0]` per platform pair) so opposite one-way moves can share one platform pair instead of being split; and any turning/ending move (`a is None or b is None or side[a] == side[b]`) must count on both ways even if `one_way` is set.
   - **Test helper kwarg collision:** [corridors](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/pipeline/test_realcorridors.py#L97) does `dict(feed="osm", stops=[0, 1], cars=2, **l)`, which raises `TypeError` when a test passes `stops=[1, 0]` for an opposite-direction one-way line; update that line to `{**dict(feed="osm", stops=[0, 1], cars=2), **l}` (the file is already in Production files, though `corridors` is outside `#DoubleTrackTests`).
   - **Two-way lines, same-direction rings, and single track (brief item 3):**
     - Two-way lines get `(s, s)` in `s_of` and both ways in `share`, so `load(pid, b + g)` and `trim_lines` are mathematically identical to master (verified by London/Osaka/Moscow diff check).
     - Two one-way lines in the same direction both add to the same slot of `s_of` and `share`, summing just like master (covered by test 2).
     - Single track does not exist in the real-network pipeline: [realsave.rs](file:///C:/Users/anita/projects/maps/.tw-trees/ringway/trainworld/sim/src/bin/realsave.rs#L279) always lays `Tracks::new(2)` (double track) for every edge.
   - **Production files block (brief item 5):** Complete — `realcorridors.py#build#trim_lines`, `realshared.py#share`, `test_realcorridors.py#DoubleTrackTests` (plus the 1-line tweak in `corridors` in the same file), and `docs/architecture.md` (double tracks are described at [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L1298-L1301)).
   - **Bookkeeping note:** The plan notes "T-8678 is the same task: close one of the two"; `T-8678` is no longer in `TASKS.md` except in `T-8670`'s `{waits:...}` tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L422)).

## Goals
- T-8715 has no `{goal:...}` tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L425).
- goals: none further away

CHECK: PASS WITH FIXES

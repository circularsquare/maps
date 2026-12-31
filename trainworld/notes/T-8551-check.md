VERDICT: simplest

1. **Simpler model & rule**
   - Simpler model: none exists. Closing rings where corridor nodes become platforms ([realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realshared.py#L141-L187)) and giving a closing stop one corridor node ([realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realcorridors.py#L663-L678)) avoids post-hoc station merging and keeps no second model or old-save fallback.
   - rule: a real-network line whose first and last stop are one station runs through it like any other stop, unless it comes back along the track it left by; exceptions: one — coming back along the track it left by (within 25°), keep: without it, out-and-back/balloon lines (London Waterloo/Cannon Street, Dubai tram, Melbourne 35, Osaka P, Shanghai T2, Singapore BPLRT) would be treated as through-rings instead of turning back.

2. **Edit time**
   - edit time ok
   - All production edits ([realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realshared.py), [realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realcorridors.py), [real_finish.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/real_finish.rs)) run only during offline real-network builds (`realsave` / pipeline), never during player edits, trials or previews.

3. **Derived state**
   - derived state: none
   - `rings` is a local set built once inside `track_model` and discarded on return; `fit_trains` reuses `w.svc.cap.fill` ([fill.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/track/capacity/fill.rs#L28)) and `w.rebuild_service()` ([load.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/track/world/load.rs#L412)).

4. **Visible & controls**
   - visible: as asked; controls: none new
   - Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L355-L357): ring lines in new games of the 19 networks run round through one closing station (and drop the Terminal if no other line ends there). No new UI controls or in-game strings.

5. **Limits, stop rules & track rules**
   - limits: ok
   - No fixed speed/memory stop rule, no loosened/removed penalty or refusal, and 0 rows added to or rewritten in `docs/track-rules.md`.

6. **Gaps**
   - gaps: four small fixes needed before launch:
     1. **Circular import & angle sign for `PARALLEL`:** [realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realcorridors.py#L60) imports from `realshared`, so `realshared.py` cannot import `PARALLEL` from `realcorridors.py`; define `PARALLEL = math.radians(25)` in `realshared.py` and import it in `realcorridors.py`. Also use `u_a @ u_b <= math.cos(PARALLEL)` (not [realcorridors.parallel](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realcorridors.py#L100-L102), which uses `min(d, math.pi - d)` and would treat 180° straight-through rings as parallel).
     2. **Missing guard on `matched` in `track_model`:** [realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realshared.py#L153-L161) can drop a stop or leave `0 not in matched` / `len(ends) not in matched`; require `0 in matched and len(ends) in matched` (and `node_of_end(ends[0][0]) == node_of_end(ends[-1][1])`) before adding a line to `rings`, otherwise `plat_of[(li, 0)]` can `KeyError` or close a non-closing path.
     3. **`fit_trains` termination & untested 44 cities:** In [real_finish.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/real_finish.rs#L120-L157), break the loop if `counts` did not change on a pass (e.g. a line already at `unit` minimum trains) in addition to the fixed max. Note also that the plan did not check whether any of the 44 non-ring networks currently has a place over `TARGET` (0.9) after pass 1 — any that does will have its trains cut further when rebuilt.
     4. **Worker-allowlisted Done commands not specified:** `realcorridors.py` is not in `PIPELINE_READS` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L49-L60)), and `realsave` is not a direct shell command. Spell out the allowlisted commands: `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_real_tram.py`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test real_finish`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --bin realsave`, and running the 3-city scratch trial via a script in `artifacts/trainworld/scratch/<tree>/` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L288)).
   - Verified readers & tests: all line numbers in the plan's Readers table match [realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realshared.py) and [realsave.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/bin/realsave.rs#L641) / [:986](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/bin/realsave.rs#L986); both new tests cite `docs/architecture.md` `"Real networks"` ([test_real_tram.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/test_real_tram.py#L131-L133), [real_finish.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/real_finish.rs#L348-L350)) and reuse `scenes::double_ring` ([scenes.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/track/wasm/tests/scenes.rs#L503)).

## Hardest questions

- **(a) Does the rule take a non-ring or miss a ring among the 63?**
  - Takes no non-ring: with `u_a @ u_b <= math.cos(PARALLEL)` (not `abs`), all 9 out-and-back / balloon lines in the 63 have dot = `1.0` and are excluded, while all 30 open rings and 2 closed rings have dot in `[-1.0, -0.05]`.
  - Misses one real-world ring: Istanbul T3, whose OSM route does not repeat its first stop (two stations 241 m apart with different names, noted in [T-8551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8551-plan.md#L38)). The other 3 two-name near-loops (Brussels 2, Saint Petersburg T1, Hiroshima L) also have `stops[0] != stops[-1]` and stay open. With [realcorridors.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realcorridors.py#L663-L678) joining first/last stop of a same-station line, PGLRT west (one `"c"` end and one `"s"` end, 12 m apart) is also closed; [realnet.py#stops_along](file:///C:/Users/anita/projects/maps/.tw-trees/t8552/trainworld/pipeline/realnet.py#L1186-L1211) already places first/last stops at the two ends of a closed shape.
- **(b) Berlin's second change (`fit_trains` loop):**
  - **Does it end?** Yes: `counts[i][row]` is monotonically non-increasing down to `unit` (1 or 2) ([real_finish.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/real_finish.rs#L148-L153)), and with a fixed max plus an early break when `!cut` or `counts` is unchanged, it always terminates. (Because `cap.fill` checks `want = line_tph / TARGET`, a pass where no limiting resource exceeds `TARGET` already returns early at [:132-134](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/sim/src/real_finish.rs#L132-L134).)
  - **Does it change the other 44 networks?** Any network with 0 places over `TARGET` (0.9) after pass 1 is untouched; however, the plan did not check the 44 non-ring networks, so any of them that currently leaves a place over 0.9 after pass 1 will be cut further on rebuild.
  - **Simpler cause behind the crowding?** Yes — Berlin S41 and S42 are each one-way rings in reality but stored as two-way lines (asking 18.25 tph each way on both, doubling the Ring's load), same as Hong Kong 705/706 ([T-8551-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8551-plan.md#L55), [:107](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8551-plan.md#L107)). Fixing one-way ring pairing in extraction is a separate OSM/route-pairing task, and `fit_trains` still has a real convergence gap when a single pass leaves `rho = 1.0` ([plain.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8551/plain.txt#L2-L9)), so keeping the small loop (with the plan's step-1 check that two passes in a row match `--resave --finish`) is reasonable.
- **(c) How does [realcompare.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8515/trainworld/pipeline/realcompare.py) treat a ring that had two end stations and now has one?**
  - **No false hold for lost station:** `save_service` ([realcompare.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8515/trainworld/pipeline/realcompare.py#L98-L106)) compares sets of normalized station names (`places`), and both end stations already shared the same name.
  - **No false hold for fewer stops:** closed rings keep the closing station at both index `0` and `-1` ([realshared.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8533/trainworld/pipeline/realshared.py#L726-L732), verified in [rest.txt](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8551/rest.txt#L4-L50)), so `len(old["stops"]) == len(new["stops"])` ([realcompare.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8515/trainworld/pipeline/realcompare.py#L176-L178)). `route()` ([:81-90](file:///C:/Users/anita/projects/maps/.tw-trees/t8515/trainworld/pipeline/realcompare.py#L81-L90)) also sees `a == b` in both builds, and `trip_min` shortens (never triggers `b > 1.25 * a`).

## Goals

- No goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L355).
- goals: none further away

CHECK: PASS WITH FIXES

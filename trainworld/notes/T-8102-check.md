# T-8102 (`trainworld/notes/T-8102-plan.md`)

VERDICT: simplest
- Fixes the two root causes in place (one cut per `(track, station)` before `cluster` in [realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L502-L515), and dead-end `reach` + moving short dead ends outward in [realshared.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realshared.py#L398-L406)) with no second model or old-save fallback.
- rule: offline real-network builder only (no player-facing track rule); exceptions: none.

2. edit time ok
- Python pipeline only ([realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py), [realshared.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realshared.py)); no game, app, or WASM code changes.

3. derived state: none
- Offline build only; no runtime cache or state kept in sync after edits.

4. visible: as asked
- Nothing ships in this landing and no UI or game behaviour changes.

5. limits: ok
- Stop rules compare against current builds' line counts and moved-end counts (no fixed speed/memory numbers); no track rules, penalties, or refusals are changed.

6. gaps: three code-level fixes needed in the plan before launch, plus one `ship` note:
- **Step 4 folds edges with non-null leads back on themselves:** [realsave.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/realsave.rs#L155-L163) builds `full = [a_xy, la, ...inner, lb, b_xy]`. If step 4 runs after `add_edge` ([realshared.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realshared.py#L436-L458)) and moves a dead-end node outward while inserting its old `xy` into `edge["line"]` (`inner`) without updating `lead_a`/`lead_b`, `full` goes `new_xy -> old_lead -> old_xy` (a reversal/hairpin) on every moved piece edge and multi-platform station edge. Fix: update `lead_a`/`lead_b` to lie between `new_xy` and `old_xy` (or adjust node/leads together).
- **Step 1 closed-track seam (`0 / L`):** `run_bounds` ([realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L384-L399)) splits laps at `0` and `L` ([test_realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realcorridors.py#L38-L39)). If a station's stops straddle the seam, using one circular mean in `cuts` for a run ending on the other side of the seam and moving the run end to it will stretch the run backwards across the whole ring. Fix: place the cut on the run's side of the seam (`mean` or `mean ± L`).
- **Step 1 empty `seg_chains` when a run end extends:** [realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L559-L564) populates `seg_chains[(m, i)][li]` from `chs[(al >= a0) & (al <= a1)]`. Extending `ca`/`cb` past `al[0]`/`al[-1]` without extending `al` leaves `seg_chains` empty on the new segment, which can make `apart()` ([realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realcorridors.py#L760-L775)) split `li` onto a separate pair if that segment doesn't merge.
- **Note on `ship` and shipped cities:** [T-8102-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8102-plan.md#L50-L51) says `ship` compares running-line counts "as `ship` does already for lost service", but [realauto.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8094/trainworld/pipeline/realauto.py#L986-L1014) only checks `lost_service` (routes and served stations), not total running lines.
- **Allowlist & test docs:** worker commands (pipeline unit tests, `ruff`, `gates.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L195-L199), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L278-L282), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L305); city builds stay with the orchestrator. New tests in [test_realcorridors.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_realcorridors.py) and [test_real_tram.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_real_tram.py) should cite [architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L1051) (`Real networks`).

**Specific checks requested:**
- **Does "one stop per station on a track" ever drop a real second station?** No. The key is the station index in `lines[li]["stops"]`, which is already one station in `net["stations"]` (same name within 400 m in [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L523-L549), or one complex in GTFS/trips). Two different real stations have distinct station indices and stay separate.
- **What moving an end outwards does to shipped cities on their next build:** (a) Step 3 moves dead-end junctions from `plat/2 + 30` to `plat + 30` along the straight heading `hv` ([realshared.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realshared.py#L401-L406)), which can sit further off a curving track; (b) step 4 matches every 1-edge station node — including each platform node of a multi-platform dead-end terminus whose junction was clamped by `0.4 * room` — and moves it outward by up to `plat / 2` (up to 100 m for commuter rail). Because dead-end platforms extend `[0, +plat]` inward, this shifts the platform back toward the station's real midpoint (helping `PlatformRoom`), but at a surface terminus right next to water or a crossing track it can push a ground station over water or into an obstacle.
- **Do the forecast counts (Sydney 0, Chicago 0, Melbourne at most 8) follow from `realnet-t8094b`?** Yes: [auto_syd.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8073/realnet-t8094b/auto_syd.json#L491-L520) has 3 left-out lines (all `NoWayBack`, `refused: null` at Museum); [auto_cic.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8073/realnet-t8094b/auto_cic.json#L473-L499) has 3 left-out lines (all `NoWayBack`, `refused: null` at Linden/Midway/HWL); [auto_mel.json](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8073/realnet-t8094b/auto_mel.json#L215-L294) has 10 left-out lines: 2 of route `11` (`NoWayBack`, `refused: null` at Regent Street) plus 8 with refusals (`96` 1, `Northern Victoria` 2, `SHM` 5 with `PlatformRoom` 197.04 m < 200 m at Sandringham).

Goals: no `GOALS.md` id in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L538-L541) head tag; goals: none further away.

CHECK: PASS WITH FIXES

---

# T-8101 (`trainworld/notes/T-8101-plan.md`)

VERDICT: simplest
- Hand-stated rates in [realauto.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realauto.json) wired through `realauto.py#cut`'s existing `lines` overrides ([realauto.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8094/trainworld/pipeline/realauto.py#L438-L441)) and `realnet.py#load_osm` ([realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L574-L588)) avoids a fragile general rule that would break Berlin M4/S2/S3 and Madrid C-5.
- rule: offline real-network builder only (no player-facing rule); exceptions: none.

2. edit time ok
- Python pipeline only; no game, app, or WASM changes.

3. derived state: none
- Offline build only; no runtime cache or derived state.

4. visible: as asked
- Nothing ships in this landing and no UI or game behaviour changes.

5. limits: ok
- No fixed speed/memory stop rules; no track rules, penalties, or refusals changed.

6. gaps: two small code-level fixes needed in steps 2–4:
- **`interval:conditional` still read unless tags are bypassed:** [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L416-L453) (`osm_interval_tph`) reads `tags.get("interval:conditional")` at lines 443–452 even when `base` is `None`. To satisfy the rule ("its tags are not read"), `load_osm` must pass `{}` to `osm_interval_tph` (or skip tag parsing) when `src.get("split_tph") and ov.get("tph")`. Also check `base is not None and base > 0` (currently `if base:` at line 432 treats negative numbers as truthy).
- **`override(r)` matches only the child relation's `ref`, not `route_master`'s:** [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L490-L500) matches `label(r)` (`name | name:en | ref | r<id>`). If any child relation of `FKN` or `BEG` omits `ref` (having it only on `route_master`), it won't match `\| <ref> \|` and will keep running its own tag; match `route_master`'s `ref` too (or verify all child relations carry `ref`) and use `re.escape(ref)`. (Minor: `override` takes the first match, so putting `"tph"` rows before `heavy` would shadow `train_m`/`kmh` if a city ever combined both; Melbourne has `heavy_light_rail: 0`.)
- **Minor bookkeeping:** [T-8101-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8101-plan.md#L48) says `TASKS.md`'s goal needs new words, which are already updated in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L536).
- **Readers, allowlist & test docs:** `realauto.json` is only read by `realauto.py#listed` (`["cities"]`), so a top-level `"tph"` key breaks nothing. Worker commands (unit tests, `ruff`, `gates.mjs`) are allowed; `extract`/`net` stays with the orchestrator. [test_realauto_places.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8094/trainworld/pipeline/test_realauto_places.py#L1) already cites `docs/architecture.md "Real networks"`.

Goals: no `GOALS.md` id in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L534-L537) head tag; goals: none further away.

CHECK: PASS WITH FIXES

### Nine gaps from [T-6033-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-check.md)

1. **Inter-region 2.5 km reach cap vs 50 km²:** **Closed** (for normal runs and enclosed holes) by [T-6033-plan.md:26](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L26) ("**A hole closed in by land has no distance limit.**") and [T-6033-plan.md:42-43](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L42-L43) (all rows settled together in `world_run.prepare(rows)` before regions build). *(One restart edge case remains for coastal pieces > 2.5 km deep; see below.)*
2. **Region pipeline race on `shipped`:** **Closed** by [T-6033-plan.md:42-44,47-48](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L42-L48) (`prepare` settles all outlines up front, `may_read`/`next_read` removed, `freeze` refuses on split `run.moves` markers).
3. **Broken `test_japan_reclaim.py` & Japan hand-build path:** **Closed** by [T-6033-plan.md:51-53](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L51-L53) (`tier0.build_boundary` calls `zone_borders.outline(id, cfg)`; `japan.boundary_file` keeps prefecture features without `reclaim_coastal`/`_has_reclaimed`) and [T-6033-plan.md:79,81](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L79-L81) (test moves/deletions).
4. **`MODULE_OUTLINES` bypass `.outline.geojson`:** **Partially closed** by [T-6033-plan.md:51-52](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L51-L52) (`tier0.build_boundary` calls `zone_borders.outline(id, cfg)`), **but still open for planned US rows** because `usa.py:314` sets `boundary_drawn` and `tier0.py:534-536` writes `boundary_drawn` to `data/packs/<id>.boundary.geojson` instead of `merged`.
5. **Disputed borders & guest countries:** **Closed** by [T-6033-plan.md:29-32,80](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L29-L32) (country from `row["units"]` per country; `own_side` uses `LINES`, NE + `NE_REPLACE`/`NE_FIX`/`NE_INSIDE`/`DE_FACTO`, `LEFT_OUT`; tests for Monaco, Andorra, ISR/PSE).
6. **T-791 handoff & 15 GB disk cap:** **Closed** by [T-6033-plan.md:4,57-64](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L57-L64) (`zone_borders.to_build(ids)`, no 171 downloads) and [big-data-run.md:3,51,65](file:///C:/Users/anita/projects/maps/trainworld/notes/big-data-run.md#L65) (calls `zone_borders.to_build(ids)` before queuing `build T-6033` and `solve T-791`).
7. **Worker write guard on `split_zones.py --waiting`:** **Closed** by [T-6033-plan.md:67](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L67) ("**It writes no file unless `--out` is given.**").
8. **Done command & test coverage:** **Closed** by [T-6033-plan.md:78,81-82,84](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L78-L84) (`unittest discover -s trainworld/pipeline`, `docs/world-run.md "A planned city"`, and all four runner/cache test files named).
9. **Saves wording & unfinished `coast.py`/`gaps.py`:** **Closed** by [T-6033-plan.md:72](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L72) (old zone stays open because opened zones never close) and [T-6033-plan.md:4](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L4) / [big-data-run.md:5](file:///C:/Users/anita/projects/maps/trainworld/notes/big-data-run.md#L5) (Anita's 10-file list settled).

---

### Standard checks (1–6) & review of the new parts

1.
VERDICT: simplest
One first stage (`prepare`) + one `zone_borders.settle` + one `tier0.build_boundary` reader is the simplest model that avoids cross-region border races without keeping a second border system.
rule: Small detached pieces (up to 50 km²) surrounded by same-country zones or sea move to the zone holding most of their edge, and loose land (0.1–50 km²) closed in by zones or sea joins the zone with the longest edge; exceptions:
- pieces within 100 m of their own zone (500 m on a coast) stay: **keep** (keeps cities across harbours/rivers whole).
- foreign land, guest-country land, `LEFT_OUT`, planned-not-built rows (`row_extents`), coastal land past 2.5 km, islands past 500 m, and pieces over 50 km² stay out: **keep** (protects national borders, islands, and large exclaves).
- a piece moves only when owner and host are both in the run: **keep** (prevents one-sided drops).

2. edit time ok
Pipeline and check scripts only; no `app/` or `sim/` code touched.

3. derived state: none
`data/work/<id>.settled.geojson` is a per-run work file cleared in `prepare` via `row_caches.SETTLED`; `run.moves` is a freeze-gate assertion on the plan row; `to_build` and `split_zones.py --waiting` recompute from shipped borders.

4. visible: as asked
Matches Anita's 12-10 and 12-29 directions (domestic exclaves and coast/reclaimed land automatically cleaned up; international borders untouched; 10-file download list approved in [big-data-run.md:5](file:///C:/Users/anita/projects/maps/trainworld/notes/big-data-run.md#L5)).

5. limits: ok
No fixed speed/memory stop rule; no track rule rows or refusals changed.

6. gaps: 8 fixes needed in the new parts before launch:

**Where a restart or parked zone leaves land in TWO zones or NONE:**
- **Unregistered `built` / intact-`parked` rows invisible to `settle` on restart (TWO zones):** [world_run.py:870-874](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L870-L874) unregisters rows before building, and [world_run.py:1258](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1258) unregisters parked rows. If Run 1 stops after `O` builds (`status="built"`, pack on disk, unregistered) and before `H` builds (`status="planned"`), Run 2 has `needs_build(O) == False` ([gate_record.py:29-42](file:///C:/Users/anita/projects/maps/trainworld/pipeline/gate_record.py#L29-L42)) so `prepare` runs only on `[H]`. Because `O` is neither in `todo` nor in `registry.json` ("shipped"), `O` is invisible to `settle` — `H` can claim chunks of `O` as loose land (and if `H` built with `P` while `O` didn't, `O` isn't cut by `H` and keeps `P`), leaving land in **two** zones when both gate. Fix: `settle` must include non-`todo` rows of the run (`already` + `ready`) as fixed neighbours using their `data/packs/<id>.boundary.geojson` on disk.
- **Coastal piece > 2.5 km deep (or < 0.1 km²) on restart (NEITHER zone, permanent `freeze` block):** If `O` builds/ships without coastal piece `P` (moved by Rule 1, which has no 2.5 km reach cap and no 0.1 km² floor) and `H` fails before building, Run 2 rebuilds `H` alone. `P` is now loose land open to the sea, so Rule 2's 2.5 km reach cap ([T-6033-plan.md:26-27](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L26-L27)) and 0.1 km² floor reject it — leaving `P` in **neither** zone and blocking `freeze` indefinitely on `run.moves`. Fix: either let Rule 2 exempt a loose piece containing a pending `run.moves` point for `H`, or have `freeze` / restart rebuild both `O` and `H` together.
- **`osm_units.cut_packs` runs before `settle` on rebuilds:** [osm_units.py:517](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L517) and [osm_units.py:577](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L577) still call `cut_packs(whole, {cid, test_of})` against `data/packs/*.boundary.geojson`. On a rebuild of shipped neighbours `O` and `H`, `prepare` draws each row cut against the other's **old** pack on disk before `settle` runs, defeating "drawn outlines are first cut along each other in plan order" ([T-6033-plan.md:46](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L46)). Fix: skip `cut_packs` for in-run rows (or let `settle` own all inter-pack cutting).

**Other new-part gaps:**
- **Extract locks & `country_inputs` order in `prepare`:** Moving downloads/reads out of `region` ([world_run.py:856-859](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L856-L859)) into `prepare` leaves downloads/reads outside `extract-<e>` locks (concurrent `world_run` or `osm_sweep` can race on the same extract). Also `prepare(rows)` must run *after* `self.country_inputs(rows)` ([world_run.py:677](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L677)) so `MODULE_OUTLINES` have their inputs on disk.
- **Single-zone rebuild false-fails `split_zones.py --waiting`:** When a zone `O` is rebuilt alone after landing, it keeps its exclave `P` ([T-6033-plan.md:47](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L47)), yet its build date is now after landing — so `split_zones.py --waiting --ids O` at run end ([T-6033-plan.md:67-68](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L67-L68)) will exit 1 unless a piece only faults when **both** owner and host were built after landing. Also state when `run.moves` entries are cleared once both sides ship cleanly.
- **USA `boundary_drawn` & `tier0.py` path string:** For planned US rows, [usa.py:314](file:///C:/Users/anita/projects/maps/trainworld/pipeline/usa.py#L314) sets `boundary_drawn`, and [tier0.py:534-536](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L534-L536) writes `boundary_drawn` (unsettled TIGER) to `data/packs/<id>.boundary.geojson` instead of `merged`. Also `tier0.py:539,1154` calls `os.path.basename(cfg['boundary_file'])`, so `zone_borders.outline` must return a path stored back on `cfg["boundary_file"]`. (Note: hand-built US metros and `canada.py` go through [build_city.py:722-735](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L722-L735), not `tier0.build_boundary`.)
- **Country from piece's own land & `LEFT_OUT` licence:** Non-plan rows (Japan, hand-built cities) have no `row["units"]` and need fallback to `cfg["iso2"]` / `registry["country"]`. In `own_side`, `LEFT_OUT` (`isw_ukr_control_2026-09-29.geojson`) is not open-licensed ([country_rules.py:39-40](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L39-L40)): reject whole pieces that fall in it, never clip along its edge.
- **`zone_borders.to_build(ids)` disk & pair checks:** [T-6033-plan.md:58-59](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6033-plan.md#L58-L59) checks `.osm.pbf` or `osm_sweep.CACHES`, missing `.admin.fgb` for non-`MODULE_OUTLINES` rows ([world_run.py:1020](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_run.py#L1020) will download if `.admin.fgb` is absent). Also require **both** zones of a moving piece to be in `ids` (not just on disk), else `prepare` won't move the piece.

## Goals

No goal id in T-6033's head tag ([TASKS.md:519](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L519)).
goals: none further away

CHECK: PASS WITH FIXES

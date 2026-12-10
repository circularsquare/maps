# T-5725 design: world plan extents after the 12-07 wipe (t5725-extents, 12-10, read-only round)

## Recommendation: store no extents; compute a row's extent when it is read

**Invariant:** world_plan.json's rows are the only stored record of where a planned place goes. A row's extent is
always computed by one function from its units and the packs on disk, the way a build reads them
(`osm_units.plan_units`, `osm_units.cut_packs` skipping the row's own pack). Nothing stores, carries over or repairs
extents, so losing a file (or forgetting to update one) can't take them away or let them drift.

Why: `extents.geojson` is a second copy of data the rows already hold, kept in step by hand by five writers that
each draw it by their own rule. `finish` cuts units by the packs at state time and by earlier rows. `plan_zones`
cuts by the packs at plan time, its joined rows add the row's own pack, and `plan_edit` takes the bare union of units
with no cut. The builds never read it: they draw from `plan_units` and cut whatever packs are on disk when they run.
Every reader wants either "what the build will draw" or "this row's land as its units say". Both are a function of
the units and today's packs, and no reader needs the packs as they stood at plan time.

## What the player will see

Nothing directly. Nine held redraws (Peru, Ukraine's Kyiv, and the zone edits for Germany, India, Bolivia, Pakistan,
China and Cambodia) and the Bangladesh and Dagestan plan edits can run again, so those zone changes reach a later
publish.

## What each reader needs

| Reader | Needs | Derived from today's units and packs |
|---|---|---|
| `plan_zones` T-4743 check (`shipped_extents`, `lost_cover`) | shipped zone rows' land before the regroup, and what covers it after | Better. Both sides come from the run's own units (`by`), so the check measures only the land of units the regroup really drops. Today a stored extent from an older unit read could make up or hide a loss. Cover = this run's new rows plus the other kept rows holding this country's units plus the packs left. |
| `world_plan.write` (bare replan), `plan_metros` | only carry the file over and write it | Not needed: the writes go. `finish`'s `feats` stay for `check` (overlaps, picture), drawn in the run. |
| plan_edit kit (T-3688), `revert_spec.py` | only rewrite touched rows' features | Not needed: the EXT block goes. bbox and extracts are still drawn from the units in the run. |
| `run_report.preview` (`world_run.py run --dry`) | the run's rows' land against the registered packs (which groups they join) | Better: the build cuts today's packs, not the ones from plan time. A rebuilt shipped row skips its own pack. |
| `intercity --groups --plan` (CLI) | planned rows' land; shipped rows already come from their packs (`setdefault`) | Same. |
| `checks/country_preflight.py` | a country's rows (dry plan or live) for scattered parts and the picture | Same, from the dry plan's own rows and `unit_sources`. `plan_zones --out` stops writing `<out>.extents.geojson`. |

`outline_of`'s cut by earlier rows only removes overlaps where two countries' unit files overlap at a border. Rows never share a unit. Dropped: no reader is hurt by a few km2 of border overlap.

Measured (read-only, scratchpad `derive.py`; Peru, Ukraine, Germany, 135 rows): every row derives. For shipped rows,
derived extent against the row's own pack: median symmetric difference 0.1-1.1% of the pack, worst dus 40% and
pbd 29%. That is OSM relations against geoBoundaries, the gap the stored extents had too (docs/world-run.md:
"a build's outline is OSM's relations, not the extent"). Cost per row is 0.6 s, or 4.5 s for Ukraine, where
`plan_units` reads the country's units again for every row. The helper reads them once per country. state.pkl
loads in 7.5 s and is needed only for `plan_units` countries. A full `packs()` read takes 146 s, so the helper must
not call it: `cut_packs` reads only the pack outlines whose box meets the row (pack_boxes.json).

## Options compared

| | (a) compute on read (recommended) | (b) one-off command writes the file again | (c) full replan, then every zoned country's zones replan |
|---|---|---|---|
| Lost again by a wipe | No: nothing to lose | Yes. Five writers still keep it, and `write()` still drops zone rows silently if it is missing | Yes, same as (b) |
| Matches `outline_of` | n/a | Can't. Plan-time packs are not recorded (state.pkl's 4,909 packs are today's), plan_edit's rows were uncut, and the `before` order spans replans run on different dates. It would end up being (a)'s rule, stored | Writes new extents for new plans, not the old ones |
| Zone rows | from their units like any row | from units, cut by today's packs | Without `--replan`, only planned zone rows get an extent: the 3,923 shipped ones get none. With `--replan`, the shipped zones are regrouped: her calls, and plan_edit specs that name row ids refuse |
| Landings | 1 (about 60-75 min of one agent) | 1 script (about 40 min), then the run (about 50 min on one core), and the five writers stay | Bare replan rewrites 101 planned metro rows on the 12-08 state (ids and units can move). 139 zones replans at 5-20 min each is about a day on one core, with no unit-cache gap fills counted |
| Quietly wrong risk | the helper's unit read differing from the build's (avoided by calling `plan_units` itself) | a stale file with no staleness check; any new writer that forgets it | a regroup nobody asked for |

## Build plan (one landing, kind tooling; Sonnet with this note is enough)

1. `pipeline/osm_units.py`: `row_extents(rows, sources) -> {id: lon/lat outline}`. Rows are grouped by country and
   each country's units are read once, the same way `plan_units` reads them. Add the `Census counties` case
   (USA, PRI: today `plan_units` would fall through to `territory_units` and refuse). Union per row, then
   `cut_packs(g, {row id})`. A missing unit stays loud (`plan_units`' SystemExit). `plan_units` itself uses the
   per-country read too.
2. `pipeline/plan_zones.py`: `shipped_extents` builds each shipped row's land from `by` cut by `pk_all` without its own
   pack. `lost_cover` takes this change's `feats`, the kept rows holding this country's units (`row_extents`), and
   the packs left. Delete both extents reads and the write, and `--out`'s `.extents.geojson`.
3. `pipeline/world_plan.py`: `write()` and `plan_metros()` stop reading and writing extents (the `zone_rows`
   carry-over goes).
4. `notes/T-3688/kit/plan_edit.py` (EXT, the `tmpl` copy, the feature loop), `notes/T-3688/kit/revert_spec.py`
   (its extents rebuild).
5. `pipeline/run_report.py` `preview`, `pipeline/intercity.py` `auto_groups(plan=True)`, `checks/country_preflight.py`:
   call `row_extents` (preflight: on the plan file it is given). Its live-plan fallback goes, and so does its silent
   `ext = {}`.
6. `pipeline/test_atomic_writes.py`: the extents half of `test_write_plan_and_extents_survive_mid_write_crash`.
   `shared_lock.py` docstring ("and the plan extents"). docs/world-run.md: the data/built list (line 32), the T-4743
   paragraph (about line 132: "each shipped row's land from its units"), and "The world plan" (about line 526:
   no extents file).
   docs/zones.md "Built metros keep their extents" still holds (the units do).

Checks (no game checks, no benchmarks): ruff, py_compile, `unittest discover -s trainworld/pipeline`. Dry
`world_plan.py zones --countries PE --replan --out <scratch>` and `--countries UA --out <scratch>` (1 core, 5-12 min
each, read only; the T-4743 lines print and nothing refuses unexpectedly). `country_preflight.py PE <that dry plan>`.
A dry `plan_edit.py` on `t5571-in-bengaluru.json`. `world_run.py run --rows <two planned ids> --dry` shows "joins".
The old kits and notes scripts that name data/work/worldplan/extents.geojson (T-3455, T-3671, T-4364 kits,
t1185, t2341, t2344) are dead. The queue runs none of them, and each fails loudly if run: no edit.

## Plan check findings, taken into the build (Neon, notes/T-5725-check.md)

- `row_extents(rows, sources, skip=())`: an optional set of pack ids not to cut. `country_preflight` on a dry
  `--replan` passes the country's packs the dry plan does not keep (regrouped rows have new ids, and the old packs
  are still on disk: without this they'd be cut to slivers with no error).
- state.pkl loads once per `row_extents` call (or `load_state` is cached), never once per country: `state_units`
  reloads it per iso today (7.5 s each).
- `intercity --groups --plan` passes only rows not already in `shapes` and with `units` (else every shipped pack
  comes back again as `+id`).
- plan_zones: `shipped_extents` is computed per iso inside the `for iso in isos3` loop (`by` is scoped there), skips
  units missing from `by` (refuse() already reports them), and kept rows' land in `lost_cover` comes from `by` cut
  by `pk`, the same packs `feats` and `before` are cut by. So plan_zones does not call `row_extents` at all.
- `Census counties` (USA, PRI): read `wp.COUNTIES` geometries directly, without `Pop()`; skip rows with no `units`
  (legacy built rows).

## Found on the way (quiet today)

- `country_preflight` on the live plan with no file gives `ext = {}`. It prints "0 with extents", skips the scattered
  check and can exit 0.
- `world_run.py run --dry`: `@preview` fails, and `dry_plan` gets `{}`, so the "joins" notes go missing with no error.
- `write()`: a bare replan writes extents with no zone rows (known).
- The stored file mixed four drawing rules (above), so it was never one consistent thing to restore.
- 15 boundary files in data/packs are not in the registry: parked zones ase, bmo, iss, okt, lel, scd, tsx, and
  Iraq's rows in flight. `cut_packs` and the plan cut them all the same, so a parked row's land is in no zone until it
  ships. Probably meant; not looked into.

## Releasing the jobs

Now, before the landing: **t3033-bd-plan and t3033-ru-plan are ready with no hold** (their `after`, t3501-air and
jp-join, are done). plan_edit reads EXT under the plan lock before it writes anything, so each would fail loudly
with nothing written, and the failure blocks bd-w1 and the BGD chain behind it. Hold both on T-5725. These jobs also
need the file but are behind other holds or chains: t3434-id-plan, t5059-in-plan, t5059-ca-plan, t5059-ca-edm,
t2106-id-{sumatra,java,east}-plan, t2297-ru-plan, t1375-ca-replan, t4703-mn-plan. The landing releases them
with no change.

After the landing:
1. The plan-only edits, 2 min each, any order: t5571-in-plan, t5571-in-vns-plan, t5571-bo-plan, t5571-pk-plan,
   t5571-kh-plan, plus t3033-bd-plan and t3033-ru-plan. The holds' "kit points at data/built" condition already
   holds (575aed4dc, T-5776), so drop that text. The rebuilds after them still need their units widened for res-9
   (as their holds say). t5571-kh folds with t2107-kh into one Cambodia rebuild.
2. t5571-de-plan, t5571-cn-hfe-plan: remove only the T-5725 half. The T-5548 hold stays.
3. t3375-ua-plan (zones UA without `--replan`: kyi grows by five hromadas). Then t3375-kyi still needs Ukraine's unit
   widened (29 members without res-9): more than the file.
4. t5056-pe-keep: keep.py never read extents. It was held only to stay beside the replan, so release it with
   t4687-pe-replan (night, `--replan`, the first real T-4743 check on computed extents; the landing's dry PE run
   shows its result first). **t4687-pe-build has no hold**, but after a `--replan`, Peru's kept shipped rows have no
   res-9 copy and its join will fault: widen it to every PE row (`--rebuild`) before it runs.

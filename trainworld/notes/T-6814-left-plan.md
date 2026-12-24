# T-6814, what is left: the last US-curve code in the sim, and five stale lines

Planned 2026-12-23 against master dc75bf738, read-only. Counts: `artifacts/trainworld/scratch/plan-world-1223/` (usheads.py, watersrc.py).

## The task text is out of date
**Every delete the old plan listed is already on master** (be2103b5a, 12-17), and most docs were rewritten in that commit and
ffc3cb6bc. Checked one by one:

| Old plan's delete | On master |
|---|---|
| `build_city.BORDER_FACTOR_US`, `DECAY_POW_US`, `DECAY_KM_US`, wdc's `border_factor` 0.45 | gone, no reader |
| `usa.plan_hooks`' `decay_pow`, `decay_km`, `border_factor` | gone |
| `water.water_geometries`, `TIGER_AREAWATER`, `TIGER_STATES`, the TIGER branch and its source entry | gone. `water.read_shp` stays: `canada.py:173` and `routes.py:1123` read it |
| queue job `t1933-us` | gone |
| `borders.json` `"US": 25`, and a test that the nine metros read it | in (`test_crossunit_borders.py:291`) |
| docs: demand-kernel, demand-worldwide's curve and border factor, adding-a-city-by-hand's table, data-register's US rows, zones, world-run | rewritten; no `@R@` token left |

**The packs agree**: all 237 US packs carry power 1, 25 km, no flat end, factor 1. All nine hand metros name OSM water, and no pack anywhere names TIGER
water. So **nothing here needs a rebuild of the nine**, and nothing is split off for one.

TIGER is still used for county outlines and census blocks (`tiger_counties.py`, `spread.py`, `build_city.TIGER_BLOCKS`). That is not
water code and stays.

## What is really left
The old plan searched pipeline, tools, checks and app, not the sim. There the US-only curve is still written as a rule:
1. `sim/src/demand/kernel/gravity.rs`: `US_DECAY_KM` (30), `US_DECAY_POW` (0.8), `FLAT_NEAR_KM` (2) and `flat_near_km`, which gives "the US curve" and Japan no
   flat near end and every other country 2 km.
2. `sim/src/demand/kernel.rs` and `api/setup.rs`: comments saying the default curve is the US packs'.
3. Five stale doc lines and two decisions (below).

**A player sees nothing from any of it.** It is worth one small landing because the next agent reading `flat_near_km` would believe the US has its own
curve, which is false for all 237 packs. If a builder is short, the doc lines alone are 8 minutes and the rest can wait.

## The simplest model
**Invariant: a pack's commute curve comes from its header or its country's reach; no code picks one by country.** Both ways into `flat_near_km` are already closed:
`build_city.add_gravity` and `coarse_zones.py` always pass `--decay-flat-km`, `--keep-zones` takes the pack's own, and `borders.json` has a default reach,
so the joint solve never gets to it.

## Readers of what goes
- `flat_near_km`: `bin/pack_gravity.rs:114` (and its usage comment `:9`), `joint_solve.rs:93`, `kernel/tests.rs:2768-2772`.
- `US_DECAY_KM`, `US_DECAY_POW`: `kernel/gravity.rs:759`, `kernel.rs:324-325` (`Params::default`), `kernel/tests.rs:2768`.
- `FLAT_NEAR_KM`: `kernel/gravity.rs:763`, `kernel/tests.rs:2769-2773`, `docs/demand-kernel.md:61`.
- `joint_gravity --flat-km`: no caller in pipeline, tools or checks.
- `Params::default`'s curve: overwritten by the header in `api/setup.rs:49-54`. A city with no gravity block uses it, and no shipped pack is one (tests only).

## Places that change
- `kernel/gravity.rs`: drop the three constants and the function.
- `kernel.rs`: `Params::default` keeps **the same two numbers**, 30 and 0.8, as plain values, with a comment that they serve only a city without a
  gravity block (test cities). Changing them would move many tests' expected figures for no gain. Rewrite the field's comment: the header or the country's
  reach sets the curve. `api/setup.rs`: the comment the same.
- `bin/pack_gravity.rs`: without `--decay-flat-km` and `--keep-zones`, the flat near end is 0. Usage comment too.
- `joint_solve.rs` `solve`: a solved country with no reach stops with a message naming `commute_reach_default_km`; the `--flat-km` branch goes. A fixed neighbour
  still keeps its own curve.
- `kernel/tests.rs` `flat_near_end`: its four asserts on `flat_near_km` go with the function, and `FLAT_NEAR_KM` becomes the test's own 2.0. **Approved here as part of
  the delete**; its other asserts stay as they are.
- **Keep** `Curve::flat_km`, `PackGravity::flat_km` and `decay_flat_km`: packs of countries not solved yet (Tajikistan, Panama, Puerto Rico and others) still
  carry a flat end, and the game must read it.

Docs:
- `docs/demand-kernel.md` "The curve": "one value for every US pack" becomes one value per country. "The flat near end": drop the name `FLAT_NEAR_KM`.
- `docs/zones.md` "4. Commutes between zones": drop the aside that a pack in a country with no reach gets the flat end.
- `docs/demand-worldwide.md`, routed walks: "the water mask is TIGER's in the US and OSM's elsewhere" becomes OSM everywhere but Toronto (StatCan).
- `docs/data-register.md`, "Everywhere: ... water from OSM (TIGER and StatCan in the US and Canada)": OSM, StatCan for Toronto only. Of 4,925 packs, only `tor` has a mask
  that is not OSM.
- `docs/adding-a-city-by-hand.md`, "A national border": drop the clause that the US water mask treats land outside the TIGER states as sea.
- `DECISIONS.md` 2026-10-24 (T-198) and 2026-10-13 (T-171): the US curve in one ended with the 12-19 solve, and the 0.23 in the other is gone, not "goes with".
- Comments: `pipeline/osm_water.py:1` "(the US packs keep TIGER)"; `checks/pack_gate.py:62, 66` "TIGER mask" (Toronto's StatCan mask is the only case left).

The country docs and register rows for the countries solved since December are T-7178, not this.

## Deletes
- `US_DECAY_KM`, `US_DECAY_POW`, `FLAT_NEAR_KM`, `flat_near_km` in `trainworld/sim/src/demand/kernel/gravity.rs`
- `--flat-km` and the no-reach curve in `trainworld/sim/src/demand/joint_solve.rs`

## Left out, for the orchestrator to judge
The old cut for **every** country is dead too, now that all have a reach: `cross::line_factor`'s fallback, `--admin1` and the taper on lines inside a country;
`tier0.choose_curve` past its first line with `fit_curve`, `fit_curve_bands`, `borrowed_curve` and the `curve` keys; Toronto's `decay_pow`, `decay_km`, `border_factor`.
It isn't US-only, three research scripts in `pipeline/curves/` import parts of it, and no player would notice. I'd file it as one P4 delete, or leave it.

## What the player will see
Nothing. No figure, file or pack changes.

## Not asked for
Nothing. No call of Anita's is needed.

## Edit time
None. Nothing the game runs changes; the default curve's numbers stay.

## Derived state
None.

## Production files
- `trainworld/sim/src/demand/kernel/gravity.rs#flat_near_km#US_DECAY_KM#US_DECAY_POW#FLAT_NEAR_KM`
- `trainworld/sim/src/demand/kernel.rs#Params#default`
- `trainworld/sim/src/demand/api/setup.rs#new`
- `trainworld/sim/src/demand/joint_solve.rs#solve`
- `trainworld/sim/src/bin/pack_gravity.rs#main`
- `trainworld/sim/src/demand/kernel/tests.rs#flat_near_end`
- `trainworld/pipeline/osm_water.py`
- `trainworld/checks/pack_gate.py`
- `trainworld/docs/demand-kernel.md`
- `trainworld/docs/demand-worldwide.md`
- `trainworld/docs/zones.md`
- `trainworld/docs/data-register.md`
- `trainworld/docs/adding-a-city-by-hand.md`
- `trainworld/DECISIONS.md`

## Tests and done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` (the joint solve's two reach tests and `flat_near_end` cover the paths touched)
- `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_crossunit_borders.py trainworld/pipeline/test_osm_water.py` (18 tests, pass on master today)
- `node trainworld/checks/gates.mjs --change delete`
- The count: a search for `US_DECAY`, `flat_near_km`, `FLAT_NEAR_KM`, `BORDER_FACTOR_US`, `AREAWATER` and `water_geometries` over sim, pipeline, checks, tools and docs finds only
  `water.py`'s line on how OSM water compared with TIGER's.

No game run or benchmark. No new test: a deleted function needs none.

**When to land**: a change to the sim's demand code makes the next market step work out every row again, perhaps 10-20 minutes once (all four runs on 12-23
did so already). Land it when no queue job runs, best after the t5548 jobs end.

## Goals
None made less true. No track rule rows.

## Estimate
20 minutes, one builder (Sonnet): 10 for the sim part with its test run, 10 for the docs. The task closes with it, no `--left`.

VERDICT: simplest

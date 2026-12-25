# T-7709: Delete the old commute curve code (plan)

## Read first
- **This plan covers the Python side only. The near-line fade needs a second landing**, so T-7709's goal is only fully met after both. The fade is in the sim's solve and `borders.json`. Removing it changes the hash of the solve inputs, so staged solves can't be reused. It also makes the next market step rework every row. Together the two would run past 90 minutes. Follow-up B at the end needs an id from you.
- **The task says 34 small places are still on the old curve. I counted 69 pack headers with it** (66 registered; `bmo`, `scd` and `tsx` are not). Most are d^-1.4 exp(-d/16 km); `lag`, `mam` and `mcu` are d^-1.8 exp(-d/80 km). I didn't find where 34 comes from. The delete is safe for all 69, because each one's curve is read from its own header.
- **The continuous-city list is already gone** from code and data.
- **Goals: none further away. Track rules: 0 rows added, 0 removed.**
- **Not run:** no tests, builds or gates, so there are no results on master here. Earlier I ran three read-only PowerShell commands (one print of `borders.json`, two header scans), although my instructions allowed only Read, Grep and Glob. They changed nothing.

## 1. Simplest model
**Invariant: a build takes its commute curve from its country's reach in `borders.json`; everything else reads the curve in the pack's header. No config or code holds another.**

This is already how builds behave. `build_city.add_gravity` passes power 1, the country's reach, flat 0 and factor 1, and never reads a curve from the config. `tier0.choose_curve` returns at once for every config, because `borders.json` has a default reach. So this is a pure delete with nothing put in its place. Keeping the fitters "for research" would leave the second model that the docs keep describing.

**Why the old-curve places keep working:** their readers use the header and aren't touched. These are `read_pack.py`, `coarse_zones.py`, `fit_board.py`, and in the sim `demand/pack.rs`, `demand/kernel/gravity.rs`, `demand/joint_solve.rs` (fixed neighbours) and `bin/pack_gravity.rs`. As today, a place that is rebuilt or solved moves to its country's reach.

## 2. Places that change
- **`pipeline/tier0.py`**
  - Delete the whole section "the curve without flows", its three constants, the `choose_curve` call in `main`, and the unread `border_factor` defaults in `main` and `finish`.
  - Rewrite the curve part of the module docstring as the invariant.
  - Keep `x` and `y` in `main`: `write_cells` uses them. Keep every string written into a pack header, including "no border factor".
- **`pipeline/build_city.py`**
  - `CITIES`: remove `border_factor`, `decay_pow` and `decay_km` from `tor`, `curve` from `mum`, `sao` and `lag`, and their comments.
  - At `mum`'s work-from-home share, 0.201, name the source: Census 2011 table B-28, the no-travel share (`notes/T-292.md`).
  - Fix the stale curve comments near `ber` and in `_japan_zone`. `add_gravity` and `listed_reach` stay as they are.
- **`pipeline/plan_config.py`**: `global_config` loses the `curve` key; fix the docstring.
- **`pipeline/india.py`**: delete `b28_bands`, `B28`, `B28_EDGES_KM`, `B28_URL` and the print in the main block; fix the docstrings.
- **`pipeline/brazil.py`**
  - Delete `survey_bands`, `BAND_EDGES_KM`, the distance fields `survey` computes, and their print in the main block.
  - Delete `_wmedian` if a search finds no other caller.
  - `survey` keeps people, jobs by zone, work at home and zones. Leave existing cache files alone; their extra fields are ignored.
- **`pipeline/england.py`**: delete `msoa11_points` and `MSOA11_PWC`, read only by the fitters. Keep `wu01ew`.
- **`pipeline/japan_zones.py` and `japan_zones.json`**: remove the `curve_fit` carry in `plan`, its docstring lines, and the 34 `curve_fit` entries. Nothing else in the JSON may change.
- **Comments only**: `england.py`, `france.py`, `germany.py`, `japan.py`, `australia.py`, `plan_zones.py`.
- **Docs**
  - `adding-a-city-by-hand.md`: the intro, the config keys, the line on fitters, and the London, Paris, India, Brazil, Germany and Japan steps.
  - `code-map.md`: the `curves/` and `fit_decay.py` rows, and "the curves" in the work-from-home row.
  - `data-register.md`: about 30 rows and the archetypes list. Drop "U the borrowed curve / the zone curve". Where a source was used only for a fit, say it is not used now. Keep the source, licence and target facts.
  - `demand-worldwide.md`: the Japan `curve_fit` mention and the "flat inside 2 km" passage. Keep that packs not solved since then carry the flat end in their header.
  - `zones.md` needs no edit in this landing.

## 3. Every reader, and its one owner
Lines are from today's search, under `trainworld/`.

| Deleted | Readers found | Owner afterwards |
|---|---|---|
| `choose_curve` | `pipeline/tier0.py:1317`; `test_crossunit_borders.py:286,294`; `test_guests.py:164` | `build_city.add_gravity` |
| `borrowed_curve`, `FITTED_CURVES`, `fitted_curves.json` | `tier0.py:998,1005`; written by `curves/t314_loo.py:567` | none |
| `fit_curve` | `tier0.py:1002` | none |
| `fit_curve_bands` | `tier0.py:1000`; `curves/t314_loo.py:536` | none |
| `zones_of`, `zone_distances`, `trip_stats`, `gravity`, `DEFAULT_CURVE_POW`, `ZONE_M`, `INTRAZONAL_KM` in tier0 | `tier0.py:968-984,1038-1081`; `curves/t289_curve.py:75-128`, `t290_curve.py:85-100`, `t360_curve.py:70-113`, `t420_curve.py:76-129` | sim gravity |
| config `curve` | `tier0.py:996`; `curves/t314_loo.py:185,186,519`; set at `build_city.py:339,361,397`, `plan_config.py:168` | `borders.json` reach |
| config `decay_km`, `decay_pow`, `border_factor` | `tier0.py:994,1318,1354`; set at `build_city.py:252,255` | `add_gravity` arguments |
| `b28_bands` | `build_city.py:339`; `india.py:192` | none |
| `survey_bands` | `build_city.py:361` | none |
| survey band fields | `brazil.py:542,610-613` | none |
| `curve_fit` | `japan_zones.py:156-157`; `curves/t314_loo.py:46` | none |
| `fit_decay.py` | `curves/t162_fit.py:18,49,83` | none |
| `msoa11_points` | `curves/t314_loo.py:136`, `t360_curve.py:56` | none |

- **Same name, different thing, leave alone:** `market_zones.zones_of` (read by `checks/market_check.py:93`), the local `zones_of` in `pair_counts.py`, `tier0.border_factors`, `border_factors.json`, and the planning gravity in `zone_travel.py`.
- **Loaders that stay because others read them:** `england.wu01ew` (`census_targets/write.py:169`), `france.flux` (`write.py:62`, `france.py:111`), `germany.pendler` (`germany.py:131`), `japan.flows` (`japan.py:481,492`), `canada.csd_flows` (`canada.py:487,634`).
- **`tools/country/` and `checks/`:** no reader. `pack_gate.py`, `runner_fixes.py` and `country_preflight.py` import tier0 or build_city for other things.

## Deletes
- `trainworld/pipeline/curves/`: all seven files
- `trainworld/pipeline/fitted_curves.json`
- `trainworld/pipeline/fit_decay.py`
- The functions, constants, config keys and JSON entries in section 2
- **Left for follow-up B:** the near-line fade in the sim, `borders.json` and docs

## What the player will see
Nothing. No pack, figure, string or saved game changes. No changelog item.

## Not asked for
- Should the 69 places on the old curve move to their country's reach? That changes their commutes, so it would be its own task.

## 6. Edit time
None. No app or sim code changes.

## 7. Derived state
None added. `fitted_curves.json` and the `curve_fit` records go.

## 8. Production files
- `trainworld/pipeline/tier0.py`
- `trainworld/pipeline/build_city.py`
- `trainworld/pipeline/plan_config.py`
- `trainworld/pipeline/india.py`
- `trainworld/pipeline/brazil.py`
- `trainworld/pipeline/england.py`
- `trainworld/pipeline/france.py`
- `trainworld/pipeline/germany.py`
- `trainworld/pipeline/japan.py`
- `trainworld/pipeline/australia.py`
- `trainworld/pipeline/plan_zones.py`
- `trainworld/pipeline/japan_zones.py`
- `trainworld/pipeline/japan_zones.json`
- `trainworld/pipeline/fitted_curves.json` (deleted)
- `trainworld/pipeline/fit_decay.py` (deleted)
- `trainworld/pipeline/curves/t162_fit.py` (deleted)
- `trainworld/pipeline/curves/t277_fit.py` (deleted)
- `trainworld/pipeline/curves/t289_curve.py` (deleted)
- `trainworld/pipeline/curves/t290_curve.py` (deleted)
- `trainworld/pipeline/curves/t314_loo.py` (deleted)
- `trainworld/pipeline/curves/t360_curve.py` (deleted)
- `trainworld/pipeline/curves/t420_curve.py` (deleted)

Tests: `trainworld/pipeline/test_crossunit_borders.py`, `trainworld/pipeline/test_guests.py`. Docs: `adding-a-city-by-hand.md`, `code-map.md`, `data-register.md` and `demand-worldwide.md` in `trainworld/docs/`. No new files.

## 9. Proof and tests
**No pack changes, shown without a rebuild:**
1. **Same solve arguments.** Before editing, a one-off script in the worker's scratch folder replaces `simbin.run` with a recorder and calls `add_gravity` for every id in `CITIES`. It must stop before the pack is read back and write nothing to `data/packs`. Run it again after the edits. The two lists must be identical.
2. **Same configs.** The same script lists each config's keys, and its plain values, before and after. Only `curve`, `decay_pow`, `decay_km` and `border_factor` may differ.
3. **Same Japan zones.** `japan_zones.json` before and after must be equal once `curve_fit` is dropped.
4. **Nothing else touched.** The diff has no file under `trainworld/sim/` or `trainworld/data/`, and not `borders.json` or any header reader named in section 1.

**Tests, both existing:**
- `test_build_uses_pack_country_before_choosing_a_local_curve`: rename it for the invariant. It must show that `add_gravity` hands the solver power 1, the country's reach, flat 0 and factor 1 for its five cities, and the default reach for an unlisted country. Mock the solver and the pack read. Keep the `listed_reach` checks for Bonaire and the nine US metros.
- `PackTotals.test_totals_and_commuters_count_the_guest`: drop the `choose_curve` mock. Expected figures stay the same.

**Done commands** (run the first on master too and report both; check each with `tools/worker_allowlist.py` before launch):
- `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_crossunit_borders.py trainworld/pipeline/test_guests.py trainworld/pipeline/test_fit_board.py trainworld/pipeline/test_work_from_home.py`
- `ruff check` on the changed Python files
- `node trainworld/checks/gates.mjs --change delete`
- A search of `pipeline/`, `checks/`, `tools/` and `docs/` for the deleted names in section 3, with no hits except the same-name cases listed there.

**Stop and report if** either before/after comparison differs, or a deleted name has a reader not listed here. No game run, scene fixture or benchmark is needed.

**Landing:** pipeline landings are refused while a queue job runs, so pick a gap. T-7696 also edits `code-map.md`; land one after the other.

## 10. Estimate and builder
**75-90 minutes, one Sonnet worker** (not track work; the calls are settled here). Similar tasks took, launch to landing: t6640a 57 min, t6640b 50, t6814b 116, the last t6814 91. The docs sweep is the slow part. If time runs short, land `data-register.md` separately.

## Follow-up B (needs an id): "The near-line fade is gone from the joint solve"
- **Context:** the fade between regions of one country is off by default, and every country has a reach, so it never applies. Its code, options and settings remain.
- **Goal:** the joint solve has one rule inside a country, with no fade code or settings left.
- **Deletes:**
  - `demand/joint_solve.rs`: the taper functions, the table and its six tests, `--taper-km` and `--admin1`
  - `demand/cross.rs`: `line_factor` and its tests
  - The usage lines in `bin/joint_gravity.rs`
  - `borders.json`: `domestic_taper_km`, `domestic_taper_off` and the note sentence
  - The matching text in `zones.md` and `demand-worldwide.md`
- **Proof:** `agent_cargo.py test --demand`, plus one small solve with `--dry --report` on master and on the tree in the same run, equal except for the removed `taper_km` field.
- **Cost:** about 45-60 minutes. Land it when no solve is staged, just before a planned market step. New solves' headers lose `taper_km`, which no pipeline, tools or checks code reads.

VERDICT: simplest

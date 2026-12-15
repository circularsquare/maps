# T-6640 plan: no cut by default, a 10 km commute reach everywhere

Written 12-15 against master f0727b42c. Read-only planner; nothing was run except a count of the registry
(140 countries, 4,907 packs; 33 on the board, 107 not; 9 with no World Bank row: AI BL CU KP MF MS TW VE VG).

## Orchestrator's calls (world data orch 10, 12-15)

- US state cut inside the packs (border_factor 0.23, Washington 0.45): removed too, as planned. Her 12-12 "lets remove the
  state boundaries".
- The default replaces fitted curves (US LODES 30 km, Toronto, CN, IN, BR, KR city fits) at each country's next solve, as
  her 12-12 rule says (one reach, one shape). Before such a country's re-solve, world data gives it its own entry from its fit
  (T-6293), and the board holds it either way. Nothing to build for this here.
- No world-wide seed run. The "before" of a country not yet on the board is measured right before its re-solve (as Indonesia
  12-15: `fit_board.py measure ID --label "With cut, 12-15"`), by world data, one country at a time.
- `seams.py` on main right after L-B and before any solve: world data's step.
- The 27 entries at exactly 10 km stay (each was looked at on the board); dropping them is not this task.
- Her three "Not asked for" questions are put to her; the builds go ahead without them.

## Simplest model and invariant
- **Invariant: every country has one commute reach (its own `commute_reach_km` entry, else
  `commute_reach_default_km` 10 in borders.json), and every pack a solve writes takes it: power 1, no flat near end,
  and factor 1 between any two regions of its country, inside one pack or across packs. Every registered country
  whose packs change is measured on the fit board, and its live row keeps the figures it had on its previous packs.**
- One new key holds the 10 (no copy in code). `commute_reach` falls back to it in both readers, so `line_factor`
  already returns 1 for every country with no code change; `admin1_default` and `pack_line_default` lose their last
  production reader and go.
- **The US state cut lives in two more places** than `admin1_default`: inside 237 US packs (`border_factor` 0.23,
  Washington 0.45, written at build from `build_city.BORDER_FACTOR_US`), which joint_gravity reads for in-pack
  region pairs and for pairs one pack holds (New Jersey and Pennsylvania take Philadelphia's). Her "lets remove the
  state boundaries" needs those gone too, so a solved pack's own region pairs take the same domestic factor as pairs
  across packs, and the solve writes it into the header (the game's runtime gravity reads the header's factor,
  kernel/gravity.rs:1002, so header and solved factors must agree, as the curve already does).
- **Previous figure:** fit.json keeps one live and one candidate row per country (`update` replaces by country and
  state); the live row's `accepted` holds the old figures only while held (a clean measure overwrites it at once).
  So nothing stored today survives a clean re-measure. Simplest store: when `update` replaces a live row whose
  `packs` stamps differ, the new row takes `before` = the old row's `live`, `measured`, `reach`, `chosen`, `label`
  (one level; packs unchanged keeps the old `before`). Set in one place, never recomputed.
- Why nothing simpler: deriving "before" from candidate rows needs a candidate run per country; using `accepted`
  loses it on every clean measure; the board alone can't hold a country it has no row for (`country_stamps` and
  `measure_stale` iterate only existing rows, fit_board.py:297-309, :327-334).

## Two landings (board first, so no country solves at the default without a hold)
- **L-A "The fit board holds and compares every country"** (goals 2, 3). About 80-90 min. Astra.
- **L-B "No cut by default, 10 km reach"** (goal 1), {after:L-A}. About 50-60 min. Astra (one builder: the Rust is
  about 25 lines in the two functions T-6327 wrote; Neon for the Rust alone would be about 30 min if preferred).
- Between them (orchestrator, data run): seed the board with the current, with-cut figures of the 107 unlisted
  countries (`fit_board.py measure <codes>`, existing CLI), so each later re-solve has a "before". After L-B and
  before any solve: `seams.py` once on main (see "Seamless list" below).

## Changes, L-A (pipeline/fit_board.py, tools/fitboard/index.html)
- `geography`: a country with no World Bank row gets `bank` None instead of StopIteration; `traits` gdp None;
  `measure` name falls back to the card's area name, else the code. (Else those 9 countries error forever, and an
  error row cannot take a yes.)
- `country_stamps`: every country in the registry (read once per call), not only board rows; rows keep priority.
- `measure_stale(only=...)`: a country in `only` with no live row is measured and added; a failed measure adds a
  live row with `error` (held, as an existing row's failure is). Holding is unchanged: a first no-cut measure with
  no survey or range holds as "no survey" (`misses`, :80-85; `update`, :109-120), so goal 2 needs no new rule.
- `update`: the `before` rule above, live rows only.
- index.html:
  - Per number, two columns after "game / real": **Change** (game figure against `before`'s, signed whole percent,
    "No earlier figure" when none; in the "No cut" view the candidate against the live row) and **Others** (the
    game figure placed among the other countries' survey or census figures: "between Germany and Spain", "above
    all 11", "below all 11").
  - Plots: a country with a game figure and no real one is drawn as a game point only, so held unsurveyed
    countries show where they sit; the "omitted" line lists only countries missing the game figure or the trait.
  - Under the name of a row with `before`: "before: <label or date>, <reach> km".
- docs/world-run.md "Commute fit board": every registered country is measured when its files change; the board
  keeps the figures on the previous packs and shows the change.

## Changes, L-B
- **pipeline/borders.json:** add `commute_reach_default_km` 10; delete `admin1_default` and `pack_line_default`;
  rewrite the note's first sentences (every country has a reach; factor 1 inside a country, in a pack or across).
- **sim/src/demand/cross.rs `commute_reach`:** listed value, else `commute_reach_default_km`, else None (a borders
  file without the key: test fixtures only). `line_factor` unchanged.
- **pipeline/borders.py `commute_reach`:** the same; docstring still names cross.rs.
- **sim/src/bin/joint_gravity.rs `solve`:** one local `domestic(country)` = `--admin1` if given, else
  `cross::line_factor`, used for same-country pairs across packs (:266) and as a solved pack's `Pk.border` (:164;
  a fixed pack keeps its header's). The pack write (:927-931) sets `pg.border_factor` = `p.border`, beside the
  curve. Module doc :6 and :47-48.
- **pipeline/build_city.py `add_gravity`:** a pack with a reach builds at factor 1 (mirrors `line_factor`).
- Tests whose expected values change by design (the builder may change these, no question needed):
  cross.rs `commute_reach_sets_the_domestic_line_factor` (adds the default key: KR gets it, FR keeps 16) and
  `borders_json_national_factors_and_fi_ru_closed` (US 1.0, KR reach 10, no `pack_line_default`);
  test_crossunit_borders.py `test_commute_reach_and_line_factor` (KR 10 and 1.0, US 1.0) and
  `test_build_uses_pack_country_before_choosing_a_local_curve` (the KR case now takes 10 and no local curve).
  Any other expected value moving: stop and report.
- New test, copied from joint_gravity.rs `listed_commute_reach_sets_pair_and_written_curves`: an unlisted
  country's two packs under `commute_reach_default_km`, one with two regions and header `border_factor` 0.23, plus a
  `--fixed` pack: the solved packs' curves are [1, 10, 0], their pair 1.0, the two-region pack's written
  `border_factor` 1.0, and the fixed pack's header unchanged.
- Docs: SPEC.md :124-126; docs/demand-kernel.md :38-39, :60-61; docs/demand-worldwide.md :1408-1413;
  docs/zones.md :391-393; docs/world-run.md :371-372; docs/adding-a-city-by-hand.md :190-192;
  docs/demand-plain.md :14-19, :52-53; pipeline/tier0.py docstring :52-54; DECISIONS.md Demand (one line: default
  10 km, her 12-15). notes/no-cut-plan.md "How countries switch" is the orchestrator's to rewrite.

## Readers, from a search
| Thing | Readers | Owner |
|---|---|---|
| `commute_reach` | joint_gravity.rs:142; cross.rs:357; borders.py:50; build_city.py:956 (→ :968, tier0.py:985); fit_board.py:278, :341 | cross.rs / borders.py |
| `line_factor` | joint_gravity.rs:266; seams.py:173; tests cross.rs:781-807, test_crossunit_borders.py:280-283 | same |
| `admin1_default`, `pack_line_default` | cross.rs:360; borders.py:52; fixtures joint_gravity.rs:1361, :1570, :1598, cross.rs:779, test_seams.py:90, :227, :284 (fixtures keep them) | borders.json |
| pack `border_factor` | joint_gravity.rs:164, :212, :393, :473; pack.rs:297, :429; kernel/gravity.rs:1002, :1209; pack_gravity.rs:69, :106; coarse_zones.py:46; read_pack.py:67; curves/t314_loo.py:179; set by build_city.py:967, usa.py:326 | the pack header |
| fit.json rows | fit_board.py (all); index.html:84-95; freeze.py:406; rebuildq.py:328; run_commit.py:40 | fit_board.py |
| stamps / settle | world_run.py:1382-1386, :1838-1842; light_pass.py:225, :261; rebuildq.py:734, :839 | fit_board.py |

## Seamless list (correction to "dead once the default lands")
- It does **not** go dead by itself: joint_gravity applies a listed seamless factor ahead of the line factor
  (:263-264), and about 200 listed pairs sit at 0.50-0.99, so they would keep cutting at their next solve.
- `seams.py` computes base + t(1 - base) with base = `line_factor` = 1, so it rewrites every pair to 1.0. Every join
  and reseam runs it first (world_run.py:1577, :1779), but a failed run only warns (:1543) and solves the old list.
  Hence one `seams.py` run on main right after L-B. After it the list is a no-op; the first join names many packs
  "solved at an old seamless factor" (a note, expected: they are on the old cut anyway).
- Dead after L-B, left for the later cleanup task: the seamless list and seams.py; the near-line taper
  (`domestic_taper_*`, `taper_eligible`, acts only below 1); `line_factor`'s fallback; joint_gravity's unlisted-curve
  branch and `--flat-km`; `kernel::flat_near_km` (only pack_gravity's fallback, no caller hits it);
  `tier0.choose_curve` and its fits (`fit_curve`, `fit_curve_bands`, `borrowed_curve`, fitted_curves.json) in the
  build path; build_city's `DECAY_*_US`, per-city curves (tor, the CN, IN, BR, KR fits), `BORDER_FACTOR_US`,
  Washington's 0.45, usa.py's curve and factor keys. Hand-listed `border_pairs.json` pairs stay (real barriers).

## Deletes
- L-B: borders.json `admin1_default` and `pack_line_default`. Nothing else (the rest waits for the cleanup task).

## What the player will see
Nothing at either landing: no pack is re-solved. At each unlisted country's next solve, commuting between zones of
one country is no longer cut (0.5 today, 0.23 across US states, New Jersey to New York included), and the
country's commute curve becomes 10 km. Each such country waits on the fit board for Anita's look before that freeze
can be published. No player text; changelog item when the first re-solved country ships, not at landing.

## Not asked for
- Show "10 km, default" on the board for a country with no entry of its own? Today a reader tells by
  borders.json (a country absent from `commute_reach_km` is on the default) and by the pack header's `decay_km`.
- Hold an unsurveyed country again when a number moves more than 40% from its accepted figure? After its first yes
  it never holds again, whatever moves (`misses` only knows "no survey" for it).
- Show the survey gap as a percent ("+23%") beside the new Change column, instead of "×1.23"?

## Edit time
No game edit work. Pipeline: `country_stamps` now stats every registered pack (about 15,000 stats, under a second)
and must read the registry (3.4 MB) once per call, not once per country. `settle` measures every country whose
files changed: 30 European countries took about 6.5 min on 12-15; India (781 packs) and China (717) are unmeasured,
and a world-wide market pass could near fit_board's 7,200 s step limit. The seed run will time them.

## Derived state
`before` is stored, set only in `update`. The written header `border_factor` matches the solve, as the curve does.

## Production files
- L-A: trainworld/pipeline/fit_board.py, trainworld/pipeline/test_fit_board.py, trainworld/tools/fitboard/index.html,
  trainworld/docs/world-run.md
- L-B: trainworld/pipeline/borders.json, trainworld/pipeline/borders.py, trainworld/pipeline/build_city.py,
  trainworld/pipeline/test_crossunit_borders.py, trainworld/sim/src/demand/cross.rs#commute_reach#commute_reach_sets_the_domestic_line_factor#borders_json_national_factors_and_fi_ru_closed,
  trainworld/sim/src/bin/joint_gravity.rs#solve#listed_commute_reach_sets_pair_and_written_curves, trainworld/SPEC.md,
  trainworld/docs/demand-kernel.md, trainworld/docs/demand-worldwide.md, trainworld/docs/zones.md,
  trainworld/docs/world-run.md, trainworld/docs/adding-a-city-by-hand.md, trainworld/docs/demand-plain.md,
  trainworld/pipeline/tier0.py (docstring), trainworld/DECISIONS.md

## Done command, tests, fixtures
- L-A: `venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_fit_board.py trainworld/pipeline/test_freeze_carry.py trainworld/tools/test_rebuildq.py`; `node trainworld/checks/gates.mjs --change feature`.
  New tests (fixtures: `test_windows_own_only_changes_inside_the_measured_area` for registry, World Bank file and
  settle; `test_reach_change_only_refreshes_header_metadata` for stamps): a registered country with no row whose
  pack changes is measured and held "no survey"; one whose packs don't change is not measured; a re-measure on new
  packs keeps the old live figures as `before`, a reach-only refresh keeps the old `before`; a country with no
  World Bank row measures with gdp None. Screenshot of http://localhost:8800/twfit/ after landing (orchestrator).
- L-B: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand`; `venv/Scripts/python.exe -I -m unittest trainworld/pipeline/test_crossunit_borders.py trainworld/pipeline/test_seams.py trainworld/pipeline/test_fit_board.py`;
  `venv/Scripts/python.exe trainworld/pipeline/seams.py --dry` (every pair 1.0); gates `--change feature`.
  Budget: "Trip figures, sim" without `--full` and no NYC figure diff (nothing is re-solved).

## Estimate
- T-6327 (cross.rs and joint_gravity.rs, 189 lines, Astra): about 49 min launch to landing. T-6328 (119 lines): 87.
  T-6431 (88 lines): 81. L-A about 200 lines: 80-90 min. L-B about 150 lines, most of them docs: 50-60 min.

VERDICT: simplest

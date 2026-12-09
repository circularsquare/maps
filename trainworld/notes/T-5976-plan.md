# T-5976 plan: every survey target stored once, converted to the game's trip

## What the player will see

Nothing. This stores survey figures and makes the fit scripts refuse mismatched ones. No trip figure moves, no pack is rebuilt, and no long-trip total is cut.

## Simplest model: one file, one reader

- **The invariant.** Every survey figure a fit or compare script uses exists once, already in the game's trip: one-way legs, every resident, average day of the year, straight-line km, and a named scope (domestic, international or both). Nothing converts a survey figure at the point where it is used.
- **File: `trainworld/pipeline/survey_targets.json`**. Written by hand and stored. Nothing builds it, so there is no derived state. It sits beside `longhaul.json` and `market_pull.json`, the other fit inputs.
  - `sources`: one card per survey, keyed by id (`mlit_pt_2021`, `mlit_ir_fy2015`, `emp_2019`, `jnto_2019`, `ons_2019`, `ntto_2019`, `india_2019`; T-5960 adds `nhts_2017`). Each card has the 12 fields of artifacts/trainworld/targets/card-fields.md, short, copied from cards-sources.md. An inferred field is marked "(inferred: why)".
  - `targets`: one row per figure. Required fields: `{id, source, country, scope, modes ("all" or a list), purposes ("all" or what is left out), band [lo_km, hi_km|null], value, bound ("floor" | "within"), steps}`. Optional fields: `region` (a part of the country, such as NHTS's northeast), `dest` (the destination region of an international row, such as NTTO's "Europe") and `n` (the sample count, for a fit's weights).
  - `value` is legs per resident per average day. `steps` is the conversion written out once as text with its arithmetic (round trips x 2, annual / 365, ages 5+ to all residents, route km / 1.3, interpolation onto band edges).
  - Long-trip rows (100 km and over) are `floor` (her 12-09). A row with partial modes or purposes (MLIT FY2015: trunk modes, no commuting) can only be `floor`.
- **Reader: `trainworld/pipeline/survey_targets.py`**, about 120 lines.
  - `rows(country, scope, modes="all", day="average", edges=None, region=None)` returns the matching rows. It refuses (raises an error that names the row and the field) when:
    - the caller's scope differs from the row's;
    - the caller's modes differ and the row is not a floor;
    - the caller's day is not "average";
    - a row's band is not a union of the caller's `edges`.
    - The edges are always the caller's own. `compare` passes the `"bands"` list that `trip_bands --json` already writes (`bin/trip_bands.rs`, the JSON header), so nothing is copied. longhaul_fit passes its own fine `BANDS`. That one rule covers both, and no sim edit is needed.
  - `compare <trip_bands.json> --country JP --scope domestic` prints game, survey and ratio per row, plus a floor pass or fail.
  - Every domestic or international comparison prints elsewhere (trips to unzoned cells) as its own `unknown` line with its size, as a share of the compared figure. Elsewhere has no destination country on record today (`leaving_by[place]` is one number), so it is never assigned a scope. The `both` scope already includes it.

**Readers of survey figures today** (grep for the survey files, MLIT, EMP, NHTS, MiD, targets, bands, trip_bands):

| Reader | Reads | Fate |
|---|---|---|
| `pipeline/longhaul_fit.py` `targets()`, `ABROAD`, `US_ABROAD` | nhts_long.json (15 fine bands from 50 km, `ne` and `us`, with `n`, weekday); JNTO/ONS/India and NTTO-by-region constants (annual / 365) | moves to the reader |
| `research/intercity/market_fit.py` (T-276) | nhts_long.json | deleted with `market_fit.json`; its fit (R 0.107, A 2.37) is already constants in longhaul_fit and the sim |
| `research/intercity/nhts_long.py` | raw NHTS 2017 | stays as evidence (it reads raw data, not targets); its docstring's "fitted to these (pipeline/market_fit.py)" now names longhaul_fit and survey_targets.json |
| scratch `t5548j/bands.py`, `t5548j/fit.py`, `t5548k/bands8.py`, `t5548k/fr300.py`, `t5975/bands.py` (untracked) | jp_trips_by_distance_2021.json; hard-coded 0.0168, 0.0059, 0.013, 0.0065 | replaced by `survey_targets.py compare`; deleted at landing (decision 6) |
| `notes/T-3240/bands.py` and its importers | | already deleted by T-5975 |

**longhaul_fit's port:**
- `ABROAD` and `US_ABROAD` become international rows: JP, GB and IN, plus US by `dest`. They are already annual / 365, so they are already the average day.
- `targets()` asks `rows("US", "both", edges=BANDS, region=...)` for the NHTS bands. Those rows wait for T-5960: the average-day NHTS block needs `nhts_long.py` run on the raw zip, which a worker may not run. Until then the reader refuses by name ("no US rows: T-5960 stores them"), alongside the day refusal of decision 1.
- `US_OVER_5000` is a judgement, not a survey, so it stays a named constant.
- No longhaul_fit run happens in this task.

Out of scope (not survey trip-rate targets): `pipeline/everyday_rates.py` (survey outing rates as a sim input), `pipeline/calib.py` with `calib_*.py` (station counts; `NHTS_NY` mode shares), `notes/T-3240/compare.py` and `research/intercity/T-3254-pairs.md` (operator pair counts, which are T-5960's rows), `research/weekend/*` (weekend factors, a sim input), census commute targets `targets/<cc>_target.json` (T-5548's census check).

## One landing, about 100 min

From `agent_tokens.py stats`: Tooling has a median of 12 min and Trip figures a median of 45. T-5975, a counter split of similar size, was planned at 60-75 min.

- Cards: MLIT PT 2021, MLIT FY2015, EMP 2019, JNTO, ONS, NTTO, India.
- Japan rows:
  - The 2021 person-trip bands up to 20 km: weekday and holiday tables weighted to an average day, ages 5+ to all residents, route km / 1.3 onto trip_bands' edges.
  - MLIT FY2015 floors: 100-300 km about 0.022 and 300+ 0.0093 per average day.
- France: the EMP 500+ km figure (0.0044 + 0.0027 = 0.0071, scope both, ages 6+ scaled to all residents) as the floor for 300+ km. There is no domestic 300+ row because the tables don't give one.
- International rows from JNTO, ONS, India and NTTO.
- The reader, its test, the longhaul_fit port, the deletion of `market_fit.py` and `market_fit.json`, the nhts_long.py docstring, and the code-map and data-register lines.
- The arithmetic is done once in a scratch script, which is deleted.
- At landing, file the pipeline split of elsewhere by destination country as its own task (decision 7). T-5975 measured elsewhere at 5.2% of long trips for Japan and 16.4% for France.
- Moved to T-5960, which already refits longhaul_fit on all-mode figures: the NHTS average-day block, its run on `data/raw/nhts2017/csv.zip`, and the US rows.

## Files, tests, done

- `--files`: trainworld/pipeline/survey_targets.json, trainworld/pipeline/survey_targets.py, trainworld/pipeline/test_survey_targets.py, trainworld/pipeline/longhaul_fit.py, trainworld/research/intercity/nhts_long.py, trainworld/research/intercity/market_fit.py, trainworld/research/intercity/market_fit.json, trainworld/docs/code-map.md, trainworld/docs/data-register.md. The `DECAY_A` comment in `sim/src/demand/intercity.rs` (pointing at the deleting commit, decision 4) is landed by the world-data builder.
- Tests: `test_survey_targets.py` checks:
  - one refusal each for scope, modes on a non-floor, day, and an off-edge band;
  - that every row's source exists;
  - `compare` on a six-line fixture shaped like `trip_bands --json` (its `"bands"`, `domestic`, `international`, `both` and `elsewhere` keys) prints each row, and the unknown line.
- Done command, which a worker can run (checked with `worker_allowlist.py`: allowed for both runners):
  - `venv\Scripts\python.exe -m unittest trainworld/pipeline/test_survey_targets.py`
  - then `venv\Scripts\python.exe -m py_compile trainworld/pipeline/longhaul_fit.py`
  - then `node trainworld/checks/gates.mjs --change tooling`.
- Refused to workers, so these are the orchestrator's or builder's at landing:
  - `survey_targets.py compare`: not a `PIPELINE_READS` form;
  - `trip_bands`: agent_cargo refuses `cargo run`;
  - `nhts_long.py`: research/ is not a worker folder;
  - `longhaul_fit.py`.
- At landing the builder runs `trip_bands --json --day average` on Japan's 41 packs, then `survey_targets.py compare ... --country JP --scope domestic`, beside the landing and not blocking it.

## Plan check

- VERDICT: simplest. One stored file, written by hand, with one reader; no conversion runs at use. The band rule takes the caller's edges, so no sim edit is needed.
- Edit time ok: pipeline, research and docs only, plus one sim comment. Nothing runs during a player's edit, a solve or a frame.
- Derived state: none. The file is the source; nhts_long.json and the Japan JSON stay as evidence only.
- Visible: as asked (nothing).
- Gaps:
  - The NHTS rows move to T-5960, so longhaul_fit stays refused until then (as decision 1 already has it).
  - `compare` can't be run by a worker until `PIPELINE_READS` lists it. Adding it is the orchestrator's call: it only reads and prints.
  - Operator pair counts wait for T-5960 (decision 5).
  - MiD 2017 is left out: its scope is unknown and it has no band table.
  - The elsewhere split is a separate task.

## Decisions (world data orch 13, 12-09)
1. longhaul_fit's weekday model: accept the reader's refusal until T-5960 moves it to the average day; no Python copy of the sim's day rates.
2. NHTS: store as scope "both", marked inferred (a one-day diary records every trip that day).
3. Japan 2021 person-trip survey: scope "domestic", marked inferred.
4. market_fit.py and its JSON: delete; the DECAY_A comment in intercity.rs names T-5976 as where its source went (sim/src/demand/intercity.rs is in --files).
5. Operator pair counts: not now; T-5960 adds them to the same file.
6. T-5548's scratch scripts (t5548j, t5548k, t5975 bands/fit): world data's own; delete at the landing.
7. File at landing: the pipeline split of elsewhere trips by destination country, plus the market-row rebuild it needs.

Plan check 2 (12-09): VERDICT simplest; its two gaps taken: intercity.rs in --files with the comment naming T-5976, and test_survey_targets.py also exercises longhaul_fit's ABROAD/US_ABROAD lookup and its refusal until T-5960.

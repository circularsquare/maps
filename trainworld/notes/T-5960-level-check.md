VERDICT: simplest
Two multipliers (`kR`, `kT`) over master's `g` and `t` match how [build.rs:317-322](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L317-L322) applies `rule.r` and `rule.rt` on top of stored normalisers (`zone_ng`, `zone_nt`), so level scenarios need no `Field` rebuild and any world pair lands rows-only ([market_zones.py:683-703](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_zones.py#L683-L703)). One world pair is tried first (Model 0), and US/JP counts tilt opposite ways across 300 km so a single scalar fails ([us-long-trips-nhts-vs-nextgen.md:50-56](file:///C:/Users/anita/projects/maps/trainworld/research/us-long-trips-nhts-vs-nextgen.md#L50-L56)).

2. edit time ok
Pure offline Python pipeline tooling and survey data (`pipeline/`); nothing in `sim/` or `app/`, and no normaliser rebuild per scenario.

3. derived state: none
`survey_targets.json` is hand-written source data; `longtrip_fit.py --fit --levels` is read-only and writes only to `artifacts/trainworld/t5960/levels/`.

4. visible: as asked
No game values change in this round (read-only fit); if the world pair lands later it follows her 12-16 direction (fit trip rates and income power, Japan keeps no pull).

4b. limits: ok
Stop rules compare against master in the same run (`(1, 1)` gives `1.000`, `(2, 2)` gives exact `2.0x` on domestic pairs and rates); no fixed speed/memory numbers and no limits removed.

5. gaps: three fixes needed before launch (other readers verified: `Market.directed` has callers only in [longtrip_fit.py:271-316](file:///C:/Users/anita/projects/maps/.tw-trees/t5960p/trainworld/pipeline/longtrip_fit.py#L271-L316) of `t5960p`, `BANDS` only in `longtrip_fit.py`, `worker_allowlist.py:58` already allows `--check` and `--fit`, and no prices/new game modes are added):
- **`us-nextgen-300-up` in `survey_targets.json` will break `survey_targets.tiling()` and `fit_board.py` on US:** [fit_board.py:289](file:///C:/Users/anita/projects/maps/trainworld/pipeline/fit_board.py#L289) runs `survey.tiling(survey.rows("US", "domestic", ...))` (called on `measure US` and at `freeze.freeze()`). Today US tiles `us-nhts-0-2`..`50-100` (`within`), `us-nhts-100-300` (`floor`), `us-nhts-300-up` (`floor`) ([survey_targets.json:563-578](file:///C:/Users/anita/projects/maps/trainworld/pipeline/survey_targets.json#L563-L578)). Adding a second US domestic `floor` row at `[300, null]` gives [survey_targets.py:73-76](file:///C:/Users/anita/projects/maps/.tw-trees/t5960p/trainworld/pipeline/survey_targets.py#L73-L76) two choices at `300 km` and raises `Mismatch`, and [test_survey_targets.py:122-127](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_survey_targets.py#L122-L127) does not test US tiling so it would pass unnoticed. Fix: filter `tiling` in `fit_board.py` (or `survey_targets.tiling`) to the `0`-start survey's `source` (which [fit_board.py:181-182](file:///C:/Users/anita/projects/maps/trainworld/pipeline/fit_board.py#L181-L182) already selects) and add `"US"` to `test_distance_classes` in `test_survey_targets.py`.
- **`Scenario.rates()` hardcodes `"100-300"` and `"300+"`:** adding `("25-100", 25.0, 100.0)` to `BANDS` ([T-5960-level-plan.md:94](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5960-level-plan.md#L94)) will `KeyError` at [longtrip_fit.py:300,326](file:///C:/Users/anita/projects/maps/.tw-trees/t5960p/trainworld/pipeline/longtrip_fit.py#L300-L326) unless `out` initialization and per-resident normalization iterate over `BANDS`.
- **Open ask `a-2026-12-16-6` (Brazil 2008):** `a-2026-12-16-5` (trips abroad) works either way since abroad counts do not vote and the table prints abroad before/after. For `a-2026-12-16-6` ([asks.json:19-25](file:///C:/Users/anita/projects/maps/trainworld/notes/asks.json#L19-L25)), `world_level` and `trend_level` ([T-5960-level-plan.md:75-78](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5960-level-plan.md#L75-L78)) should report both with and without Brazil so Model 0 / trend conclusions hold regardless of her answer without a rerun.

6. Goals
`T-5960` carries no goal tag in [TASKS.md:1219](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1219).
goals: none further away

CHECK: PASS WITH FIXES

# T-8086 plan: domestic long trips get their last step

The design, the trap and the proof are in notes/T-7600-plan.md, "The last step". This file says how it lands, agreed with world data on 12-27.

1. **This task's landing: the key, at 1.** `longhaul.json` gets `"domestic_multiplier": 1`, read as the plan says: on the registry's `domestic` and on what first writes each row's `fh`.
   `FAR_W`, `far_w` and `far_rate`'s answer for trips abroad are never multiplied. With 1 nothing in the game changes. No rows are run, nothing is frozen or synced.
2. **The comparisons with real take it off domestic trips first** (`longtrip_fit.py --check`, `fit_board.py`, `survey_targets.py compare`), in the same landing. If they don't take off the one for trips
   abroad today, the report says so.
3. **World data sets the value** in its night run of 12-28, right after T-7559 is synced: 1.2, all rows, a comparison with the rows from just before (only `domestic` and `fh` change, by exactly 1.2),
   one freeze, one sync. It must have landed before 12-28 22:00.

**Test** (`test_market_zones.py`): with the multiplier doubled, `domestic` and every `fh` double, and `fx`, `tx`, `near_open` and `border_table` stay the same.

**The report answers:** does a changed value in longhaul.json make the sim or the WASM build again (`simbin.py` reads the file)? Does a Rust test pin the file
(`tests.rs` `pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed`), and does it pass with the new key at 1 and at 1.2?

No player text and no changelog item: it belongs to the long trips change, which has its line.

## Production files
- `trainworld/pipeline/fit_board.py#*`
- `trainworld/pipeline/longhaul.json#*`
- `trainworld/pipeline/longtrip_fit.py#*`
- `trainworld/pipeline/market_zones.py#*`
- `trainworld/pipeline/survey_targets.py#*`
- `trainworld/pipeline/test_market_zones.py#*`

VERDICT: simplest

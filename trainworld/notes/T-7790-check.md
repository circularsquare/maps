VERDICT: simplest

1. No simpler model exists: the old per-country `[kR, kT]` levels, `domestic_by_country`, `longtrip_fit.py`'s level fitter, and `zone_dg`/`zone_dt` are all deleted in C with no fallback defaults on `Rule` ([intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L86-L90)), reusing `pop` via `PairRates::of` ([intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L749-L764), [marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L492)) and one `fh` per place without a second distance curve.
   rule: a person's domestic long trips go by income, nearby ones by the share of people around them in their own country and faraway ones by the share of their country living far away, shared out toward closer, bigger and denser places; exceptions:
   - no faraway domestic trips between places under 250 km apart: keep (without it, `W`/`F`/`Q` enter every stored near total and break the single pair factor; loses ~0.03% of world faraway trips, though all of Uruguay/Croatia/UAE's)
   - far-off territories get nearly a full pot: keep (without it, needs per-country rules)
   - no resort boost for residents of US/JP/GB/KR/RU/TR: keep (as today; ends in step 3, T-6846)
   - Japan's 79 resort towns draw nearby trips by visitors: keep (as today, T-3280)
   - people behind a closed border still count as foreign neighbours: keep (stored sums count them; <=4.1% effect)
   - zone pairs under 0.01 trips/day not solved: keep (as today)
   - per-country / open-area / default domestic levels: drop (what this plan replaces)

2. edit time ok
   No loop, scan, or cache is added; `PairRates::of` is a single branch and the faraway domestic factor is computed once per place pair in `pair_trip_rule`, `TripPrep::factors`, and `marketRule.ts#pairFactors` ([intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L963-L984), [corridor_file.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/corridor_file.rs#L124-L158), [marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L478-L500)). Served zone pairs rise 2–4% in NY/Tokyo/Riyadh, bounded with a 15% stop rule in Done-when 5 before landing.

3. derived state: `fh` (one float per place in `market-rows.json`), written offline by `market_zones.py --rows` on every rows run; nothing refreshed in the game or after an edit (recomputing in WASM would require shipping the world H3 field).

4. visible: as asked
   Matches Anita's 12-24/12-25 calls; no UI label changes, only the agreed domestic long-trip rule, wiki, and changelog text.

5. limits: ok
   No fixed speed or memory number (Done-when 5 compares before/after solve work on the same three sets). One test limit is removed (`CurveInvariant` in [test_longtrip_fit.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_longtrip_fit.py#L180-L206)), with what it held up named (smoothness of the 300–700 km handover, which Anita doesn't mind and which is unchanged). No track rules changed.

6. gaps: three fixes needed before Run 1 launch (all named master symbols/files exist; every reader of `domestic_by_country`, `domestic_of`, `domesticOf`, `zone_dg`/`zone_dt`, `FAR_W`/`FAR_FALL`/`far_rate`, and `longtrip_fit.py` deletions was checked across `sim/`, `app/`, `pipeline/`, `checks/`, and `tools/`, with none missed; all 10 commands in "Checks for a builder" are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L56-L69) and fit the "Trip figures, sim" budget; `t1148` master result `4 PASS` is stated):
   - **`pipeline_longhaul_and_borders_json_zero_drift_and_fi_ru_closed` ([tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L912-L970)) cannot pass in Run 1 while `pipeline/longhaul.json` is in Run 2:** Run 1 makes `Rule.domestic: f64` and `Rule.domestic_fall: f64` required with no defaults ([T-7600-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7600-plan.md#L172)), and [longhaul.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/longhaul.json#L32-L44) on master still has `"domestic": {"default": [0.856, 1.917], ...}` and no `"domestic_fall"`. Move `pipeline/longhaul.json` into Run 1 (safe: `LonghaulDefaults` in [intercity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity.rs#L103-L111) only reads `open_area`/`open_area_border`/`border_floors`), or defer updating `tests.rs:912` to Run 2 and list it with the real-world tests that wait for step 3.
   - **Faraway domestic tests in `tests.rs` need rows with `fh`, not `rows = None`:** [long_trip_pull_by_destination_excess](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L2911-L2914) and [domestic_levels_move_only_own_residents_domestic_trips](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/tests.rs#L2946-L2982) currently compose `world_packs()` (only 4 places, no far domestic place) with `rows = None`, where `Place.fh` is `0.0` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L424-L455)). Note in "Tests that change" that both need a far domestic 5th place and rows with `fh` injected, same as `t7789.rs` ([T-7600-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7600-plan.md#L166)).
   - **Minor plan details:** (a) name the docs heading `docs/regional.md "Sites, pairs and what is solved"` ([regional.md](file:///C:/Users/anita/projects/maps/trainworld/docs/regional.md#L17)) for the new `test_market_zones.py` comment; (b) note `marketRule.ts#pairFactors` ([marketRule.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/marketRule.ts#L478)) needs `d`/`km` passed in for domestic `bt`; (c) `real_world(...)` has 13 call sites (12 in `tests.rs` + [t4720.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/t4720.rs#L16)), not 11.

## Goals

T-7790 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L295).
goals: none further away

CHECK: PASS WITH FIXES

Fixes taken into the plan

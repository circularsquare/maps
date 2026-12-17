### Simplicity check

The model and implementation in [border_fit.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py) are the simplest that fit the spec: `rules()` applies the five priority rules in one flat pass over country-by-country arrays, and Rule A (`lift_room`, `closed_share`, `at_level`, `fit_lambda`) is four short pure functions with no repair stages or extra state.

---

### Findings

1. **Small countries with places in the game (`HK`, `LU`, `BH`, `MO`, `LC`, etc.) get factor `0.0` from every distant origin** ([border_fit.py:158-210](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py#L158-L210), [border_fit.py:263-269](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py#L263-L269), [world_field.py:63-94](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_field.py#L63-L94), [market_zones.py:300-329](file:///C:/Users/anita/projects/maps/trainworld/pipeline/market_zones.py#L300-L329)).
   - `Inputs.__init__` builds `Ug` and `Ut` from `F.normalisers(..., by_country=True)`, which uses `wf.r3` beyond 1,000 km and `wf.r4` from 300–1,000 km. Because `world_field.py` assigns each `r4`/`r3` hexagon to its single `_dominant` country, small countries/territories that own no `r3` (or `r4`) cell have `U[A, B] == 0` for every origin `A` beyond 1,000 km.
   - `rules()` (`live = off & (U > 0)`, line 158; `f = np.where(live, f, 0.0)`, line 199) and `lift_room()` (`ok = (U > 0) & ...`, line 209) then force both `fitted` and `factors` to `0.0` — dropping real GTMD/air targets, skipping the `default` fallback, and giving zero Rule A lift.
   - Verified in [border_factors.json](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_factors.json#L3-L253): `"AE>HK": 0.0`, `"AE>LU": 0.0`, `"AE>LC": 0.0`, `"AE>MO": 0.0`, `"AE>MC": 0.0`, `"AE>AD": 0.0`, `"AE>LI": 0.0`, `"AE>AI": 0.0`, `"AE>BL": 0.0`, `"AE>MS": 0.0`, and `"DO>BH": 0.0`.
   - In L3, place-to-place trips in `intercity.rs` are computed directly between places (not via `r3` cells), so these `0.0` factors will zero out all long trips from most of the world to Hong Kong, Luxembourg, Bahrain, Macao, Saint Lucia, and other small game countries.
   - **Fix:** For destinations with `U[A, B] == 0` (countries absent from `r3`/`r4`), compute their unit legs from their `wf.r5` cells so GTMD/air targets and `k_eff` fit them properly; for any country truly absent from the field, fall back to `default` + Rule A lift (at `kT`) instead of `0.0`.

2. **`read_air` drops one-sided GTMD pairs when computing `gt_far` / hub connecting shares `tau`** ([border_fit.py:346](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py#L346)).
   - Line 346 computes `gt_far = (np.nan_to_num(real + real.T) * far).sum(1)` instead of `np.nan_to_num(real) + np.nan_to_num(real.T)` (which line 349 does for `tot`).
   - Whenever only one direction of `real` is finite and the other is `NaN`, `real + real.T` is `NaN` and `np.nan_to_num` zeroes out *both* directions in `gt_far`, inflating `tau` and suppressing the air floor.
   - **Fix:** Compute `tot = np.nan_to_num(real) + np.nan_to_num(real.T)` first and use `gt_far = (tot * far).sum(1)`.

3. **Closed borders leak their unscaled *open* target into `border_factors.json["targets"]` and the twtrips tooltip, and silently override rule 1 (`hand`)** ([border_fit.py:194-200](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py#L194-L200), [border_fit.py:410](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py#L410), [border_fit.py:477-478](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_fit.py#L477-L478), [gtmdview_plan.py:838-858](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/tools/gtmdview_plan.py#L838-L858)).
   - `rules()` sets `src[closed] = SRC["closed"]` without clearing or scaling `T[closed]`. `table()` then exports the open target (10x larger than `fitted * U`) into `targets`, and `gtmdview_plan.py` forwards it to `plan-countries.json` (since `"closed"` is not in `["gtmd", "gtmd-crossings"]`), so the twtrips tooltip displays `fitted to closed border (<open target>)`.
   - Also, because `src[closed] = SRC["closed"]` runs *after* `hand` and `closed_share` scales all `closed` pairs by `0.1`, any future `border_targets.json["guesses"]` entry on a closed border would be silently multiplied by `0.1` and relabeled `"closed"` (contradicting rule 1 being highest priority).
   - **Fix:** Clear `T[closed] = np.nan` (or scale by `CLOSED` if intended to be shown), and decide/enforce whether `hand` overrides `closed` (mask `closed & ~by_hand` in `rules` and `closed_share` if rule 1 wins, as the docstring states).

4. **Test coverage gaps in [test_border_fit.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/test_border_fit.py)** ([test_border_fit.py:688-697](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/test_border_fit.py#L688-L697)).
   - Add tests for a destination with `U == 0` (to guard Finding 1) and for a pair that is both `hand` and `closed` plus `T[closed]` (to guard Finding 3).

---

### Checked and clean

- **Directed pairs & data joins:** `gtmd2_vflow_int`, `trips_s2.T - v.T` crossings fill, `GTMD_FOLD`, FR24 `share` direction split, Eurostat JSON-stat row-major stride and `EUROSTAT_CODES` (`EL->GR`, `UK->GB`), `home` ratio (`popA`, `pp`, `2/365`, and 15+ pop cancel cleanly in `overnight * home`), `land_targets` and `land_share`, `FIXED_LINKS` in [border_table.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/pipeline/border_table.py#L76-L88), `pair_legs`/`survey_floors`, and the `lambda` dial interpolation in [gtmdview_plan.py](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/tools/gtmdview_plan.py) and [index.html](file:///C:/Users/anita/projects/maps/.tw-trees/t6845/trainworld/tools/gtmdview/index.html) all check out.
- **Rule A:** `k_eff = (kR * Ug + kT * Ut) / U`, `room = max(0, k_eff - f)`, `closed_share` scaling both `f` and `room` by `0.1`, and bisection for `lambda` match [T-6730-level.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6730-level.md) D and her 12-17 closed-border rule.

VERDICT: fix: small destinations (`HK`, `LU`, `BH`, `MO`, `LC`, etc.) get `0.0` factors from distant origins because `r3`/`r4` coarsening gives `U == 0` (`border_fit.py:158-210,263-269`); `read_air` drops one-sided GTMD pairs in `gt_far` via `np.nan_to_num(real + real.T)` (`border_fit.py:346`); closed borders leak unscaled open targets into `border_factors.json["targets"]`/twtrips and silently override rule 1 `hand` (`border_fit.py:194-200,410,477-478`); add tests for `U == 0` and `hand`+`closed` in `test_border_fit.py`.

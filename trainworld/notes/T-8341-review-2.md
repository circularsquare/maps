All four findings from [T-8341-review.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8341-review.md) are fixed in `.tw-trees/t8341` and present in [t8341.diff](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8341.diff). Code-read only (no tests or typecheck run).

### Simplicity check
Still the simplest model that works: `LONGER_WEEK = 8.17` is stored once in [purpose.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/sim/src/demand/purpose.rs#L254) (and generated into `purposeTable.ts`), and `weekday_rate` is derived from it at the calendar boundary.

### The four findings
1. **`purposeTable.ts` regenerated — done.**
   - [purposeTable.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/app/src/game/purposeTable.ts#L10) now exports `LONGER_WEEK = 8.17`, matching the import in [marketRule.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/app/src/game/marketRule.ts#L19) and its use at line [170](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/app/src/game/marketRule.ts#L170).
   - [purposeTable.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/app/src/game/purposeTable.ts#L26) now has `dayRate: [1.4, 1.3]`, matching `render_ts()` in [purpose.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/sim/src/demand/purpose.rs#L355-L378) byte-for-byte.
2. **Python tilt expectation — done.**
   - [test_longtrip_fit.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/pipeline/test_longtrip_fit.py#L84) now expects `0.17532` (matches `1.35 / 7.7 = 0.1753247...` from [longtrip_fit.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/pipeline/longtrip_fit.py#L49-L51) to 5 places).
3. **Wiki weekday wording — done.**
   - [wiki/between-cities.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/wiki/between-cities.md#L5) and the rebuilt [wiki/read/between-cities.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/wiki/read/between-cities.md#L5) both drop `"each weekday"` from the `0.107` ground-trip rate.
   - [wiki/weekends-and-holidays.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/wiki/weekends-and-holidays.md#L14) / [wiki/read/weekends-and-holidays.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/wiki/read/weekends-and-holidays.md#L14) show `140%` / `130%` and `"almost twice as many"` at line [24](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/wiki/read/weekends-and-holidays.md#L24).
4. **Old rush rule and NHTS attribution — done.**
   - [SPEC.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/SPEC.md#L143-L144) attributes longer trips' `1.40` / `1.30` rates to Anita (2026-12-29), and line [153](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/SPEC.md#L153) states `1.885 times a weekday's longer trips`.
   - [days.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/app/src/game/days.ts#L14) updates the comment to `1.885 times a weekday's`.

### Does the average day stay the same to the last digit the code uses?
- **Daily base total: yes, algebraically exact (`8.17 / 7 = 1.167142857...`), up to 1–2 ULPs of floating-point rounding:**
  - **Rust (`f32`):** [purpose.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/sim/src/demand/purpose.rs#L254) stores `LONGER_WEEK = 8.17` (`5 + 1.69 + 1.48` exact in decimal). [days.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/sim/src/demand/days.rs#L70) computes `wd * (WEEK[0] + WEEK[1] * r[0] + WEEK[2] * r[1])` where `wd = 8.17 / 7.7`. Because of the extra divide-and-multiply in `f32`, the result can differ from the old `WEEK[0] + WEEK[1] * 1.69 + WEEK[2] * 1.48` by ~1 ULP (`~1e-7`), well inside the `1e-6` check at [days.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/sim/src/demand/days.rs#L269).
  - **TypeScript (`f64`):** Summing `longerShare(AVERAGE_DAY, q)` in [marketRule.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/app/src/game/marketRule.ts#L170-L178) over `q = 0..4` equals `(8.17 / 7.7) * 7.7 / 7 = 8.17 / 7` (exact to `f64` rounding, `~2e-16`).
  - **Python (`f64`):** [longtrip_fit.py](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/pipeline/longtrip_fit.py#L49) computes `8.17 / 7` directly (`1.167142857142857`).
- **Expected (planned) differences on `AVERAGE`:** individual period shares shift slightly toward weekday timing while summing to the same daily total, and touristy pairs drop up to ~2.6% because `tour_tilt(AVERAGE, LONGER)` falls from `0.19400` to `0.17532`.

### Anything new broken?
Nothing found. The `t1148-market-rule.mjs` index `lf[DAYS * PURPOSES * 5 + LONGER]` ([t1148-market-rule.mjs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/checks/t1148-market-rule.mjs#L130)) matches `day_rate(WEEKDAY, LONGER)` in [days.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t8341/trainworld/sim/src/demand/days.rs#L133-L146), and no stale `1.69` / `1.48` / `"twice a weekday"` references remain in active code, docs, or wiki.

VERDICT: PASS

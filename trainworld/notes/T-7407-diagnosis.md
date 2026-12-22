### Candidate 1 (primary): `dayResult` divides un-adjusted `fareX` by a near-zero `r.seg[j]` residual after a T-1735 local market window `delta`

- **Code path:**
  1. [exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L117-L142) (`IntercityApi::window_loads`) runs a single un-MSA'd, un-capped pass (`pass_searched_in`) on the old graph to compute `less`.
  2. [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L477-L486) (`send`) and [demandWorkerAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerAside.ts#L258) compute `delta = newWindow - less` for `seg`/`board`/`alight` only, and pass it to `figures()`.
  3. [demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L265-L309) (`figures`): line 265 sums `fareX` from the frozen market's pre-edit solve (untouched by `delta`); line 272 updates `seg[k] = Math.max(0, seg[k] + termOf(d[k]))`; lines 298–308 update `parts.seg` with independent `Math.max(0, ...)` per purpose; `parts.lean` (rush lean T-1373 and weekend tourist tilt T-5958) is also untouched by `delta`.
  4. When a new/edited line diverts intercity riders off segment `j`, `seg[j] + d[j]` does not cancel to exact `0` (MSA/cap difference between `st.avg.seg` and `window_loads`, or `LOAD_SCALE = 2^20` quantization), leaving a tiny positive residual `r.seg[j] = ε` (e.g. `1e-6`–`1e-3`). Meanwhile `r.fareX[j]` still holds the full pre-edit market `fareX`, and on non-weekdays `seg[j]` is still large from `parts.lean` (`tilt * l[3*nr + j]` / `sign * l[j]`) or independent per-purpose `Math.max(0, ...)` clamping.
  5. [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L564-L593) (`dayResult`, called for every non-weekday `day !== 0` at [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L784)):
     `fareX[j] = r.seg[j] > 0 ? (v * seg[j]) / r.seg[j] : 0`
     This multiplies `r.fareX[j]` by `seg[j] / ε` (`10^4`–`10^8`). (`baseX` at line 593 gets the same blow-up, but [moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L258) caps `baseTrips` at one base per boarding; `fareX` at [moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L160) is uncapped and multiplied by `economy = 100`.)
  6. [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L384-L386) (`settle`) adds `fare * df` straight into `cash` and `d.fares`.
- **Numbers & fit:**
  - Suppose `r.fareX[j] = ±$4,000` (e.g. 500–1,000 intercity riders with `±$4–$8` curve/zone/transfer extra), `seg[j] = 10` (from old `lean` or clamped `parts.seg`), and `r.seg[j] = 5e-4`: `fareX[j] * 100 = ±$8B/period` (`±$40B/day`). With `r.seg[j] = 1e-5` it easily exceeds `±$100B/day`.
  - **Fits Report 2 (0.5 beta, yuan, `-300B yuan = -$42.86B`):** Building a new line triggers a T-2188 local edit solve (`endLocal` marks it **final**, matching "final 408 s before"). A tapering fare curve or fare zones give `r.fareX[j] < 0`; on a weekend/holiday `dayResult` scales it by `seg[j] / ε`, sending fare income straight to `-$42.86B` (`-300B yuan`).
  - **Fits Report 1 (v0.4.7.4, yen, `+2.65T yen = +$17.68B` over Sep 10–24):** T-1735 (`delta`), T-2188 (`endLocal`), and `dayResult` line 592 were all in v0.4.7.4. Japan's default fare curve (`$1.30` @ 0 km, `$3.40` @ 20 km = `$0.105/km`, `$12.00` @ 100 km = `$0.1075/km`, [SPEC.md](file:///C:/Users/anita/projects/maps/trainworld/SPEC.md#L285)) steepens past 20 km, so `fareX > 0` (transfer fares also add positive `fareX`, [fares.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/fares.rs#L155-L162)). Two weekends + Japanese September holidays lie between Thu Sep 10 and Thu Sep 24; at 100x speed a weekend settles in 29 real seconds (before T-2188's 120 s idle whole-solve refresh). On Thu Sep 24 (`day === 0`), `dayResult` is skipped, so the line list shows normal weekday figures and hides where the money came from.
  - **Fits Report 3 (v0.4.7.4, rupiah, `-$15B`):** Can explain it if `fareX < 0` on a weekend/holiday, though ordinary uncapped losses can also reach `-$15B` (see Candidate 2).
- **Still in master:** Yes (and amplified on master by T-5958's weekend tourist tilt `tilt * l[t + j]`, which adds un-delta'd `lean` riders on every Saturday/Sunday/holiday/away day).
- **Smallest experiment:** A 15-line Node unit test calling `dayViews` ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L784)) with a synthetic `DayResult` having `r.seg = [1e-5]`, `r.fareX = [-5000]`, `r.parts.seg` summing to `10` (or `r.parts.lean` non-zero on `day = 1`), asserting weekday (`day = 0`) `fareX` is `-5000` while weekend (`day = 1`) `fareX` explodes to `-5e9` (`-$500B` after `economy = 100`).

### Candidate 2 (explains Report 3 alone): No debt floor in `settle()`

- **Code path:** [clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L382-L384) (`settle`): `cash += fare * df - (cost + up) * dc - owed;` drains running costs, upkeep, and loan payments ([loan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loan.ts#L7-L35): `$10B` max loan = `$222M/day` for 60 days = `$13.3B`) with no lower bound on `cash` (and up to 366 game days caught up at once, line 346).
- **Numbers & fit:** **Fits Report 3** (`-1.5x` max loan = `-$15B` = `-240T rupiah`, reachable from a `$10B` loan + ordinary operating losses over weeks at 100x or background tab). **Cannot explain** Report 1 (wrong sign, +$17.68B) or Report 2 (fare income itself went to `-300B yuan`).
- **Still in master:** Yes (by design, if bankruptcy isn't modelled).
- **Smallest experiment:** Run `settle()` with a `$10B` loan and `$50M/day` net loss for 60 game days; `cash` drops past `-$15B`.

### Candidate 3 (secondary / transient): `localStep` ratio `lv.now / lv.was`

- **Code path:** [demandSteps.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSteps.ts#L77-L79) (`localStep`): `f = edited && lv && lv.was > 0 ? lv.now / lv.was : 1; fareX.push((was.fareX?.[q] ?? 0) * f);`.
- **Numbers & fit:** If a line had tiny riders (`lv.was ≈ 1e-4`) in one solved period of a demand level and large `was.fareX[q]` in an unsolved period of the same level, `f` could briefly spike. **Cannot explain** Report 2 (solve was final 408 s before; `localStep` is overwritten on final), and unlikely for Report 1 (clock is capped at 4x while solving, [clock.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/clock.ts#L24), and [clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L238) holds pending edited lines at pre-edit income).
- **Still in master:** Yes.
- **Smallest experiment:** Call `localStep` with `lv.was = 1e-4`, `lv.now = 1e4`, and `was.fareX[unsolvedQ] = -100`; output `fareX` is `-1e10`.

### Ruled out

- **Track construction / refunds / undo-redo:** `construction_charge` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L14-L16)) is `>= 0`; `step_paid` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L189)) sets `r.charge = 0.0`. No refunds exist.
- **Loans, currency display, cloud sync, `unsettleAfter`, T-5494, kernel `board_extra_in`:** Loans are capped at `$10B` one at a time ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L258-L262)); `currency.ts` is display-only; `cloud.ts` replaces whole saves rather than merging cash; `unsettleAfter` only runs on load when ledger > clock; `T-5494` wasn't in v0.4.7.4; `set_fares` rejects NaN/Inf/negative `hop_km` ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L314-L316)).

### Cheap guard (no silent cap)

In `incomeLine` / `ownMoney` ([moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L155-L166)), compare each line's `|fareX[p]|` against its base+distance fare `faresFor(...)` (or `riders * FARE_MAX`): log a warning/diagnostic with `{ lineId, kind, period, fareX, baseDistFare, riders }` whenever `Math.abs(fareX[p]) > Math.max(1e6, 100 * Math.max(1, faresFor(...)))` (and in `dayResult` at [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L592), log when `r.seg[j] > 0 && seg[j] / r.seg[j] > 20`).

### Simplicity note

`dayResult` only divides `r.fareX[j]` by `r.seg[j]` because `delta` patches `seg` and `parts.seg` in place while leaving `fareX`, `baseX`, and `lean` from the pre-edit market solve — storing/updating `fareX` (and `lean`) consistently with `delta`, or computing `dayResult`'s scale factor from `r.seg` before `delta` (or per-purpose), avoids the derived-ratio blow-up altogether.

CAUSE: found — `dayResult` ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L592)) scales un-updated pre-edit `fareX` by `seg[j] / r.seg[j]` on non-weekdays after a T-1735 local market `delta` leaves a tiny positive float residual in `r.seg[j]`, producing multi-billion positive or negative fare income spikes that disappear on weekdays.

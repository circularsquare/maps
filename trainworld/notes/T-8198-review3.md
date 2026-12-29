# T-8198: Neon's last look, at 8f977cac5 (12-29)

All three are rare, so only in their simplest form, without a new case: (1) turning a stop to one way drops the marks of the direction it no longer serves, so nothing hidden comes back; (2) one measure for "the same point" in facing and in the dedup check; (3) `was` comes from the joined stop's own serves. If one of them needs more than a few lines, leave it and say so.

The model matches `T-8198-review2.md`: `Poly::runs_driving` is the single helper for road direction (no copies left), `busStopPick.ts` / `busStops.ts` keeps shift-clicks on the clicked road for 25–60 m gaps, undo restores marks with `Op::Line`, and `HandRoute::joined` joins opposite stops in `hand_stops` across redraw, new station, and save load. Three edge bugs remain:

1. **Cleared boarding/disembarking mark reappears on a later turn.**
   - [wasm/bus.rs], [bus.rs], [wasm/lines.rs].
   - Turning a both-ways stop (`was = 3`) to one way (`now = 1` or `2`) leaves the unserved run's bits stored in `r.only` / `d.only`. `edit_stop_only` reads the unmasked `cur` from `resolve_only`, so clearing the served run leaves the hidden unserved run's bits behind. Turning the stop again hits `moved == 0` in `moved_only` and falls back to `kinds`, resurrecting the hidden bits.
   - **Player sees:** on an out-and-back line, turn a boarding-only stop to both ways (or mark a both-ways stop on both runs), turn it to one way, turn off boarding-only (no mark shown), then shift-click to turn it the other way or both ways — the cleared mark comes back.

2. **`joined` can leave two both-ways stops at one point.**
   - [bus.rs] (and `as_stop` at [wasm/bus.rs]).
   - `facing` measures ground metres (`self.apart <= SAME_POINT_M`) and ignores `at.2`, whereas the dedup check measures road metres (`(p.at.0 - o.at.0).abs() <= SAME_POINT_M`) and requires `o.at.2 == p.at.2`.
   - **Player sees:** on a straight non-road stretch (`ROAD_FACTOR = 1.2`), two opposite stops 0.85–1.0 m apart on the ground (1.02–1.2 m in road metres) both become both-ways stops and both remain; similarly an `Exact` street stop and an opposite station stop within 1 m of each other both become both-ways stops on top of each other.

3. **Turning a joined stop computes `was` from only one of its two `HandStop`s.**
   - [wasm/bus.rs].
   - `stop` is only the first matching `HandStop` (which still has `way: Some(out)`), so `own = on.places(&stop)` gives `was = 1` instead of `plan.stops[k].serves.runs` (`3`).
   - **Player sees:** on an out-and-back line, if a joined stop has different marks per direction (e.g. alight-only outbound, boarding-only return) and the outbound turn is blocked so shift-click skips straight to return-only, the return mark is overwritten with the outbound mark instead of keeping its own.

VERDICT: FIX 1 2 3

## After the mends, 7f6adb53e (12-29)

Neon: points 1 and 3 met. Left on purpose, no player case: two opposite one-way stops within 1 m that belong to different stations, or that sit across a sharp corner, both turn to both ways and both stay. One predicate for facing, joined and as_stop would mend it (review/t8198-neon4.md) if the file is opened again.

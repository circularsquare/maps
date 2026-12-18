### Simplicity check
This is the simplest model that works: `pin 2` (with `on 0`) is computed on read in `station_platforms` directly from the two existing owners (`d.runs` settled by `settle_auto` and `TrackApi::terminal_alt_ends`), with no new column, no derived state, and no duplicated alternate-track logic in TypeScript.

### Checks against the four focus areas
1. **Accuracy of faded marks (false positives / missing platforms):**
   - **Pinned end:** `open_end` sets `e.lit = false` when every arrival at `(s, side)` is pinned ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L144)), so `via_any` is false and no `pin 2` row is emitted (covered by `t6901_any_marks_the_platforms_it_uses`, [plats_tests.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/plats_tests.rs#L247-L249)).
   - **Line ending on A at both ends:** `via_any` filters alternates by `alt.station == s && e.arrivals[alt.run as usize].is_some()` and copies by `e.copies()` with `stop.side == side && stop.place == Some(p)` ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L1419-L1425)), so run 0's end and run 1's end stay isolated.
   - **Loops:** closed non-balloon loops fail `d.balloon() || !exact_closed(run)` in `open_end` ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L129)), so `end` is `None` and no `pin 2` appears; balloon stem ends are turning ends and work identically to open ends.
   - **Mid-route visit + A end at the same station:** the `pin < 0.0` guard ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L1419)) ensures a genuinely lit mid-route row keeps `on 1`, its own `pin`, and its own stop number instead of being downgraded to `pin 2`.
   - **Optimistic edit guess:** `via` in `StopMarkers.place` requires the same station/side's `ANY_PLACE` row to still be `platOn` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/map/stopMarkers.ts#L870)), so clicking either A or a faded platform clears the faded styling immediately.

2. **Readers of `line_platforms`' `pin` and `on` columns:**
   - `stopMarkers.ts`: `on` remains `false` for `pin 2` rows ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/map/stopMarkers.ts#L167)). Click reachability ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/map/stopMarkers.ts#L1301)), `guessPlat` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/map/stopMarkers.ts#L627-L630)), `auto` dashed ring ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/map/stopMarkers.ts#L880)), and hover `words` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/map/stopMarkers.ts#L1127-L1138)) all read `platOn` (`isOn`), not `picked`/`via`. CSS `.plat-btn.via` / `.plat-btn.via.hot` ([style-main.css](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/ui/style-main.css#L806-L807)) fade `.plat-btn.on` cleanly without being overridden later in the sheet.
   - `exactRows.ts` and `ExactStops.tsx`: do not read `line_platforms` (they read `line_visits` / `line_platform_visits`).
   - `clockQueries.ts` ([clockQueries.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/app/src/workers/clockQueries.ts#L24)) only forwards `line_platforms`; `t5419-tallinn-invariants.mjs` ([t5419-tallinn-invariants.mjs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/checks/t5419-tallinn-invariants.mjs#L89-L91)) only reads `d[i + 3] === 1`, which stays `false`.

3. **Edit-time cost (`terminal_alt_ends` placement):**
   - `self.terminal_alt_ends(line)` is called once in `TrackApi::line_platforms` before the `for s in 0..net.node_count()` loop ([platforms.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L311-L314)). `line_platforms_against` ([L328](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L328)), `line_platform_visits` ([L348](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L348)), and hover's `reach_buttons` ([L940](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/sim/src/track/wasm/platforms.rs#L940)) all pass `&[]`. No per-station or per-node call.

4. **`docs/track-rules.md` edit:**
   - Only appends `t6901_any_marks_the_platforms_it_uses` to R93's check list ([track-rules.md](file:///C:/Users/anita/projects/maps/.tw-trees/t6901/trainworld/docs/track-rules.md#L153)); no rule wording is changed.

No findings.

VERDICT: PASS

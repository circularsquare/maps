**Simplicity check:** The cutoff itself (`stop_at` in `run_pass1`) is simple and stores nothing. However, the `|| !waypoint_built` exception ([vias.rs:363](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L363), [vias.rs:408](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L408)) is both unnecessary and the cause of finding 1 below; removing it makes the condition simpler (`!trip.cost.past`) and fixes the bug.

---

### Answers to (1)–(5)

**(1) Mended in every case where estimates are missing or 0?**
- **Exact loops both ways round:** Yes. When `no_partway` is true ([cycle.rs:175-186](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/cycle.rs#L175-L186)), every place on both runs gets `floors[i] = 0.0` ([vias.rs:357](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L357)). `floors[i] > 0.0` at [vias.rs:408](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L408) is false for every place, so `stop_at` stays `order.len()` and every place is searched.
- **Unrouted lines & unreachable hops:** Yes. Where `CycleInput::filled` or `cycle_floor` returns `None`, `floors[i]` is `0.0`. Stable sorting ([vias.rs:377](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L377)) places all `0.0`s before all positive estimates, and `floors[i] > 0.0` prevents them from starting `stop_at` or consuming any of `MORE_PLACES`. Where no trip is found on existing track, `stop_at` is never set; `propose_cycle` ([vias.rs:479-498](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L479-L498)) has no cutoff.
- **A new line:** Yes for missing/0 estimates (`floors[i] > 0.0` handles it; `from.running == false` gives `View::Planned`, `no_partway == false`, normal positive estimates when routable). See **(2)** for the `past` bug when clicking unbuilt track on a new or running line.

**(2) Can the count start on a trip that isn't comparable with the ones after it?**
- **Yes — Finding 1 (FIX):** At [vias.rs:408](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L408):
  ```rust
  if bounded && !check && floors[i] > 0.0 && (!trip.cost.past || !waypoint_built) {
  ```
  - The `|| !waypoint_built` branch assumes an unbuilt waypoint piece forces `trip.cost.past == true` for every place. It does not:
    - If the waypoint piece is not in `from.own`, `picks_built` returns `false` ([paths.rs:365-368](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/paths.rs#L365-L368)), so `from.see` returns `View::Planned` (`built_only: false, planned_stations: true`, [net.rs:46](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net.rs#L46)). In `View::Planned`, unbuilt track never sets `past` ([cycle.rs:1833](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/cycle.rs#L1833)).
    - If the waypoint piece is in `from.own`, `waits_on` exempts `own` ([cycle.rs:1806](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/cycle.rs#L1806)), so it still does not set `past`.
  - Meanwhile, in `View::Planned`, `cycle_past` **does** set `past == true` for `paths_past` — a shunt turnback (`PastStep::Shunt`) or a turnback stub past a station/crossover (`PastStep::Stub`) ([cycle.rs:1791-1801](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/cycle.rs#L1791-L1801), [cycle.rs:1830](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/cycle.rs#L1830)).
  - In `RouteCost::better_than` ([cycle.rs:536-538](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/net/cycle.rs#L536-L538)), any `!past` trip beats any `past` trip at any cost; they are not comparable by seconds (`past` has `search_limit() == f64::INFINITY`).
  - Because `|| !waypoint_built` is true on any unbuilt track, a `past == true` trip (shunt or past-stub) starts the 15-place count and can stop the search before a clean `past == false` place later in `order` (including on the `on_track(f64::INFINITY)` retry at [vias.rs:471-472](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L471-L472)).
  - **Fix:** Remove `waypoint_built` ([vias.rs:363](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L363)) and check `!trip.cost.past` alone at [vias.rs:408](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L408) (and drop the "unless the waypoint's own piece is unbuilt" clause in [track-and-service.md:2010-2011](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/docs/track-and-service.md#L2010-L2011)).
- Other comparability checks (`trip.keeps_back`, `floors[i] > 0.0`, `via_trip_ok`, `cy.cost_s < last`, and the round boundary at [vias.rs:415](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L415)) are sound.

**(3) Hover, click and retry give the same place?**
- Yes. `via_path` ([click_path.rs:41-43](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/click_path.rs#L41-L43)) runs `add_line_via` inside `dry_click`, calling the same `put_via_in` -> `via_slot` -> `price_vias` and the same `try_places` retry loop with `left_out` ([vias.rs:65-89](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias.rs#L65-L89)). `order` and `stop_at` are deterministic across hover pauses and replays.

**(4) Anna's rule: does the cutoff ever move the waypoint to another place than a full search would, beyond the known 1% approximation?**
- The waypoint's track spot (`TrackSpot`) is always the exact clicked track/chainage.
- For which hop `(run, hop, slot)` it lands in: **yes, in Finding 1 above**, clicking unbuilt track can pick a `past == true` hop (shunting / turning past a station or crossover) when a full search picks a clean `past == false` hop more than 15 places later. Beyond that (and the already-noted theoretical bound in round 2/3 from `T-8217-review.md`), no other case found.

**(5) Do the tests fail without the mend?**
- Yes. `t8217_exact_loop_checks_late_waypoints_on_both_laps` ([vias_tests.rs:36-69](file:///C:/Users/anita/projects/maps/.tw-trees/t8217/trainworld/sim/src/track/wasm/vias_tests.rs#L36-L69)) builds a 21-stop (42-place) Exact loop with `no_partway == true` (asserted at line 53) and crossovers on hops 1, 3, 17, 19, and explicitly runs `Bound::On` against `Bound::Off` (so `check` is `false` and the cutoff is active). Without `floors[i] > 0.0`, the return-lap click (`run = 1`, true place at position 39) hits a reversal trip at position 3 in the outward lap, sets `stop_at = 19`, misses position 39, and fails `assert_eq!(bounded, full)` at line 67.

---

### Finding 1 — Player's path
1. A player has a long line (17+ stops) and clicks to place a waypoint on unbuilt (blueprint) track (e.g., a new siding or branch not yet constructed).
2. The first hop in estimate order that finds a route reaches/leaves the waypoint only by shunting or turning back past a station or crossover (`past == true`).
3. More than 15 places later in estimate order, another hop reaches the waypoint cleanly without shunting or turning past a station/crossover (`past == false`).
4. Because `!waypoint_built` is true, `vias.rs:408` starts the 15-place cutoff on the `past == true` trip and stops before reaching the clean hop, putting the waypoint on the shunting/past-stub hop instead of the clean one a full search picks.

VERDICT: FIX 1

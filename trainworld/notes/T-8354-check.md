VERDICT: simplest

1. Simpler model: Collapsing the four add entry points (`set_bus_stop(true)`, `set_bus_stop_exact`, `set_bus_stop_at`, `shift_bus_stop`) and `bus_stop_edit` in [wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L256-L304) into `put_bus_stop` + `remove_bus_stop`, and merging `bus_stop_try` + `bus_stop_shift_try` into one `bus_stop_try`, deletes all seven old items immediately with no fallback path beside them (keeping only a `#[cfg(test)]` `set_bus_stop` helper for the 79 test calls).
   - rule: Hovering or clicking a Manual bus line's route asks one simulation decision for both click and shift-click, and placing, turning or removing a stop each have one call; exceptions: none.

2. edit time ok
   - Hover (`busStopTry` in [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L119-L125)) runs `Poly::new`, `served_stations`, `HandRoute::new`, and `hand_stops` once instead of twice. No loops, whole-world scans, or extra work on track/station edits. (On a shift-click via `put_bus_stop`, `try_put_bus_stop` also computes the click branch once, negligible on a single user click.)

3. derived state: none
   - No cache, table, or copy is added. Hover (`bus_stop_try`) and click (`put_bus_stop`) both call the single `try_put_bus_stop` decision in [wasm/bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus.rs#L314-L379).

4. visible: as asked
   - Pure cleanup with no UI, string, behaviour, or changelog changes. Every verdict (`Goes`, `AlreadyStation`, `TooClose`, `BothWays`), removed-start early return, `StopNotStation` refusal, and 0/5/10-number `busStopTry` payload stays identical.

5. limits: ok
   - No fixed speed/memory stop rule, no penalty/rule/test limit removed, no refusal loosened (`StopNotStation` stays enforced via `hand_at`, tested at [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs#L2110)), and no track rule rows added or rewritten.

6. gaps: three small fixes needed
   - **Stale doc name:** Plan says "Docs: none", but [docs/track-and-service.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-and-service.md#L3521) still cites ``(`bus_stop_try` / `bus_stop_edit`, T-7748)`` where `bus_stop_edit` is being deleted; update it to `put_bus_stop`.
   - **Specify `Option` types on `bus_stop_try`:** Step 4 lists `bus_stop_try(id, x, y, exact, station, toward)` without types; make it `station: Option<u32>, toward: Option<f64>` (matching `put_bus_stop` and `wasm_bindgen` usage in [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias.rs#L25)), so existing two-way open-route tests at [loop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_tests.rs#L197-L209) can pass `None` (keeping length 3) while shift tests pass `Some(0.0)` and [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L123-L124) passes `q.station, q.toward ?? 0`.
   - **Test helper visibility:** The 79 `set_bus_stop` test calls span three modules — [bus_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/bus_tests.rs) (39), [loop_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/loop_tests.rs) (39), and [keeps_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/keeps_tests.rs#L184) (1) — so place the test-only `set_bus_stop` helper in `#[cfg(test)] impl TrackApi` (e.g. in `wasm/bus.rs` or `wasm/tests.rs`) rather than private to `bus_tests.rs`.
   - Verified clean: all production readers of the 6 deleted WASM exports are in [clockEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockEdits.ts#L399-L402) and [clockQueries.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L123-L124) (none in `checks/` or `tools/`); all 4 cited Rust tests and [busStops.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.test.ts) exist; no new tests added; all commands match [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L479-L506) and the testing budget; app comments naming `bus_stop_try` ([busStopPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStopPick.ts#L40), [busStopPick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStopPick.ts#L103), [busStops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.ts#L55), [busStops.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busStops.test.ts#L3)) remain accurate.

## Goals

- No goal id in the task's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L472)).
- goals: none further away

CHECK: PASS WITH FIXES

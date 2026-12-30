Read-only review of [t8272-mend4.diff](file:///C:/Users/anita/projects/maps/artifacts/trainworld/review/t8272-mend4.diff) (`887683b95..e350f0ca3`) against [T-8272-review-3.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8272-review-3.md). All line numbers below are at `e350f0ca3`.

### Simplicity check
The model is the simplest that works: one check (`TrackApi::low_over_water` in `wasm/bridges.rs:35-44`) on the finished line in `route_op_as`, with `bridge_failed` driving only the lift/short-ramp retries and `refused_for` unifying the retry gates. Both faults from review 3 are fixed.

### To fix

**1. `route_op_at`'s bare-end retry (`viable`) still skips `water_refused` (`trainworld/sim/src/track/wasm/route.rs:185-188`).**
- `route_op` (`route.rs:97`), `route_op_ramped` (`route.rs:900`), and `with_flyovers` (`flyover.rs:353`) were all updated to `self.refused_for(op)`, but `route_op_at`'s `viable` closure still checks `s.w.sketch(op.clone(), true).map(|inv| s.w.unsketch(inv)).is_ok()`.
- **Player's path:** Draw a route heading back toward a bare ground-level end of built track (`route_end_bare` is true, triggering T-3713's 5 m `bare_slide` retry).
  - If the direct attempt (`first`) crosses 101–125 m of water flat with no room for a bridge, `water_refused` is `Some(...)`, but `sketch(..., true)` passes (125 m validation slack). `viable` returns `true`, skipping `bare_slide` even when stepping 5 m back would clear the water or fit a ramp (master ran `bare_slide` because its `sketch` failed `GroundOverWater`).
  - Conversely, if `first` fails `sketch` (e.g. tight turn-back) and `bare_slide`'s `again` fails only `water_refused` (101–125 m flat), `viable` returns `true` and keeps `again` instead of falling back to `first`, changing the reported refusal.
- **Fix:** Replace `s.w.sketch(op.clone(), true).map(|inv| s.w.unsketch(inv)).is_ok()` with `s.refused_for(op).is_none()`.

### Coverage by way a drawing/edit is made

- **Bridge** (`wasm/route.rs:1060-1116`, `1167-1170` for quad): Covered. `bridge_failed` no longer refuses by itself; `low_over_water` runs on the final `line` (and `ex` on quad) after lift and floor-ramp retries.
- **Own ramp** (`wasm/bridges.rs:155-175`, `wasm/route.rs:1114`): Covered. A ramp from a raised end that stays `>= LEVEL_H / 2.0` over water passes `low_over_water` and is built (matching master); one that drops below `LEVEL_H / 2.0` over water `bridge::water` keeps is refused.
- **Dipping under track** (`wasm/route.rs:900`, `1114`): Covered for routes (`route_op_ramped` rejects `Ramp::Second` via `refused_for`, falling back to `Ramp::Flat` where a bridge/lift is tried).
  - *Minor note (flyovers):* When `flying = true` and `with_flyovers` builds a flyover leg that cannot go over a ground-level main and dips under (`wasm/flyover.rs:147-166`, `up == false`), `ramp_leg` omits `bridge::water` (line 153) and `plan_flyover` validates only with `sketch(..., true)` (`check_edge`, 125 m). Very narrow (short leg dipping under a ground main with 101–125 m of water on its ground approach), not blocking.
- **Tunnel ends** (`wasm/route.rs:97`, `1114`): Covered. Ground-to-tunnel (`0` to `-1`) routes with 101–125 m of water on the ground portion are caught by `low_over_water` and retried at shorter ramp lengths in `route_op`.
- **Pulled moves:**
  - *Drawing while `MovePlan` is active* (`wasm/draw.rs:293-314`, `778-789`): Covered; both `preview_route` and `add_route` run `preview_drawn` / `drawn_op` inside `try_with_planned_view`, checking `water_refused`.
  - *Pulling built track into `MovePlan`* (`wasm/move_plan.rs:249-340`, `set_edge_pis_plan`, `move_nodes_plan`): Does not call `low_over_water`; validates via `check_edge` (`net/validate.rs:320`, 125 m slack).
- **Stretching an end / reshaping** (`wasm/edits.rs:490, 537, 850, 921, 1007, 1022`): `move_node`, `move_nodes`, `set_edge_pis` and their previews are edits, not route drawings; they do not call `low_over_water` and validate only via `check_edge` (125 m slack). A player can drag a loose ground-level end across 101–125 m of water and have both preview and commit accept it—consistent with `check_edge`'s documented 2-sample slack for non-drawn edits, noted here in case you want edits tightened too.
- **A station drag** (`wasm/stations.rs:609-625`, `free_station`): Calls `self.route_op(ends, &[], tracks, false)` directly (line 619) and never checks `self.water_refused`. In normal level-0 play this is masked because both ends are `End::Free` (`lift = [true, true]`), so `bridge::over` (`bridge.rs:94-95, 108`) always lifts the station to level `+1` over water `bridge::water` keeps and `low_over_water` returns `None`. (Only non-ground fractional or mixed levels could ever leave `water_refused` set here.)
- **Merges and crossovers** (`wasm/route.rs:709`): `drawn_single` clears `self.water_refused = None`, preventing stale refusals from leaking from prior routes; they follow existing host track and are validated by `check_edge` (`water_through`).

### Other checks

- **Far from water / anything master builds:** Nothing refused far from water (`bridge::water` returns empty, `low_over_water` returns `None`, `water_refused` is `None`, `refused_for` delegates straight to `sketch`). Nothing found that master builds and `e350f0ca3` refuses: master refused any ground-level water (`> 0 m`), and `low_over_water` uses `geom::low_wet` over `bridge::water` just as master's `check_edge` did (with the 100 m floor).
- **Preview vs placement & cleanup on refusal:** They agree. Both call `route_op_placed` and check `self.water_refused.clone()` (`wasm/draw.rs:390`, `764`) with the same `Issue`, including inside `try_with_planned_view` (`wasm/draw.rs:298`, `783`). On refusal, `drawn_op` releases `&nn, &ne` before any commit (`draw.rs:765`), `preview_drawn` drops `drawn` and releases `&nn, &ne` once (`draw.rs:401-404`), and `try_with_planned_view` always unsketches (`move_plan.rs:37`). Nothing is left behind.
- **Work per mouse move:** Acceptable. Far from water (or on `StreetTram`), `low_over_water` does one `fit_shape` + one `water_spans` bitmask scan at 12.5 m steps (same work `bridged` already did) and 0 `low_wet` iterations. When refused for water, `refused_for` skips `self.w.sketch(op.clone(), true)`, doing less work per move than before.

VERDICT: FIX 1

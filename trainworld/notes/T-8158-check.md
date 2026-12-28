VERDICT: simplest

1. **Simplest model:** `VERDICT: simplest` — `EdgeData::ramps` already stores each ramp's own span (`sim/src/track/heights.rs:16-20`), `geom::ramp_limits` reads each ramp's own length (`sim/src/track/geom.rs:645-652`), and `heights::issues` checks down to the kind's floor (`sim/src/track/net/validate.rs:293`). Passing `least` into `bridge::over`/`lay` and sketching `raise_end` before accepting a lift adds no stored state, no old-model fallback, and no repair step.
   - rule: An automatic ramp is as long as the target speed wants, or as long as there is room for, down to the track kind's shortest ramp; exceptions:
     - a new loose end with no room for the full ramp stays up at +1 (`bridge.rs:112-113`, `124`) — keep (without it, ending just past water crams a steep ramp instead of staying elevated, T-656/T-2414).
     - a blueprint loose end with no room for the full ramp is lifted to +1 (if its lifted piece passes checks) before shortening the drawn ramp (`route.rs:1010-1032`) — keep (without it, existing full-speed crossings slow down, and Anita was told they stay).
     - between two crossings the track comes down only when two full ramps fit, else it stays up (`bridge.rs:87`, `120`) — keep (without it, track dips steeply between close crossings instead of staying on one full-speed viaduct).
     - flyover legs (`flyover.rs:152`) and lifted pieces (`bridges.rs:98`) keep full length — keep (flyovers pick shape and ramp together; `raise_end` keeps the existing piece's own ramp length).
     - a ramp refused for what it crosses (e.g. a platform under a long ramp) still falls back through `ramp_tries` for the whole piece (`route.rs:84-106`) — keep (rare; plan notes it).

2. **Edit time:** edit time risk: two bounded inefficiencies to fix in the plan before launch.
   - On a refused bridge (water `< floor + SHORE` from a non-lift end), try 0 (`len = 750` on maglev) already tries `least = floor` and `raise_end` (which uses the existing piece's own `net.edge_ramps(e)`, independent of `len`), yet `route_op` (`sim/src/track/wasm/route.rs:84-106`) still runs tries 1–3 (`200`, `160`, `120`), repeating `fit_stroke`, `bridge::water`, up to 3 `raise_end` sketches, and whole-route `sketch` 4× per pointer move. Fix: use `geom::ramps().floor` in `short_end` (`wasm/bridges.rs:31`) and stop `ramp_tries` when `bridge_refused` already failed at `floor`.
   - On a long drawn track over many track crossings from a blueprint loose end, calling `shaped` twice (full, then floor) runs `flat_spans` and the whole-world `station_room` node scan (`wasm/bridges.rs:227-241`) twice; the plan already avoids doubling `station_room` inside `ramped`, and `edit-work.mjs` (typical + big) bounds the rest against master.

3. **Derived state:** derived state: none. Each laid ramp's span is already stored in `EdgeData::ramps`; speed limits, labels, validation, cuts, joins, and reshapes already read it directly.

4. **Visible extras:** visible: as asked. No new strings, UI, or unasked behavior. Note one unintended slowdown to fix (see gaps #1): the plan's `ramped` order can make a crossing near a station slower than master on regular and high-speed track. Also note that on pieces that previously fell back to 200 m, gaps between two crossings (e.g. 430–1,500 m on maglev, 430–829 m on high speed) will now stay up as one full-speed viaduct instead of dipping down at 160 km/h.

5. **Limits:** limits: ok. No fixed speed/memory threshold (compares `edit-work.mjs` against master in the same run). No penalty, rule, or test limit removed; 0 track rule rows added, removed, or reworded.

6. **Gaps:** gaps: four concrete code/logic fixes needed in the plan before launch:
   - **`ramped` 4-try order slows crossings near stations (`sim/src/track/wasm/bridges.rs:160-175`, plan lines 38–39):** Trying `(floor, with station room)` before `(floor, without station room)` lets a steep padded ramp beat a much longer unpadded ramp (e.g. regular track at 195 m with 50 m station padding gets `130.5 m` / 104 km/h instead of master's `160 m` / 128 km/h; high speed at 250 m with 110 m padding gets `125.5 m` / 100 km/h instead of master's `200 m` / 160 km/h or unpadded `235.5 m` / 188 km/h). Fix: try `(full, with room)`, `(full, without)`, then `(floor, without)`.
   - **Track crossings from a blueprint loose end won't reach `floor` (`sim/src/track/wasm/route.rs:1006-1035`, plan lines 40–43):** When `dead_end_on_ground` is true and the drawn piece crosses track (no water), `ramped` sets `self.ramp_failed = true` (`bridges.rs:181`), not `self.bridge_refused`. If the floor retry sits only inside `if self.bridge_refused`, Test 3 (`ramp_tests.rs`, high speed from a loose end over track at 300 m) will never try `floor` and will fall back to 200 m. Fix: attempt `raise_end` only on `self.bridge_refused && !quad`, then reset `(bridge_refused, ramp_found, ramp_failed)` and retry `shaped` with `floor` whenever `self.bridge_refused || self.ramp_failed`.
   - **Far end after a raise (`sim/src/track/wasm/route.rs:1019`, plan line 63):** Keeping `ramped(&up, ...)` at full length only after a raise means a maglev whose start is lifted to +1 and whose far end is 300 m from water fails try 0 and falls back to 200 m on try 1 instead of getting a 285.5 m ramp. Allowing `floor` after a raise (trying full first) keeps the rule uniform.
   - **Minor master/plan mismatches:**
     - Plan cites `route_op_at` (lines 40, 65, 70, 141, 163, 169) where the code is `route_op_as` (`sim/src/track/wasm/route.rs:863`; `route_op_at` is the wrapper at line 111).
     - `dead_end_on_ground` (`sim/src/track/wasm/bridges.rs:113`) is private and needs `pub(super)` to be called from `route.rs`.
     - `docs/track-and-service.md` has "Ramp length per level" as a bold lead-in inside `- **Levels**` (line 247), not a heading.
     - `Commands:` (line 137) omits the done command (`node trainworld/checks/gates.mjs --change fix`); all listed commands and `gates.mjs` pass `trainworld/tools/worker_allowlist.py` (`agent_cargo.py` via `py_runs` line 279, `edit-work.mjs`/`play.mjs`/`gates.mjs` via `checks_scripts` line 295).
   - Verified ok: Readers table matches `git grep` on master; no new `#[test]` (all three existing tests exist at `bridge_tests.rs:437`, `water_gap_tests.rs:140`, `ramp_tests.rs:58`); old saves need no change (`stored_ramp` at `bridges.rs:283` and `ramp_speed` at `geom.rs:625` still apply 0.8 km/h/m to ramps `< 200 m` on regular track and to all ramps on fast track); order with `T-8161-plan.md` is clean (only `wasm/route.rs` and `docs/track-and-service.md` in non-overlapping functions/paragraphs; T-8158 first is sensible).

## Goals

- No goal tags on T-8158 or T-8159 in `trainworld/TASKS.md:281-286`.
- goals: none further away (no new refusal; Track 4 has fewer refusals; Saves 1 untouched).

CHECK: PASS WITH FIXES

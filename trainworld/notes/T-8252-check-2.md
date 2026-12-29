VERDICT: simplest

1. **Simplest model:** All three new/revised pieces stay minimal and avoid parallel models.
   - Change 7 derives "lost a stop" directly from the runs (`RunStop::serves` across both runs, falling back to `line_stops` only when both runs are empty) in [world/impact.rs:69, 602-605](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L69), removing the mismatch where the notice read `line_stops` while trains ran `line_runs`.
   - Change 4's differing-start closed-lap check (`runs.iter().all(|r| exact_closed(r)) && runs[0][0].serves != runs[1][0].serves`) in `shared_order_differs` ([runs.rs:1142-1149](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1142-L1149)) subsumes `out.is_empty() && runs.iter().all(|r| exact_closed(r))` cleanly without keeping `simple_asymmetric`.
   - Change 1's `station_built` gate (`can_one_stop(st) && (!net.station_built(st) || !net.way_limited(st))`) uses existing `Network::station_built` ([net/stations.rs:168-170](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L168-L170)) instead of adding a new `way_limited` variant.
   rule: A stop that only one direction makes stays one way through later edits (including after switching Exact stops off), unless its track forces that direction, and a stop is only reported lost when neither direction still calls there; exceptions: a line whose two directions visit shared stops in different orders, or two closed laps starting at different stations, keeps separate lists (keep — no single list can hold both).

2. **edit time ok**
   `Frozen::capture` ([world/impact.rs:63-78](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L63-L78)) already loops over all `n` lines once per edit; collecting deduplicated `RunStop::serves` across `runs[0]` and `runs[1]` is O(total stops in save), same order as `line_stops(l).to_vec()` and `vias` already there (use `sort_unstable(); dedup()` rather than quadratic `contains`). Change 1 and Change 4 add O(1) checks.

3. **derived state: none**
   `Frozen::stops` is a transient pre-edit snapshot inside `apply_and_derive_with` ([world/reroute.rs:183, 286](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L183)), not persisted or cached across edits. `shared_order_differs` and `mark_ones` read stored `runs` and station state directly.

4. **visible: as asked**
   Change 7 fixes false/missing `LostStop` notices in `removal_report` ([wasm/links.rs:828-830](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L828-L830), [app/src/game/remove.ts:110-117](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/remove.ts#L110-L117)) and `edit_impact()` with no new UI or strings.

5. **limits: ok**
   No fixed speed/memory stop rule, no refusal loosened, no track rule row added or rewritten.

6. **gaps: none**
   - **Change 7 — readers of `Frozen::stops`:** Grep confirms the only readers of `Frozen::stops` in the repo are [world/impact.rs:604-605](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L604-L605). Note one minor side effect in `diff_impact`: `now_stops` is also checked at [world/impact.rs:615](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L615) (`if now_stops.contains(&at)` for `StopMoved`), so switching `now_stops` to served stations makes `StopMoved` consistent with `stops_moved(before, net.line_runs(l))` for run-1-only stops on Exact lines; deduplicating `Frozen::stops` also avoids duplicate `LostStop` rows when a loop loses its start/end station.
   - **Change 7 — station deletes, renames, buses/ferries, player-edited lines:**
     - *Station deletes:* `plan_removal` ([wasm/links.rs:1478-1505](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L1478-L1505)) already matches `line_runs` on `s.node` and `s.serves`, strips them via `line_without`, and emits `Op::Line`, placing the line in `info.lines` -> `pool` so `diff_impact` emits `LostStop` and `removal_rows` ([wasm/links.rs:828-830](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L828-L830)) surfaces it.
     - *Station renames:* `rename_stations` ([wasm/stations.rs:1306-1328](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1306-L1328)) only mutates name fields; node IDs and `runs` are unchanged, so no `LostStop` fires.
     - *Buses and ferries:* `is_rail_parent(net, l)` ([world/impact.rs:64, 161-163, 601](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/impact.rs#L161-L163)) skips them in `Frozen::capture` and `diff_impact`; `removal_rows` ([wasm/links.rs:799-805](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L799-L805)) handles them separately via `net.line_stops(l)`.
     - *Lines the player edits himself:* `Op::Line` puts the line in `info.lines` -> `pool`; extending an Exact line past its old end keeps the old end in `now_stops` if the return still calls there (no false `LostStop`), while dropping a stop from both ways still emits `LostStop`.
   - **Change 4 — differing-start laps:** Verified all callers of `shared_order_differs` ([runs.rs:1205, 1289](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1205)) and `asymmetric` ([net/validate.rs:755](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L755)): returning `true` for two `exact_closed` laps with `runs[0][0].serves != runs[1][0].serves` prevents `Issue::NoLapBack` in `check_route_with`, keeps `resplit` skipping them after Change 6 drops its second guard half, and keeps `listed` / `exact_asymmetric` unchanged.
   - **Change 1 — `station_built` condition:** Verified `way_limited` ([perdir.rs:63-71](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L63-L71)) passes `built_only = true` in `anchor_serves` and `side_stops` ([perdir.rs:95-117](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L95-L117)), whereas `can_one_stop` ([perdir.rs:256-260](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L256-L260)) checks `one_side`, `!leg_stop`, and `served_ways` ([net/stations.rs:759-761](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L759-L761), which includes blueprint platforms). Gating `!way_limited(st)` on `station_built(st)` marks all-blueprint two-way stations while leaving 1-built + 1-blueprint stations unmarked.

## Goals

- T-8252 has no goal tag in its head line.
- goals: none further away (differing-start laps remain asymmetric in `shared_order_differs`, preserving Saves 1; no new refusal).

CHECK: PASS

# Unification Audit (2026-12-04)

Three read-only `research` (Flash) subagents scanned station-representation splits (`6336721f`), track/mode splits (`365f7522`), and UI-vs-sim / line-state drift (`b893af1b`).

## Group A — High-impact v0.5 unifications (pending Anita's call on priority/filing)

### A1. Station Inspector & `PlatformAt::Slot` parity (closely related to `T-5444`)
- **Click-to-remove platform disabled on `Slot` stations:** `PlatformPicture.tsx` (`kind=3`, `r.edges=0` -> `clickable=false`) + `platpic.rs::station_picture`/`edit_platform_edges` reject non-`On`, unlike `On` anchors and `kind=0` by-axis stations.
- **Copy layout drops track count/island template on `Slot` stations:** `sim/src/track/wasm/layout.rs::layout_of` copies 3+ track `Slot` stations as 2-track Side.
- **One-way error reason on `Slot` stations:** `sim/src/track/wasm/lines.rs::one_way_station_tracks` hits `_ => false` on `Slot`, reporting `"cut"`/`LinePath` instead of `"oneWay"`/`OneWayReach`.
- **Track-purpose filtering skipped on `Slot` stations:** `sim/src/track/wasm/platforms.rs::station_platforms` + `platgoal.rs::exact_plat_exists` skip `key_open_to` when `anchor_of` is `None`, still offering closed-track platforms.

### A2. Mid-segment (`ports == 0` anchor) vs joint (`ports > 0` node) station map actions
- **Box-select drag skips all anchor stations:** `sim/src/track/wasm/edits.rs::moved_by_inner` + `app/src/map/blueprintBox.ts::BlueprintBox.within` filter out anchors (only slides `[node]` alone).
- **Station placement auto-slide (`roomSnap`) ignores anchor stations:** `app/src/map/stationSnap.ts` (`stationHere`/`layoutIssues`/`roomNear`) slides clear of node stations but fails with `PlatformStation` on anchors.
- **Track Inspector delete only trims `ports === 2` stations:** `app/src/game/remove.ts` (`stationTrim`/`removeThing`) ignores mid-edge anchors and `ports === 1` dead-end stations for confirm prompts and deleted length.

### A3. 3+/quad, tram/busway, and one-way track drawing parity
- **3+/quad non-adjacent manual crossovers blocked in UI:** `app/src/map/trackSnap.ts` (`notBesideStart`/`snap`/`slotTargetsAt`) requires `Math.abs(slot - startSlot) === 1`, even though `route.rs::drawn_crossover` and `crossovers.rs::plan_manual_crossover` support non-adjacent crossovers.
- **Ctrl + 3+/4-track tram flips street snap on and drops to 2 tracks:** `tools.ts::streetSwitch` + `trackDraw.ts::streetReq` (hardcodes `tracks: singleTrack ? 1 : 2`); `stationFree.ts::piece` hardcodes `more = tram() ? 2 : buildMode(true).count`.
- **Tram/busway snapped routes skip end-rail alignment:** `route.rs::route_op_as` / `stroke.rs::tram_ends` (`tram_leads` skips `route_end_targets` when `family != 0` and `pis` non-empty).
- **Station snap ignores `oneWay` across plain joints:** `stationSnap.ts::joinThrough` omits `oneWay`/per-slot ways vs `corridor.rs::alike_across` (`PlatformJoint` refusal).

### A4. Partly-built lines (`planStops`) locked out of Line Inspector edits
- `LineInspector.tsx::RailLineInspector` (`partly = !!l.planStops`) and `ExactStops.tsx::ExactStops` disable `removeStop`, `dropExactStop`, `dropVia`, `canDrag`, `canSplit`, and `stopPicks` even while passed-stop add, sorting, Exact toggle, and map/`GroupInspector` edits still operate on `planStops`.

## Group B — Fold into already-planned v0.5 tasks
- **Exact asymmetric return runs (`b893af1b` #2 & #3):** `GroupInspector.tsx` / `lineTool.ts` / `stopMarkers.ts` calling `drop_stop`/`end_line_at`/`stop_passed`/`turn_end`/`open_loop`/`one_way_stop` without updating `d.exact_stops` (then `run_line_turnbacks_core` overwrites `exact_stops`), plus `lines.rs::stop_tiers_with` and `StationInspector.tsx::Waiting` ignoring `exact_stops[1]` -> **fold into `T-5416` (`RunStop` unified model) brief!**
- **Track-count upgrade silently refusing `Add a track` pieces (`365f7522` #4):** `rebuild.rs::tracks_ok` drops `any_planned()` into `refused` with empty reason -> **fold into `T-5439` R1 brief!**

## Group C — Post-0.5
- **Crowding Panel hiding Passing tracks (`b893af1b` #1):** `CrowdingUpgrades.tsx` / `clockQueries.ts::upgradeCosts` omits `station_passing_state`, showing built passing tracks as `"ineligible"` and including `"on"` cells in `toRemove`.

VERDICT: simplest
Anita chose option B and was told old Manual stops stay where placed while automatic lines within 200 m gain the stop, so steps 5–6 are needed to honour that (and Track 6); the rest of the plan is strictly simpler than master (deletes `SKIP_STATION`, `SKIP_LANES`, `reach`'s `l` param, and the `brt_any` branch in `lines_touched`, [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L112-L113), [bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L545-L596)).

2. edit time ok
   `lines_touched` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L527-L560)) only widens blueprint-station replans on constructed plain lines to BRT stations (same per-touched-station bbox/projection check BRT lines do today); `trains_read` ([history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1117)) still reads only `p.1` (constructed); `keep_hand_stops` runs once on load for saves below the new level.

3. derived state: `LineSvc.brt` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L476-L482), set in [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L607-L620) `build_bus` beside `bus_size`/`ferry`/`boat`)
   Rebuilt on every `build_bus` call and checked in `same_build` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L761-L778)); avoids widening `waiting_cap`'s signature or threading line ids into `boarding.rs:1807`.

4. visible: as asked
   Matches option B (28 s stop, 0 extra dwell, 200 waiting cap, station demand/catchment, old Manual stops kept, unbuilt BRT skip note on plain lines); fixing `BusInspector.tsx:534` stops overcounting dwell at BRT stations. The four items under "Not in the description she answered" all follow from existing rules.

4b. limits: ok
    No fixed speed/memory stop rule, no penalty/rule/test limit removed, 0 track rule rows added or rewritten.

5. gaps: two small fixes
   All readers of `SKIP_STATION`, `SKIP_LANES`, `Reach::why`, `reach`, `Touch::station_places`, `busInspector.skipsLanes`, `stopMarkers.busSkip`, `issues.brtStop`, and `LineSvc` match master, and no other existing tests break (`bus_tests.rs:405`, `1055`, `1742`, `1779`, `1878`, `1933` stay green); done command, fixture, `held-saves.mjs`, `l10n.mjs drop`, and save level count (BASE 59 + 49 existing `.level` files = 108 -> 109) all check out.
   - **Fix 1 (`keep_hand_stops`, step 5):** gate on `!r.brt` rather than `!r.brt_any()`. On master ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L580-L590)), a constructed Manual line with blueprint BRT lanes (`!r.brt && r.brt_bp`) got `SKIP_LANES` and did not stop at built BRT stations either, while a planned BRT line (`!r.built`) already has `r.brt == true`.
   - **Fix 2 (`same_build`, step 4):** compare `a.brt == b.brt` at [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L776-L777) in addition to naming `brt: _` in the destructure.

6. Goals: task `T-7358` carries no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L535-L538).
   goals: none further away
   Track 6 is protected by step 5; no new refusal or rollback is introduced; Performance 1–3 are unaffected.

**Named/connected stops within 50 m of a BRT station on an automatic line:**
- **Verified — and it already happens today.** In `plan_by` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L849-L867)), any station in `fixed` (train station for any bus, BRT station for a BRT line today) suppresses a kept stop within `KEEP_M` (50 m) on the ground and `STATION_GAP_M` (100 m) along the road; station stops always get `keep: None` ([bus.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/bus.rs#L960-L964)); and on load, `drop_keeps_except(&taken)` ([saves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/saves.rs#L388-L395), [keeps.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/keeps.rs#L98-L118)) drops every untaken kept stop and links to it. So this is the existing rule whenever a BRT station is built beside an automatic BRT line (or a train station beside any automatic bus line); T-7358 only exposes old saves' plain automatic lines to it on first load.
- **Smallest way to keep connections if wanted:** the BRT station already has its own name, and `KeepLink::Station(s2)` cannot cleanly move to `net.link(brt, s2)` because station links ([links.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/links.rs#L15-L31)) are paid passages with upkeep and complex merging whereas `KeepLink` is free up to 1 km. For `KeepLink::Keep(k2)` only, ~10 lines before `drop_keeps_except` on old-level loads could rewrite `k2`'s link to `KeepLink::Station(brt)` — but matching the existing BRT-line / train-station rule (no special case) is cleaner.

CHECK: PASS WITH FIXES

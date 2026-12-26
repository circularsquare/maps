VERDICT: simplest
1. Putting the three new cable constants (`CABIN_PRICE`, `RUN_COST_CABIN_KM`, `CABLE_STATION_COST`) in [ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry.rs#L24-L35) beside `BOAT_A` keeps [params.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/params.rs#L308-L316) untouched and lets [store.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/store.rs#L719-L727) (`super::ferry::CABLE_STATION_COST`) and [money.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L553-L563) (`FLEET_ROWS`) read them from one owner. Treating a waypoint with turn ≤ 7° as a tower in `ferry::limits` uses the existing route points directly with no extra kind or flag, and matches [T-4334.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-4334.md#L310).
rule: a cable car line runs 10-rider cabins straight between land stations and waypoints at up to 21.6 km/h (1.0 m/s²), passing waypoints that turn 7 degrees or less at full speed and slowing to 2 m/s for 30 m through sharper turns, with at most 1 km of unbroken water along the rope; exceptions: none.

2. edit time ok
The ≤ 7° turn check runs in `ferry::limits` ([ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ferry.rs#L288-L299)) at O(1) per waypoint on air routes only; no loop or scan is added.

3. derived state: none
Tower vs angle-station classification is computed on the fly from adjacent route segments when `ferry::limits` runs during service build ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L709-L712)) and `ferry_quote` ([ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry.rs#L139)).

4. visible: as asked
No UI, string, or changelog item changes in this stage; players cannot create a cable line until stage C3.

5. limits: ok
No fixed speed/memory stop rule, no removed or loosened penalty/rule/test limit, and no track-rule rows touched.

6. gaps: none
   - First-check fixes are in [T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L63-L66), [T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L127-L129), and [T-7883-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7883-plan.md#L149-L155) (`fleet_tests.rs`, `demand-kernel.md`, `last_port`, `ferry_quote` pricing, and `held-saves.mjs`).
   - Post-T-7546 fit against master verified in all five files:
     - [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L241-L243) (`station_berth`) and [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/stations.rs#L1056-L1068) (`check_station`) match; `built_view` (L30), `station_data` (L273), and `set_station` (L946) pass `berth` through unchanged.
     - [mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L6) (`Boat` import) and [mid.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/mid.rs#L122-L134) (`write_lfb1`, `read_lfb1`) match [save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L359-L383).
     - [frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/frame.rs#L53-L57) (`convert_frame`) transforms `st.berth` in one loop, ready to match `Berth::Water(b)`.
     - [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L251-L252) (`LineSvc::boat`), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L457-L459) (`crush`), and [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L481-L487) (`waiting_cap`) match.
     - [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L696-L742) (`build_ferry`) and [build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L751-L756) (`same_build`'s `boat: _`) match.

## Goals

([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L388-L391) `T-7883` has no goal head tag.)

goals: none further away
Checked against [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55): the ≤ 7° tower rule only avoids slowing on slight cable bends and adds no refusal; the constant move and post-T-7546 file fit affect no goal.

CHECK: PASS

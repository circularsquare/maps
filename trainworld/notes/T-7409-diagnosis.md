### Diagnosis of T-7409

The screenshot ([1797865086-60989dff-1.webp](file:///C:/Users/anita/projects/maps/artifacts/trainworld/feedback/1797865086-60989dff-1.webp)) shows a 29-station, 34.5 km Yamanote loop (39 km/h, ~53.1 min lap), 5 min headway at High (22 trains = 11/dir) and `none` at Medium/Low, paused at **07:35** Wednesday, zoomed on the south arc (Shinagawa–Meguro), not the first station. Because the UI only shows the loop/direction toggle when `line_loop` is `Circle` (1) or `Balloon` (2) ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L578), [LineInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/LineInspector.tsx#L244)), `ls.is_loop()` is definitely `true`.

---

### Candidates

1. **Loop flag set while route is still out-and-back / Balloon (`LoopKind::Balloon`)**
   - **Code path:** `stops_loop_kind` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L1537-L1543)) returns `LoopKind::None` whenever `!stops_closed(stops)`, so a line cannot show the loop setting ON while `ls.kind == None`. However, if track doesn't close straight-through at stop 0 (`turns_back(p1, p0)`), `route_lap` / `lap_kind` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1446-L1467), [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L816-L833)) classifies it as `LoopKind::Balloon`, setting `carries_on = [false; 2]` ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L572-L576)).
   - **Explains symptoms:** **Both ways only** (both laps turn back at stop 0). **Not one-way vanishing** — `ls.is_loop()` is still `true`, so `hand_over` still pairs run 0 → run 0 and the train turns back rather than vanishing.
   - **Master / v0.4.7.4:** Both (`v0.4.7.4` [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs) L334, `service.rs` L217).
   - **Rust test:** Start from `scenes::teardrop_tail()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L384)); assert `line_loop == LoopKind::Balloon`, `carries_on == [false; 2]`, and after `set_line_one_way(l, true)`, `line_trips` still has `t.next.is_some()`.

2. **Lap's end treated as a terminus when platform/track differs between lap start and end**
   - **Code path:** For a `Circle`, `Pass::search` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1094)) forces closing onto the exact starting `PathEntry` via a forward move (`moves_from`), `check_route_with` enforces `closes_on_track` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L656), [platgoal.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/platgoal.rs#L319-L323)), and `service/build.rs` sets `carries_on = [true; 2]` unconditionally for `LoopKind::Circle` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L573)). Only falling back to `Balloon` makes stop 0 a terminus.
   - **Explains symptoms:** Same as #1 (both-ways turnback if `Balloon`; does **not** explain one-way vanishing).
   - **Master / v0.4.7.4:** `closes_on_track` is on master only (not in `v0.4.7.4`); `Balloon` via `turns_back` is in both.
   - **Rust test:** Start from `scenes::double_ring()` ([scenes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/scenes.rs#L487)); assert a closed ring has `line_loop == LoopKind::Circle`, `closes_on_track == true`, `carries_on == [true; 2]`.

3. **Trains leave service at lap's end because headway is `none` in the next demand period**
   - **Code path:** `PERIOD_HOURS` ([shared/mod.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/mod.rs#L14-L15)) runs High `06:00–20:00`, Medium `20:00–24:00`, Low `00:00–06:00`. With `lead ≈ 26.5 min` ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L622)), High departures run `~05:33–19:33`. Past `19:33`, `hand_over` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1259-L1322)) sees the next departure > `HANDOVER_MAX_S` (3600 s) away and leaves `t.next = None`, `t.end = t.ready`.
   - **Explains symptoms:** **One-way vanishing after ~19:33 only.** Does **not** explain both-ways turning back (both vanish at ~19:35–20:27), nor anything at **07:35** (mid-High steady state).
   - **Master / v0.4.7.4:** Both (`v0.4.7.4` `service.rs` L575, L2219).
   - **Rust test:** Start from `scenes::double_ring()`, set `auto = [300, 0, 0]`; assert `line_trips` in `07:00..08:00` all have `next.is_some()`, while trips finishing after `19:35` have `next.is_none()`.

4. **Trip table drawing one lap per train with a gap before the next**
   - **Code path:** `hand_over` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1323-L1325)) extends `trips[w].end = t.draw` and `trips[w].next = Some(t.draw)`. `trainDist` ([trainEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainEval.ts#L129)) draws `w` until `a_end + eps` and the next trip from `t.draw - eps` — zero gap in steady state.
   - **Explains symptoms:** **Neither** in steady state (a gap only occurs when `hand_over` fails to pair, i.e. #3).
   - **Master / v0.4.7.4:** Both (`v0.4.7.4` `service.rs` L2204).
   - **Rust test:** Start from `scenes::double_ring()`, set 5-min High headway; assert every trip in `07:00..08:00` has `t.next == Some(t.end)` and a same-run trip departing at `t.end`.

5. **Two directions each with their own lap + JS handover hardcoding the opposite run (`!== run` / `1 - run`)** — **MOST LIKELY**
   - **Code path:** By D3 ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1353-L1378)), a two-way loop has two independent laps (run 0 CW, run 1 CCW). By R106 ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L479-L491) `loop_meet`, [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L606-L607)), a double-track ring's laps share no same-direction track, so `loop_offset == 0.0` — **run 0 and run 1 depart stop 0 at the exact same timestamps**. `hand_over` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1283)) pairs `run → run`, but `TrackApi::trips` ([wasm/service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L138-L139)) only sends the `next` timestamp (not the next run). Then **`followTrain`** ([trainFollow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.ts#L28-L34), called every frame at [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L329)) searches **only** `profileRun(pk) !== run`:
     - **Both ways:** `loop_offset == 0` means the opposite run departs at the exact same `next` timestamp → selection/camera jumps from run 0 → run 1 (and run 1 → run 0), making trains of **both directions turn back** at stop 0!
     - **One way:** no `profileRun(pk) !== run` trip exists → `j = -1` → selection stays on the ended trip, `trainDist` stops drawing it at `u_time > a_end + eps`, and `cameraFollow` ([cameraFollow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cameraFollow.ts#L76-L77)) drops it → the train **vanishes** at stop 0!
     - The same `1 - run` assumption sits in `TrainGuard::nextOf` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1107)) and `trainStands` ([boarding.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L314)).
   - **Explains symptoms:** **Yes — both** (both-ways turnback AND one-way vanish, at 07:35, with loop ON).
   - **Master / v0.4.7.4:** **Both** (`v0.4.7.4` [trainFollow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.ts) L30 has the identical `profileRun(pk) !== run`).
   - **Rust test:** Start from `scenes::double_ring()`, set 5-min High headway; assert `ls.loop_offset(HIGH, 300.0) == 0.0` and at a trip's `t.next == Some(d)` both run 0 and run 1 depart at `d` (colliding for `!== run`), while after `set_line_one_way(l, true)` only run 0 departs at `d`. (Pair with a small TS test on `followTrain` using `is_loop` / `LineSvc::after`.)

---

### Settling question

**Were they clicking/following a train (selection halo or camera follow) — or in the save, is `line_loop` `Circle` (`carries_on == [true, true]`)?** If yes, `trainFollow.ts:32` (`profileRun(pk) !== run`) is the exact bug; if trains visibly turn back *unselected* on the map, inspect stop 0's track in the save to see if `line_loop == Balloon`.

CAUSE: likely — `followTrain` ([trainFollow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.ts#L32)) hardcodes `profileRun(pk) !== run`, which jumps a followed train onto the opposite-direction departure (same timestamp via `loop_offset == 0`) on a two-way loop and loses it (vanishes) on a one-way loop.

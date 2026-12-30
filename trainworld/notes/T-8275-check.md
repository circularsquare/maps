VERDICT: simplest

1. One subtraction in [TrainStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L53) reading the existing single source of truth `live.overlay?.renderer.tripLag(trip)` (already read by [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L37), [Speedometer.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/Speedometer.tsx#L60), [pick.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/pick.ts#L535), [networkTips.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTips.ts#L93), [cameraFollow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/cameraFollow.ts#L40), [trainFollow.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.ts#L25), and [trainSound.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainSound.ts#L454)). Keeping [TrainTable.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainTable.tsx#L66) as the printed day plan avoids adding holds to the sim.
   rule: Every time the train panel shows counts from where the train is drawn; exceptions: none.

2. edit time ok
   One array lookup in `TrainStops` when an open train panel redraws (once a game minute, [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L30)); nothing in edits, previews, or per-frame loops.

3. derived state: none
   Reads `renderer.tripLag(trip)` ([rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L88-L90)) directly—the same source `tripAt` ([TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L37), [networkEval.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.ts#L233)) and `Speedometer` already call.

4. visible: as asked
   No new strings, controls, or columns; only fixes the minutes in the existing "Next stops" list for held trains.

5. limits: ok
   No fixed speed/memory stop rule, no removed penalty/rule/test limit, and no track rule row changes.

6. gaps: [T-8275-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8275-plan.md#L30) cites `checks/t2980-terminus.mjs` as the fallback scene, but that file no longer exists on master (`git ls-files trainworld/checks/`). Replace that fallback with either an existing scene from [test-scenes.md](file:///C:/Users/anita/projects/maps/trainworld/docs/test-scenes.md#L31-L33) or the instruction "if it doesn't reproduce in 2 runs, stop and report the shape you need".
   - **Commands & budget:** `npm run check --prefix trainworld/app`, `checks/play.mjs`, and `tools/changelog.py` are all permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L61-L89) and [test_worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_worker_allowlist.py#L337); typecheck + 1 game run matches the `App logic` budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).
   - **Claims verified:** `TrainStops` only caller is [TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L150); `docs/ui-inspectors.md` "Next stops" is at [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L805-L809); `networkEval.test.ts` covers `lag` at [networkEval.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEval.test.ts#L321-L384).
   - **`renderer.tripLag` & no double-counting check:**
     - **Out of view / hidden:** [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L820-L825) and [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L840-L852) decay `lag` at `LAG_DECAY = 0.3` s/s; when zoomed below `TRAINS_ZOOM` or trains are hidden ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L1044-L1050)), `lag` stays frozen until trains draw again. Both `TrainInspector` (`tripAt`) and `TrainStops` read the same `tripLag(trip)`, so `seg` and `now` stay aligned.
     - **Buses (and ferries/cable cars):** `lineCars < 1` ([networkTypes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkTypes.ts#L17-L22)), skipped by `TrainGuard` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L391)), so `tripLag` is always `0`.
     - **Exact lines & single-track meets:** `reachAt` searches the trip's profile phases (which include timetabled stands); `holdOnSingles` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1450-L1562)) pins `tau` at `tIn` (end of the stop's stand, [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1614)), so `lag` accumulates only past the timetabled stand and is never counted twice with it.
     - **Paused & fast speeds:** When paused, `dt = 0` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L733)) freezes `lag`. At fast speeds (up to 100x, [clock.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/clock.ts#L22)), `lag` updates normally per frame (or resets to 0 if a step exceeds `JUMP_S = 900` s, [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L61)), and `TrainStops` reads the same `tripLag` as `TrainInspector`.
     - **Nothing counted twice:** `seg` ([TrainInspector.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L88)) only picks which upcoming stops `k >= seg + 1` to list; `lag` is subtracted once in `now`, matching `tripAt`, and `periodAt(clock.minute.value * 60 + shift + inS)` ([TrainStops.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L63)) adds remaining travel time `inS` to current game time.

## Goals

T-8275 has no goal in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L363)).
goals: none further away

CHECK: PASS WITH FIXES

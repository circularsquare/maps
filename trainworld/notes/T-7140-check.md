VERDICT: simplest
Storing the departure stand once in `LineSvc::stand(r)` and narrowing `LineSvc::paired()` to two-way circles (`kind == Circle && !one_way`, mirrored by `pairsTrains` in TS) lets all existing count/cap/settle readers follow without repair passes or special cases ([service.rs:583-585](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L583-L585), [settle.rs:573](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L573), [types.ts:417-419](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L417-L419)).

2. edit time ok
`stand(r)` is an O(1) match on `LoopKind`, `hand_over` does the same per-line work ([service.rs:1103-1195](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1103-L1195)), and `trips_key` only adds the stand/paired bits to the existing per-line hash ([tripkey.rs:103-104](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/tripkey.rs#L103-L104)).

3. derived state: none
`stand(r)` and `paired()` are pure reads of `LineSvc::kind` and `LineSvc::one_way`; `trips_key` is an existing memo key updated to match `hand_over`.

4. visible: as asked
Two-way balloons step and count by 1 (weekdays and weekends, manual and headway) instead of rounding up to even; circles, one-way loops, and open lines are unchanged. The plan also rightly flags an **ack** at landing against the 2026-12-07 balloon wording in [DECISIONS.md:77](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L77).

4b. limits: ok
No fixed speed or memory numbers in stop rules (probe compares `rowTrains` against master's 6, 5, 3, 2 on the same save); no penalty, rule, or test limit removed (even rounding stays for circles); 0 track rule rows added or rewritten in `docs/track-rules.md`.

5. gaps: two app `Trip::next` readers need fixes before launch
- **Missed reader (`terminalBays.ts`):** The plan's `Trip::next` readers list omits [terminalBays.ts:396](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L396) (`nextOf`), [trainGuard.ts:1116](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L1116) (`nextOf`), and [boarding.ts:317](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/boarding.ts#L317) (`trainStands`). `trainGuard.ts:1116` already tries `1 - run` then `run`, and `boarding.ts:317` is a pre-existing loop limitation, but **`terminalBays.ts:396` breaks for two-way balloons**: `terminalEnds` sets `end.loop = true` specifically for balloons (`l.loopKind === 2`, [terminalBays.ts:274,300](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L274-L300)), so `adjacentRun(run, true)` only looks in the same `run`. When a balloon tram hands over to `1 - run`, `nextOf(t)` returns `undefined`, skipping departure bay/walk-out assignment ([terminalBays.ts:433-439](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L433-L439)) and falling back to `t.end + CLEAR_S` ([terminalBays.ts:408-409](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L408-L409)). Fix: when `endOf(t)?.loop` is true, check both `run` and `1 - run`.
- **Bug in proposed `trainFollow.ts` change:** Matching `next` "on either run, other than the trip itself" ([trainFollow.ts:32](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainFollow.ts#L32)) breaks **open lines** whenever run 0 and run 1 share the same departure time `next` (common when `off == 0`): `trips` is sorted by `(draw, line, run)` ([service.rs:1214](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1214)), so a train finishing run 0 at `next` matches run 0's departure at `next` (`k !== i`) before run 1's and teleports to the opposite terminal. On two-way circles (where `loop_offset == 0`), run 1 would likewise jump to run 0. Fix: prefer `profileRun(pk) !== run` first and fall back to `profileRun(pk) === run && k !== i` (like `trainGuard.ts:1116`), or match same-run for circles and prefer other-run otherwise.
- Verified clean: all 15 `.paired(` sites in `sim/src/`, all 6 `loopHalves` sites in `app/src/`, all `hand_over` callers, and both done-command files (`artifacts/trainworld/scratch/d7137/probe.mjs` and `artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save`) exist and match the plan.

6. goals: none further away
`T-7140` carries no goal tag ([TASKS.md:994](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L994)). Checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md): no new refusal, rollback, or undo is added (T4, T9 untouched); trams still turn back only at the tail's end (T3); no perf or drawing goal regresses.

CHECK: PASS WITH FIXES

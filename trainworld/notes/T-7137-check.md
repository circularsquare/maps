VERDICT: simplest
- Deleting `clamp_auto` ([settle.rs:229-235](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L229-L235)) and the `limitS` clamp in `autoTrainsFor` ([world.ts:438-441](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L438-L441)) makes fleet count monotonically non-increasing in headway by formula, and eliminates the `Limits` cache (`Kept.limits`, `take_limits`/`put_limits`, `cars_needed_with`, `line_weekend_in`/`line_row_weekend_in`) that existed solely to feed `weekend_counts_in`'s clamp.
- Verified that at the exact limit, `running_trains` ([service.rs:304-311](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/service.rs#L304-L311)) caps running trains to `trip / h`, so `waiting` ([service.rs:471-476](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/service.rs#L471-L476)) is `0.0` (no held train).

2. edit time ok
- Strictly faster: removes one `self.svc.cap.line_limits(&self.net)` pass per `auto_counts` round ([settle.rs:640](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L640)) and `self.weekend_limits(true)` in `weekend_counts_in` ([settle.rs:745](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L745)). No new scans or whole-save work.

3. derived state: none
- Removes cached derived state (`Kept.limits` at [kept.rs:154](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L154), `take_limits`/`put_limits` at [kept.rs:982-992](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/kept.rs#L982-L992)) and adds none.

4. visible: as asked
- A shorter headway never gives fewer trains (Line 5 rush at 8 min gets 6 trams at 8 min instead of 4 at 11.6 min). Replaces her 2026-11-06 `DECISIONS.md` at-limit clamp ([DECISIONS.md:269](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L269)), which the plan flags up front for her at landing. No new UI, controls, or player text.

4b. limits: ok
- Stop rules use no fixed speed or memory numbers. Removes the `clamp_auto` rule (T-679) and states what it held up (at-limit fractional wait, already handled by T-2607's `running_trains`). No `docs/track-rules.md` rows added or rewritten.

5. gaps: four minor omissions in Changes / Production files (all readers otherwise verified by `git grep`; pricing/cash check at [world.ts:561-580](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L561-L580) and [money.rs:600-620](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/money.rs#L600-L620), done command, and fixtures [fleet_tests.rs:52](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/fleet_tests.rs#L52) and [tests.rs:2203](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/tests.rs#L2203) match; no new off-by-default setting):
- [world.ts:467](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L467) (`headwayOfTrains`) and [world.ts:569](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/world.ts#L569) (`rowHeadwayTrains`) pass `0` and `lim[i]` as `limitS` to `autoTrainsFor`: drop those arguments and add `#headwayOfTrains#rowHeadwayTrains` to the Production files anchor list.
- [schedule.tsx:146](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L146) (`LevelCells`) and [schedule.tsx:229](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/schedule.tsx#L229) (`WeekendCells`): `const lim = limit?.s ?? 0;` becomes unused once `lim` is dropped from the calls; delete both lines.
- [settle.rs:703-706](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L703-L706) and [settle.rs:776-789](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/settle.rs#L776-L789): once `most` is removed, `weekend_counts_in` and `weekend_own_in` duplicate `weekend_places` and `weekend_own`; fold them in as the plan already does for `cars_needed_with` and `line_weekend_in`.
- [ui-inspectors.md:378-379](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L378-L379): also drop `"with the level's limit"` and `"and the muted running headway waits for the edit"` alongside line 384.

6. goals: none further away
- [TASKS.md:963](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L963) carries no goal tag in its head line. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true (no new refusal, rollback, or undo; edit time improves).

CHECK: PASS WITH FIXES

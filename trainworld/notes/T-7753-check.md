1. **Simpler model**

VERDICT: simplest

- Removing `alightShares` ([TrainStops.tsx:31-59](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainStops.tsx#L31-L59)) and the `fed`/stop-count logic of `runCarry` ([lineRuns.ts:13-20](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRuns.ts#L13-L20)) leaves `alight_shares` ([boarding.rs:1512](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding.rs#L1512)) as the single owner, queried on demand when a train panel is open (same `useClockQuery` pattern as `linePeriods`). No old path or fallback is kept.
- rule: In a train's panel, the riders disembarking at each next stop use the simulation's alighting share for the day that train runs, letting everyone off at a stop where the train turns back; exceptions: none.

2. **Edit time**

edit time ok

- No new per-edit work when no train panel is open. With one open, `lineAlight` is queued in `PANEL_READS` and `POLL_READS` ([clockClient.ts:86,119](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L86-L119)), so it waits behind edits and track previews and only runs once after the new account arrives (`accountVersion` at [clockClient.ts:1342](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1342)).
- Work is bounded to one line (`5 * (n0 + n1)` floats, ~4 KB for a 50-stop two-way line), never scanning all 336 lines on the big save.

3. **Derived state**

derived state: none

- `Boarding::line_alight` computes shares on demand from `riders` and `LineSvc` without storing them. `OnBoard` resets its `useClockQuery` state on line switch via `key={l.id}` ([TrainInspector.tsx:66](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L66)).

4. **Unasked visible extras**

visible: as asked

- No new controls or strings. Weekend/holiday disembarking counts in Next stops will shift slightly to match the train's actual day rather than the average day (`shownDay`), which already matches [ui-inspectors.md:868](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L868) ("as the account lets them off").

5. **Limits**

limits: ok

- No fixed speed or memory threshold, no penalty/refusal/test limit removed, and 0 track-rule rows added or rewritten.

6. **Gaps**

gaps: 4 small fixes before launch

- **Step 1 comparison script vs. budget** ([T-7753-plan.md:101](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7753-plan.md#L101), [player-saves.json:8-13](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L8-L13)): Asking a scratch script to compare `line_alight` and `alightShares` on both `typical` and `big` ("on the same kind of day's riders") risks a worker opening `player-big.save` (`timeoutS: 4800`, 103 cities) in Chromium to solve demand, blowing the App logic budget (`typecheck + 1 game run showing the fix`). **Fix:** specify that step 1 loads both saves directly into WASM in Node with seeded synthetic riders on the saves' real line geometry (no browser/demand run), keeping step 5 on `typical` as the single browser run.
- **`OnBoard` deps miss train local day** ([T-7753-plan.md:35](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7753-plan.md#L35), [TrainInspector.tsx:76](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainInspector.tsx#L76)): Querying `{ what: "lineAlight", line: line.num, t: dep }` with deps `[line.num, accountVersion]` will not re-ask if a player switches from a Friday 23:55 train to a Saturday 00:05 train on the same line within the same hour (`accountVersion` unchanged). **Fix:** include `Math.floor((dep + (st?.shift ?? 0)) / 86400)` in `deps` (still zero extra queries within a day).
- **`pickStops` slice type** ([riderSample.ts:29,32](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/riderSample.ts#L29-L32), [T-7753-plan.md:55](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7753-plan.md#L55)): `pickStops` types `shares: number[]`, while `useClockQuery` returns `Float64Array` (so `.subarray(...)` won't typecheck without either widening `shares` to `ArrayLike<number>` — adding `game/riderSample.ts` to section 8 and updating its line 29 comment — or copying with `Array.from(...)` in `OneRider.tsx`).
- **Changelog area and wording** ([T-7753-plan.md:68](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7753-plan.md#L68), [v0.4.7.json:395](file:///C:/Users/anita/projects/maps/trainworld/changelog/v0.4.7.json#L395), [changelog-style.md:22](file:///C:/Users/anita/projects/maps/trainworld/docs/changelog-style.md#L22)): Name `--area other --fix` explicitly and use `disembarking` rather than `getting off`.
- All other checks verified clean: every reader of `alightShares`, `runCarry`, `alight_shares`, `line_carry`, and `runsOn` matches section 3; `trainFollow.test.ts` passes unchanged under `ridesOn`; `t6855_an_open_line_carries_riders_through_a_carry_on_end_only` ([boarding/tests.rs:321](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/boarding/tests.rs#L321)) is extended in place (0 new track tests); every command in section 9 is allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py).

## Goals

- No goal id in `T-7753`'s head tag ([TASKS.md:544](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L544)).
- goals: none further away

CHECK: PASS WITH FIXES

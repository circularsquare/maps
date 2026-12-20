VERDICT: simplest
One predicate (`wholeRow` in [demandPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandPlan.ts#L48-L148)) replaces five scattered `sum > 0` / partial-row checks; `-1` for untimed passes in [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L906-L919) matches [demandWorkerPlan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerPlan.ts#L243) and [demandClientSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientSolve.ts#L554-L556); one gate in [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L459) blocks near-empty/superseded solves; batching `startRealm`/`mapStart`/`gameIn`/`built` in [realms.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realms.ts#L228-L294) fixes both the first-load (`gameIn` set at :259 before `built` at :293) and game-switch (`mapStart` set at :231 before the new world arrives) races without a protocol change.

2. edit time ok
`wholeRow` is 5 numeric checks per unit on `seed`/`noteMeasured`; `netOnItsWay()` + `s.svc === this.h.latest()` is O(1) per finished solve ([demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L309-L311)); [realms.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realms.ts#L254-L294) runs the same work inside one `batch()`. No scan in a loop, skipped cache, or per-edit save work.

3. derived state: none
`Holding.measured` stays derived from solves, and the pending start in [realms.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/realms.ts#L228-L235) is a single-message handoff parallel to `waitFor` (:235), not state kept in sync across edits.

4. visible: as asked
Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L166-L168): faster trips on mid-load/zero-row saves, 13.4 MB less download on saves without `start`, no new UI or player text.

4b. limits: ok
The stop rule compares head against master in the same `perf_bench.mjs compare` run using master's spread (no fixed speed/memory thresholds). No penalty, rule, or test limit is removed. 0 track rule rows added or rewritten.

5. gaps: one minor fix in `solveDone` (`endKeeping`) and one omitted reader in the table; T-7265 compatibility verified
- **Fix in [demandClientPublish.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPublish.ts#L459-L480):** the plan says when `!this.h.packs.netOnItsWay() && s.svc === this.h.latest()` is false, "only `packs.endKeeping()` runs". Calling `endKeeping()` while `netOnItsWay()` is true still clears `packs.kept` on the near-empty solve before the real solve starts (which the plan itself notes in "Not asked for"). Instead, just add `&& !this.h.packs.netOnItsWay() && s.svc === this.h.latest()` to the existing `if` at :459 with no new `else`; `endKeeping()` still runs after the real solve, or on `fail` / next `stationsAhead` / empty game ([demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L277), [demandClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L561), [demandClientPacks.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClientPacks.ts#L233)).
- **Readers table:** verified all callers of `Holding.measured`, `unitMs`, `inGameLoad`, `setGameStart`, `followStations`, and `shownRealms`; [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L35) also reads `cs.demandCosts` to serialize the save header (pass-through only, unaffected).
- **T-7265 compatibility ([T-7265-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7265-plan.md#L46-L49), [T-7265-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7265-plan.md#L116-L118)):** no contradiction. T-7252 owns `wholeRow` and the `solveDone` gate (which covers `noteWork` as T-7265 requires); T-7265 lands `{after:T-7252}` and renames `mem`/`work` to `held`/`copy`, keeping T-7252's whole-row skip in `seed`.
- **Tests / done command:** [t3373-plan.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3373-plan.mjs#L124-L210) and [t5453-split-balance.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5453-split-balance.mjs#L40-L141) use strictly positive 5-period rows and pass unchanged. No off-by-default mode/setting added; no edit pricing/charging step.

6. goal P2 still untrue: editing wait and Auto first-load zone splitting remain outside T-7252; held by T-7259, T-7265
goals: none further away
No other goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is touched, and no refusal, rollback, or undone edit is introduced.

CHECK: PASS WITH FIXES

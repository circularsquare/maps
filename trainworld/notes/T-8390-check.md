1.
VERDICT: simplest
Narrowing `sameShape` in [money.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L80-L112) uses the existing single `moneyWorld` gate with no second model or post-edit repair.
rule: a planned station that no line stops at does not affect fares, region shares or Profit colours; exceptions: a planned station on built track still splits that Profit stretch — keep (matches `trackStretches` in [stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L428-L440), so Profit colours match a reload).

2. edit time ok
The station filter is linear in `w.save.stations` and line stops, with no whole-world scan inside a loop over stops, pairs or lines. Fetch `edgesById(w)` ([stops.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stops.ts#L15)) lazily only when an unbuilt, non-stop station has `n?.anchor !== undefined`, so track-only edits (which make a new `w.edges` array) do not allocate a full edge `Map` when no planned anchor station needs it.

3. derived state: the cached filtered station list for the held `shaped` world in [money.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L105-L112), replaced whenever `shaped` is replaced. It is never repaired after edits and avoids re-filtering `shaped` on every state; `sameShape` already decides money-world equality for all five readers.

4. visible: as asked
Pure performance fix; no visible change.

5. limits: ok
No fixed speed or memory numbers (the game check compares object counts against master's 7 on the same steps), no removed penalty/rule/test limit, and no track rule rows.

6. gaps: two correctness gaps in the plan's rule before launch:
- **Opening another game (`version` never resets on master):** The plan states (line 22) that a lower `version` catches another game opening. On master, `version` in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L38) (`++version` at lines 793 and 1033) is monotonic across the worker's lifetime and never resets on load. So `w.version < shaped.version` will not fire when another game opens: two games with only uncounted stations would leave `moneyWorld` holding the old game's `WorldView`. Watch `gameStamp` ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L46), updated before the new game's first world at [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1304)) and replace `shaped` on the first new world after `gameStamp` moves (same pattern as [modesHeld.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modesHeld.ts#L25-L27)), and test that in test 7 (keeping `w.version < shaped.version` as a harmless fallback for a restarted worker/test).
- **Asymmetric exact-stops lines (`backRun`):** "a stop of any line in that world" must include `runsOf(l.stops, w.lineStats[l.id])` ([lineRuns.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineRuns.ts#L3-L5)), not only `l.stops`, because return-only stops live in `st.backRun` and are read by `lineGeo` ([moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L384)) and `useByStop` ([moneyRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.ts#L95)). Add a unit test case for a planned station only in `backRun`.
- **Checked and OK:** All five `moneyWorld` readers ([money.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/money.ts#L119-L136), [regionMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionMoney.ts#L31), [stretchMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stretchMoney.ts#L93), [demandFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/demandFeed.ts#L36), [points.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/points.ts#L110)); Construct, undo/redo, delete, bus/BRT, ferry, cable car, and joined stations (each member node is its own `StationInput` with its own `built`/`builtPorts`/`anchor`); `docs/ui-map.md` `### Track display` ([ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L322)); worker commands allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210) and line 850; matches the "App logic" budget row.

## Goals
No goal id in the task's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L516)).
goals: none further away

## Fixes required before launch
1. Replace the `w.version < shaped.version` game-switch rule with `gameStamp` ([clockSaves.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaves.ts#L46)), resetting `shaped` on the first new world after `gameStamp` changes, and cover it in test 7.
2. Specify `runsOf(l.stops, w.lineStats[l.id])` for line stops so `backRun`-only stops are counted, and add a unit test for it.
3. Call `edgesById(w)` lazily inside the station filter only when an uncounted planned station has `n?.anchor !== undefined`.

CHECK: PASS WITH FIXES

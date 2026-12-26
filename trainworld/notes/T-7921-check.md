VERDICT: simplest

1. Simplest model: uses `ClockLine.broken` (already set per edit in [derive.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/derive.rs#L372) and sent on every row) by adding `"owed"` to `LineStatus` in [types.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/types.ts#L270-L278) behind one formula (`lineStatus`), and distinguishes unanswered vs. answered-with-no-fault using `undefined` vs. `null` in the existing `Answer.lines` map ([routeFaults.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.ts#L17)). No timer, no second flag, no parallel old path.
   rule: a line shows as broken only when its track has no valid route, and the reason box appears only once the game has found why; exceptions: none

2. edit time ok — `lineStatus` runs once per changed `ClockLine` row inside `toWorld` ([clockSnapshot.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSnapshot.ts#L546-L562)), with no new scan, query, or per-edit work.

3. derived state: none — `LineStatus` is already computed from `ClockLine` in `toWorld` (WeakMap-cached per row); `Answer.lines` already exists and is refreshed by the existing `startRouteFaults` effect ([routeFaults.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.ts#L162-L199)).

4. visible: as asked — removes the false "No route between these stops" flash and panel jump when creating/editing a line, and waits for the real reason on a truly broken line. No new or changed strings.

5. limits: ok — no fixed speed/memory stop rule, no removed penalty/rule/test limit, and 0 track rule rows added or rewritten.

6. gaps: three small fixes to note before launch:
   - `checks/app-tests.mjs` ([app-tests.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/app-tests.mjs#L8-L25)) takes no filter arguments and runs all app tests, not just "the two tests" as section 8 says. Both `node trainworld/checks/app-tests.mjs` (all app tests) and `npm run test:ts --prefix trainworld/app src/workers/clockPatchLines.test.ts` / `src/game/routeFaults.test.ts` (the two tests) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L209-L212) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295-L297), as are `npm run check --prefix trainworld/app`, `node trainworld/checks/play.mjs`, and `venv/Scripts/python.exe trainworld/tools/changelog.py`.
   - In [routeFaults.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.ts#L191), `answer.value = d.length ? next : empty` must check `next.lines.size` (e.g. `d.length || next.lines.size ? next : empty`), otherwise a broken line answered with no fault (`null` entry, `d.length === 0`) is discarded back to `empty` and its fallback alert never shows. Also widen `faults` in [TroubleList.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L62) to `Map<number, RouteFault | null>` and guard `brokenLineText(...)?.join("\n") ?? ""` ([TroubleList.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L74)).
   - Section 9 asks the game run to load `player-big.save` ([player-saves.json](file:///C:/Users/anita/projects/maps/trainworld/checks/player-saves.json#L8-L13)) and check for any line still `"owed"` once loaded: specify checking once the network/clock state settles, not after full trip calculation (`wait.final()` on `player-big.save` takes minutes and would blow the App logic budget).
   - Readers check: all readers of `LineStatus`, `routeFaults`, `brokenLineText`, `faultText`, and `idleWhy` match the plan, except [busLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busLayer.ts#L521) (`st.status !== "planned"`, bus-only, unaffected) and the exported types in [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L79), [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L100), and [bridge.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/bridge.ts#L210) (consider `Exclude<LineStatus, "owed">` if outside tools should not see `"owed"` in types either). Both test files extended (`clockPatchLines.test.ts`, `routeFaults.test.ts`) already exist; `routeFaults.test.ts` already cites `docs/ui-building.md "Making and editing lines", The gap` ([routeFaults.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.test.ts#L1)). Master repro stop rule is present in section 8.

## Goals

- T-7921 has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L214-L216).
- goals: none further away (checked all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L55); no new refusal, rollback, track, drawing, save, or demand change).

CHECK: PASS WITH FIXES

Fixes taken into the plan

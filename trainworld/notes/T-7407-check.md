1.
VERDICT: simplest
Replacing the two inline `delta` blocks in [demandWorkerTools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerTools.ts#L272-L309) with pure `applyWindow` (scaling the market's own `fareX`, `baseX`, `loadOfCrush`, and `parts.lean` by the share of market riders left) and dividing by the weekday sum of `parts.seg` / `parts.board` in [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L590-L595) fixes the invariant directly with no caps, fallbacks, or old paths kept.

2. edit time ok
`applyWindow` runs only when a market window `delta` exists (intercity local solves), doing a few linear passes over `jobNodes`. `dayResult` in [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L575-L589) already iterates `p.keys × nr`, so summing weekday `parts.seg` / `parts.board` adds no extra loop or scan and skips no cache.

3. derived state: none
`applyWindow` transforms the per-period output in place during `figures`, and `dayResult` uses local per-call sums; no new cache or synced state is stored across edits.

4. visible: as asked
Removes weekend/holiday fare explosions after intercity edits and drops a losing line's extra fare immediately during the local result; adds no UI, text, or diagnostic warning.

5. limits: ok
No fixed speed or memory stop rules, no removed penalties or loosened refusals, and 0 track rule rows added or removed.

6. gaps: file `T-7407` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md) before launch (absent on master, as noted in the plan's Read first); minor: when copying [t3303-local-fares.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3303-local-fares.mjs#L12) into `<scratch>/t7407-weekend.mjs`, update its relative `./lib.mjs` import to point into the tree's `trainworld/checks/lib.mjs`.
- **Readers & owners verified:** every `figures(` call ([demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L297-L859), [demandWorkerAside.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerAside.ts#L258)), the sole `dayResult(` caller ([demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L784)), and all `fareX`/`baseX`/`loadOfCrush` readers match master (no reader needs edits; `baseX` also appears in [demandSums.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandSums.ts#L460) and [moneyRules.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/moneyRules.test.ts#L107)).
- **Master claims & commands verified:** `w = ends ? null : e.window` at [demandWorkerSolve.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandWorkerSolve.ts#L430), 4x cap at [lineFigures.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/lineFigures.ts#L57-L69), money/loan/achievement/leaderboard paths ([clockMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMoney.ts#L343), [clockWorked.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockWorked.ts#L194), [loan.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loan.ts#L57), [achievements.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/achievements.ts#L643-L649), [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L482)), `fares` changelog area ([changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58)), save file `artifacts/trainworld/perfbench/saves/asianita-day568-converted.save`, and `test:ts` ([package.json](file:///C:/Users/anita/projects/maps/trainworld/app/package.json#L15)).
- **Allowlist & budget:** all four done commands are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L208) (`ts_test_form`, `checks_scripts`, `agy_allow`, `_node_refusal`); App logic budget matches (before/after runs with the 2-run stop clause; no existing game check is run directly). Note `asianita-day568` is listed as a stress save in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L242), so the 2-run stop rule is important if it is slow or does not reproduce.

## Goals
No head-tag goal yet (`T-7407` is not in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md)).
goals: none further away

CHECK: PASS WITH FIXES

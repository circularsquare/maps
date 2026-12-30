1. VERDICT: simplest
   - Reuses the existing load counter `moneyState.value.game` incremented in [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L868) and applied in the same `batch()` as `world` in [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1073-L1088), touching only 3 test-harness files and zero game code.
   - rule: test harness only (players never meet it); exceptions: none.

2. edit time ok
   - No game code is changed; only [reads.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/reads.mjs#L273-L281), [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/play.mjs#L177-L187) and [play-invariants.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play-invariants.test.mjs#L53-L70).

3. derived state: none
   - Reads the existing `window.tw.moneyState.value?.game` (exposed at [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L1274)) once before import and compares it in `STATE.fileReady`.

4. visible: as asked
   - Checks-only change; nothing visible to players.

5. limits: ok
   - No fixed speed/memory stop rules, no penalties or test limits removed, and no track rule rows touched.

6. gaps: none
   - Readers of `fileReady`: only [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/play.mjs#L186) (used by both `start` and `reload` via `open` in [play.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play.mjs#L371-L383)) and [play-invariants.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/play-invariants.test.mjs#L58), matching the plan.
   - Master claims verified: `game++` at [clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L868) before `send({ kind: "loaded", ... })` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L899)) and synchronous `sendState()` ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L903)); `applyState` batches `setMoneyState` and `world.value` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1073-L1088)); all six named scripts carry copies of the old `lines.length > 0` check (`smoke.mjs:125,508`, `t1007-panic.mjs:132`, `t1174-panic-recover.mjs:33`, `t3302-player-saves.mjs:28`, `l10n-shots.mjs:41`, `video-record.mjs:40`).
   - Commands & budget: `node --test trainworld/checks/play-invariants.test.mjs` and `node trainworld/checks/play.mjs ...` are allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L213-L215) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L295) (and `_node_refusal` for Claude/Sonnet at [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L684-L698)); extends an existing test rather than adding a new test; 1 game run fits the App logic budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119).

## Goals
- No goal tag on `T-8342` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L420-L422).
- goals: none further away.

CHECK: PASS

VERDICT: simplest
- The clock worker already owns `version` ([clockMain.ts:36](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L36), incremented in `buildStateSteps` at [:734](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L734) before `networkSteps` posts `trackAhead` at [:919](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L919) / [network.ts:260](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/network.ts#L260)). Writing `world: version` once on `NetworkSnapshot` ([protocolDemand.ts:16](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolDemand.ts#L16), [clockDemand.ts:620](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L620)) replaces the page's `world.peek()?.version` guess ([demandClient.ts:651](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L651)) without any post-state repair.
- Folding the paint-wait blocks in [clockClient.ts:920-943](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L920-L943) into one private method and moving both the load snapshot and `openRest` to the existing `trackAhead` event reuses existing machinery with no extra stage or switch.

2. edit time ok
- Normal edits only write one integer (`world: version`) in `buildSnapshot` ([clockDemand.ts:620](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockDemand.ts#L620)). `sendLoadSnapshot` runs only from `restart` ([clockMain.ts:795-836](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L795-L836)), and `onTrackShown` / `worldIn()` only gate initial load holds ([demandClient.ts:369](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L369), [:508](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L508), [:635](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L635)). No whole-world scan or skipped cache is introduced.

3. derived state: none
- `snap.world` is stored once by `buildSnapshot` from `version`, and `hold.world` copies it at load-hold creation ([demandClient.ts:635](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/demandClient.ts#L635)); `version` is strictly monotonic within a page (worker respawn only happens before `booted`, [clockClient.ts:523-530](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L523-L530)).

4. visible: as asked
- Fresh file/shared loads finish calculating trips ~5 s sooner; track and stations appear at the same time, lines may appear a second or so later (within DECISIONS.md 12-17 / 11-28), bubbles/city borders can appear before lines on a small network, and no new player text or controls are added.

4b. limits: ok
- The landing stop rule compares against master in the same `perf_bench compare` session (no fixed speed or memory numbers). No penalty, rule, or test limit is removed. Track rules: 0 rows added or rewritten.

5. gaps: none
- Readers verified by `git grep` across `trainworld/`: every reader of `networkWorld`/`finalWorld`, `netWorld`, `NetworkSnapshot`, `submitNetwork`, `hold`, `checkHold`, `settleIdle`, `trackAhead`, `onFirstState`, and `stateHold` matches section 6 (plus [t4153-net.mjs:924](file:///C:/Users/anita/projects/maps/trainworld/checks/t4153-net.mjs#L924) calling `app.buildSnapshot()` with 0 args, unaffected; `clock.worker.ts:407` is only the empty-new-game start path, [clock.worker.ts:380-407](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L380-L407)).
- Done command, [load-invariants.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/load-invariants.mjs), and scratch fixture [laps.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6800/laps.mjs) all exist and match the plan. No off-by-default setting or edit-pricing step is added. (Implementation note for the builder: keep `onTrackShown` listeners persistent rather than one-shot `splice(0)`, since `DemandClient` registers once in its constructor.)

6. goal P2 still untrue: this plan saves ~5 s (4–7%) on fresh loads, and the post-T-7305/T-7265 NYC figure is unmeasured while Tokyo first map and edits remain open; held by T-6260 (paired bench / remaining leads), T-7265, and T-6596.
goals: none further away
- Track and stations show no later; the stop rule rejects any regression where lines are delayed more than the solve-sent gain or peak memory rises beyond spread; no new refusal, rollback, or rule-doc gap is added.

CHECK: PASS

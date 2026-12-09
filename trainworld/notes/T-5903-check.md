VERDICT: simplest
edit time ok
derived state: none
visible: as asked
gaps: none — verified by `git grep`: every reader of `QUEUE_STRIDE` (`boarding.rs:1134,1612`, `hour.rs:354,368`, `boarding/tests.rs`, `ferry_tests.rs:4,249`, `boarding_bench.rs:155`, `boarding.ts`, `complexLive.ts:88`, `networkTips.ts:127`, `platformCrowds.ts:156`, `stationLife.ts:63,76,104`, `transferBubbles.ts:161,185`, plus the hardcoded `S = 12` deleted in `clockMoney.ts:657`) and every caller of `readBoardHour`, `waitingAt`, `crowdAt`, `pulsesBetween`, `trainStands`, `boardedAt`, and `shapeHour` is accounted for under one owner (`line_platforms`/`hour_whole` -> `game/boarding.ts`); all done commands (`agent_cargo.py test|wasm`, `npm run check`, `play.mjs`, `gates.mjs --change fix`) are allowed by `tools/worker_allowlist.py`; no track-rules rows are affected; minor fixture note: in the new test, if the first train leaves at *or* after 06:00 (not only strictly after), use the 06:00 hour since `06:00` is outside the 05:00 hour's `< h0 + 3600` window, and drop the now-unused `pulsesBetween` import in `stationLife.ts:18`.

PASS
